package encoder

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// The encoder forward pass is a compiled program (gpuer/backend/program.go): for every sequence length the whole
// embedding stage, every layer and the optional mean pooling are recorded ONCE through prog.Plan, compiled by the platform
// (HIP graph on ROCm, replay on the CPU, indirect command buffer on Metal) and replayed with one host call. Token ids and
// token-type ids are the only per-call inputs; they live in program-owned device buffers the host refills before the run.
// Position ids, the DeBERTa position layout and the look-ahead mask depend on the length only and are built with the program.

// maxEncoderPrograms bounds the cache of compiled programs (one per distinct sequence length and mode).
const maxEncoderPrograms = 96

type fwdMode uint8

const (
	fwdHidden fwdMode = iota // output: hidden states [seqLen, hidden]
	fwdPooled                // output: hidden states and their uniform mean [hidden] (Embed)
	fwdHeaded                // output: hidden states and the output of a caller-recorded head
)

type fwdKey struct {
	seqLen int
	mode   fwdMode
	head   string // fwdHeaded: identifies the recorded head
}

// fwdAux are the model-specific slots of a compiled encoder program.
type fwdAux struct {
	tok, typ, out, pooled backend.DevicePtr
}

func (m *LoadedModel) forwardProgram(seqLen int, mode fwdMode, head string, rec HeadRecorder) (*prog.Compiled, *fwdAux, error) {
	c, err := m.progs.GetOr(fwdKey{seqLen, mode, head}, func() (*prog.Compiled, error) { return m.buildForward(seqLen, mode, rec) })
	if err != nil {
		return nil, nil, err
	}
	return c, c.Aux.(*fwdAux), nil
}

func (m *LoadedModel) buildForward(seqLen int, mode fwdMode, rec HeadRecorder) (*prog.Compiled, error) {
	hiddenDim := m.embLayout.HiddenDim
	el := m.embLayout
	sq := int64(seqLen) * int64(hiddenDim) * 4
	p := prog.NewPlan(m.eng, m.ctx)
	aux := &fwdAux{
		tok: p.Input(int64(seqLen) * 4),
		typ: p.Input(int64(seqLen) * 4),
		out: p.Input(sq),
	}
	dPosIDs := p.Input(int64(seqLen) * 4)

	dWordTable := m.dEmb.Offset(el.WordEmbdOffset, int64(el.VocabSize)*int64(hiddenDim)*4)
	dHidden := p.Scratch(sq)
	p.Call("BatchEmbeddingLookup", dWordTable, dHidden, aux.tok, seqLen, hiddenDim, backend.QUANT_FP_32, float32(1.0))

	addPositionEmbeddings := m.cfg.Architecture != "deberta" || m.cfg.PositionBiasedInput
	if el.PositionEmbdOffset >= 0 && addPositionEmbeddings {
		dPosTable := m.dEmb.Offset(el.PositionEmbdOffset, int64(el.MaxPositionEmbeddings)*int64(hiddenDim)*4)
		dPosSum := p.Scratch(sq)
		p.Call("BatchEmbeddingLookup", dPosTable, dPosSum, dPosIDs, seqLen, hiddenDim, backend.QUANT_FP_32, float32(1.0))
		p.Call("ElementwiseAdd", dHidden, dPosSum, dHidden, seqLen*hiddenDim)
	}
	if el.TokenTypeEmbdOffset >= 0 {
		dTypeTable := m.dEmb.Offset(el.TokenTypeEmbdOffset, int64(el.TypeVocabSize)*int64(hiddenDim)*4)
		dTypeSum := p.Scratch(sq)
		p.Call("BatchEmbeddingLookup", dTypeTable, dTypeSum, aux.typ, seqLen, hiddenDim, backend.QUANT_FP_32, float32(1.0))
		p.Call("ElementwiseAdd", dHidden, dTypeSum, dHidden, seqLen*hiddenDim)
	}

	dEmbNormW := m.dEmb.Offset(el.EmbdNormWeightOffset, int64(hiddenDim)*4)
	dEmbNormB := m.dEmb.Offset(el.EmbdNormBiasOffset, int64(hiddenDim)*4)
	dNormed := p.Scratch(sq)
	p.Call("LayerNorm", dHidden, dEmbNormW, dEmbNormB, dNormed, seqLen, hiddenDim, el.LayerNormEPS)
	dHidden = dNormed

	var dLookaheadMask backend.DevicePtr
	if m.cfg.HasLookaheadMask {
		mask, err := BuildLookaheadMaskBias(m.driver, seqLen, int(m.cfg.EffectiveLookahead))
		if err != nil {
			return nil, fmt.Errorf("lookahead mask: %w", err)
		}
		p.Own(mask)
		dLookaheadMask = mask
	}

	for l, layout := range m.layerLayouts {
		var dst backend.DevicePtr
		if l == len(m.layerLayouts)-1 {
			dst = aux.out
		}
		next, err := m.recordLayer(p, dHidden, m.dLayers[l], layout, seqLen, dLookaheadMask, dst)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", l, err)
		}
		dHidden = next
	}
	if len(m.layerLayouts) == 0 { // no layers: the embedding output is the result
		p.Copy(dHidden, aux.out, sq)
	}

	if mode == fwdPooled {
		aux.pooled = p.Input(int64(hiddenDim) * 4)
		w := make([]float32, seqLen)
		for i := range w {
			w[i] = 1 / float32(seqLen)
		}
		dW, err := backend.AllocSlice(m.driver, w)
		if err != nil {
			return nil, err
		}
		p.Own(dW)
		recMeanPool(p, dW, aux.out, aux.pooled, seqLen, hiddenDim)
	}

	if mode == fwdHeaded {
		out, err := rec(p, aux.out, seqLen)
		if err != nil {
			return nil, err
		}
		aux.pooled = out
	}

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	posIDs32 := make([]int32, seqLen)
	for i := range posIDs32 {
		posIDs32[i] = int32(i) + intconv.Wrap[int32](m.cfg.PositionIDOffset)
	}
	if err := m.driver.MemcpyH2D(c.Ptr(dPosIDs), i32ToBytes(posIDs32)); err != nil {
		c.Release()
		return nil, err
	}
	c.Aux = aux
	return c, nil
}

// recordLayer records one encoder layer reading dHiddenIn and returns its output (dst when non-nil).
func (m *LoadedModel) recordLayer(p *prog.Plan, dHiddenIn, dWeights backend.DevicePtr, layout gkvcache.EncoderWeightsLayout, seqLen int, dLookaheadMask, dst backend.DevicePtr) (backend.DevicePtr, error) {
	hiddenDim := layout.HiddenDim
	nHeads := layout.NumHeads
	headDim := layout.HeadDim
	sqHidden := seqLen * hiddenDim
	sqBytes := int64(sqHidden) * 4

	w := func(off int64, elems int64) backend.DevicePtr { return dWeights.Offset(off, elems*4) }

	linearRows := func(dIn backend.DevicePtr, rows int, wOff, bOff int64, outDim int) backend.DevicePtr {
		dOut := p.Scratch(int64(rows*outDim) * 4)
		p.Call("MatMulCustom", dIn, w(wOff, int64(outDim)*int64(hiddenDim)), dOut, rows, outDim, hiddenDim, false, true)
		if bOff >= 0 {
			p.Call("BiasAdd", dOut, w(bOff, int64(outDim)), dOut, rows, outDim)
		}
		return dOut
	}
	linear := func(dIn backend.DevicePtr, wOff, bOff int64, outDim int) backend.DevicePtr {
		return linearRows(dIn, seqLen, wOff, bOff, outDim)
	}

	dQ := linear(dHiddenIn, layout.WqOffset, layout.WqBiasOffset, hiddenDim)
	dK := linear(dHiddenIn, layout.WkOffset, layout.WkBiasOffset, hiddenDim)
	dV := linear(dHiddenIn, layout.WvOffset, layout.WvBiasOffset, hiddenDim)
	dAttnFlat := p.Scratch(sqBytes) // attention output [seqLen, hidden] (token-major)

	if m.cfg.RelativeAttention {
		// DeBERTa disentangled attention: the packed operation over a one-sequence layout; q/k/v/out stay token-major
		// [seqLen, hidden] (no head permutes), the positional projections are [2*relEbdSize, hidden].
		posRows := 2 * m.relEbdSize
		dPosKey := linearRows(m.dRelEmbeddingsNormed, posRows, layout.WkOffset, layout.WkBiasOffset, hiddenDim)
		dPosQuery := linearRows(m.dRelEmbeddingsNormed, posRows, layout.WqOffset, layout.WqBiasOffset, hiddenDim)

		scaleFactor := 1
		if m.cfg.PosAttTypeC2P {
			scaleFactor++
		}
		if m.cfg.PosAttTypeP2C {
			scaleFactor++
		}
		scale := float32(math.Sqrt(float64(headDim) * float64(scaleFactor)))

		lay, err := backend.NewPackedLayout(m.driver, []int{seqLen})
		if err != nil {
			return nil, fmt.Errorf("disentangled attention layout: %w", err)
		}
		p.OnRelease(func() { lay.Free(m.driver) })
		p.Call("DisentangledAttentionPacked", dQ, dK, dV, dPosKey, dPosQuery, dAttnFlat, lay,
			nHeads, headDim, m.relEbdSize, int(m.cfg.PositionBuckets), m.maxRelativePositions,
			scale, m.cfg.PosAttTypeC2P, m.cfg.PosAttTypeP2C)
	} else {
		permute := func(d backend.DevicePtr) backend.DevicePtr {
			out := p.Scratch(sqBytes)
			p.Call("TransposePermute", d, out, []int{1, seqLen, nHeads, headDim}, []int{0, 2, 1, 3})
			return out
		}
		dQPerm, dKPerm, dVPerm := permute(dQ), permute(dK), permute(dV)
		dAttnOut := p.Scratch(sqBytes)
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		if dLookaheadMask != nil {
			recLookaheadAttention(p, dQPerm, dKPerm, dVPerm, dAttnOut, dLookaheadMask, seqLen, nHeads, headDim, scale)
		} else {
			recSelfAttention(p, dQPerm, dKPerm, dVPerm, dAttnOut, 1, seqLen, nHeads, headDim, scale)
		}
		p.Call("TransposePermute", dAttnOut, dAttnFlat, []int{1, nHeads, seqLen, headDim}, []int{0, 2, 1, 3})
	}

	dAttnDense := linear(dAttnFlat, layout.WoOffset, layout.WoBiasOffset, hiddenDim)
	p.Call("ResidualAdd", dAttnDense, dHiddenIn, sqHidden)
	dAfterAttn := p.Scratch(sqBytes)
	p.Call("LayerNorm", dAttnDense, w(layout.AttnOutputNormWeightOffset, int64(hiddenDim)), w(layout.AttnOutputNormBiasOffset, int64(hiddenDim)),
		dAfterAttn, seqLen, hiddenDim, layout.LayerNormEPS)

	intermediateDim := layout.IntermediateDim
	dIntermediate := linear(dAfterAttn, layout.FFNIntermediateOffset, layout.FFNIntermediateBiasOffset, intermediateDim)
	p.Call("GELU", dIntermediate, dIntermediate, seqLen*intermediateDim)

	dFFNDown := p.Scratch(sqBytes)
	p.Call("MatMulCustom", dIntermediate, dWeights.Offset(layout.FFNDownOffset, int64(hiddenDim)*int64(intermediateDim)*4), dFFNDown, seqLen, hiddenDim, intermediateDim, false, true)
	if layout.FFNDownBiasOffset >= 0 {
		p.Call("BiasAdd", dFFNDown, w(layout.FFNDownBiasOffset, int64(hiddenDim)), dFFNDown, seqLen, hiddenDim)
	}
	p.Call("ResidualAdd", dFFNDown, dAfterAttn, sqHidden)

	dOut := dst
	if dOut == nil {
		dOut = p.Scratch(sqBytes)
	}
	p.Call("LayerNorm", dFFNDown, w(layout.FFNOutputNormWeightOffset, int64(hiddenDim)), w(layout.FFNOutputNormBiasOffset, int64(hiddenDim)),
		dOut, seqLen, hiddenDim, layout.LayerNormEPS)
	return dOut, nil
}

// recSelfAttention records bidirectional self-attention over head-major q/k/v.
func recSelfAttention(p *prog.Plan, dQ, dK, dV, dOut backend.DevicePtr, batch, seqLen, nHeads, headDim int, scale float32) {
	p.Call("CrossAttentionCausal", dQ, dK, dV, dOut, batch, seqLen, seqLen, nHeads, headDim, scale, false)
}

// recLookaheadAttention records attention with an additive [seqLen, seqLen] mask bias (look-ahead window), head by head.
func recLookaheadAttention(p *prog.Plan, dQ, dK, dV, dOut, dMaskBias backend.DevicePtr, seqLen, nHeads, headDim int, scale float32) {
	headStride := int64(seqLen*headDim) * 4
	dScores := p.Scratch(int64(seqLen*seqLen) * 4)
	for h := 0; h < nHeads; h++ {
		qSlice := dQ.Offset(int64(h)*headStride, headStride)
		kSlice := dK.Offset(int64(h)*headStride, headStride)
		vSlice := dV.Offset(int64(h)*headStride, headStride)
		outSlice := dOut.Offset(int64(h)*headStride, headStride)
		p.Call("MatMulCustom", qSlice, kSlice, dScores, seqLen, seqLen, headDim, false, true)
		p.Call("ElementwiseAdd", dScores, dMaskBias, dScores, seqLen*seqLen)
		p.Call("Softmax", dScores, dScores, seqLen, seqLen, scale)
		p.Call("MatMulCustom", dScores, vSlice, outSlice, seqLen, headDim, seqLen, false, false)
	}
}

// recMeanPool records out[hidden] = weights[seqLen] x hidden[seqLen, hidden].
func recMeanPool(p *prog.Plan, dWeights, dHidden, dOut backend.DevicePtr, seqLen, hiddenDim int) {
	p.Call("MatMulCustom", dWeights, dHidden, dOut, 1, hiddenDim, seqLen, false, false)
}

// HeadRecorder records a task head (classifier, projection) on the hidden states [seqLen, hidden] of the forward
// program and returns the program-owned output buffer (allocate it with p.Input). It runs once per sequence length, when
// the program of that length is compiled.
type HeadRecorder func(p *prog.Plan, hidden backend.DevicePtr, seqLen int) (out backend.DevicePtr, err error)

// ForwardHead runs the forward pass followed by a head recorded into the same compiled program (one replay for the
// whole pipeline) and returns the head output. head names the head: programs are cached per (length, head).
func (m *LoadedModel) ForwardHead(tokenIDs32, typeIDs32 []int32, head string, rec HeadRecorder, outFloats int) ([]float32, error) {
	seqLen := len(tokenIDs32)
	if err := m.checkInputs(tokenIDs32, typeIDs32); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	c, aux, err := m.forwardProgram(seqLen, fwdHeaded, head, rec)
	if err != nil {
		return nil, err
	}
	if err := m.stageAndRun(c, aux, tokenIDs32, typeIDs32); err != nil {
		return nil, err
	}
	out := make([]byte, outFloats*4)
	if err := m.driver.MemcpyD2H(out, c.Ptr(aux.pooled)); err != nil {
		return nil, err
	}
	return bytesToF32Slice(out), nil
}
