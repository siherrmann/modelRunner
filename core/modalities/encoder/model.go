package encoder

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// modelTokenizer is what LoadedModel needs from a tokenizer -- satisfied by
// both text.WordPieceTokenizer (BERT-family) and text.UnigramTokenizer
// (DeBERTa-v2/v3), so this package's model loading/forward-pass code is
// the same regardless of which checkpoint family produced it.
type modelTokenizer interface {
	Encode(text string, addCLS, addSEP bool) ([]int32, error)
	EncodePair(textA, textB string) (tokenIDs, tokenTypeIDs []int32, err error)
	ClsID() int32
	SepID() int32
}

// LoadedModel is a checkpoint uploaded once (embedding table + every
// layer's weights, each as one packed device buffer) plus the tokenizer,
// ready to run repeated forward passes. This is Phase 0's proof that the
// foundation (tokenizer, tensor-name mapping, weight layout/resolver,
// pooling, bidirectional attention) actually composes into a real,
// numerically-correct encoder forward pass, not just individually-tested
// primitives -- see EncoderValidation in model_test.go, which checks this
// against a real downloaded checkpoint to floating-point precision against
// a PyTorch reference.
type LoadedModel struct {
	ctx    backend.DriverContext
	eng    backend.MathEngine
	driver backend.GPUDriver

	tok modelTokenizer
	cfg formats.ModelConfig

	embLayout gkvcache.EmbeddingWeightsLayout
	dEmb      backend.DevicePtr

	layerLayouts []gkvcache.EncoderWeightsLayout
	dLayers      []backend.DevicePtr

	// dRelEmbeddingsNormed is DeBERTa-v2/v3's shared relative-position
	// embedding table, LayerNorm'd once at load time (see disentangled.go
	// and Load's doc comment) -- nil for non-DeBERTa checkpoints.
	// dRelEmbeddingsOwned is true only when dRelEmbeddingsNormed is its own
	// separate allocation (the LayerNorm ran) rather than a plain
	// dEmb.Offset(...) view (no norm_rel_ebd) -- only the former needs
	// freeing in Close, the same way every other dEmb.Offset(...) view
	// used elsewhere in this file is never freed on its own.
	dRelEmbeddingsNormed backend.DevicePtr
	dRelEmbeddingsOwned  bool
	relEbdSize           int // == cfg.PositionBuckets (or its max_relative_positions fallback)
	maxRelativePositions int

	// progs are the compiled forward programs by (sequence length, mode); mu serialises the runs (the programs own
	// their input and output buffers and share the stream).
	progs  *prog.Cache[fwdKey]
	pooler *prog.Compiled
	mu     sync.Mutex
}

// TODO: add comment
func Load(ctx backend.DriverContext, eng backend.MathEngine, extractor formats.LayerWeightExtractor, tok modelTokenizer) (*LoadedModel, error) {
	if ctx.Driver == nil {
		return nil, fmt.Errorf("encoder: Load: nil driver")
	}
	cfg := extractor.GetModelConfig()
	if cfg.RelativeAttention && !cfg.ShareAttKey {
		return nil, fmt.Errorf("encoder: Load: relative attention with share_att_key=false (separate pos_key_proj/pos_query_proj weights) is not supported")
	}

	embLayout, err := computeEmbeddingLayout(extractor, cfg)
	if err != nil {
		return nil, fmt.Errorf("encoder: Load: embedding layout: %w", err)
	}
	embBuf, err := packEmbeddingData(extractor, embLayout)
	if err != nil {
		return nil, fmt.Errorf("encoder: Load: pack embedding data: %w", err)
	}
	dEmb, err := ctx.Driver.Alloc(int64(len(embBuf)))
	if err != nil {
		return nil, fmt.Errorf("encoder: Load: alloc embedding buffer: %w", err)
	}
	if err := ctx.Driver.MemcpyH2D(dEmb, embBuf); err != nil {
		return nil, fmt.Errorf("encoder: Load: upload embedding buffer: %w", err)
	}

	numLayers := int(cfg.BlockCount)
	layouts := make([]gkvcache.EncoderWeightsLayout, numLayers)
	dLayers := make([]backend.DevicePtr, numLayers)
	for i := 0; i < numLayers; i++ {
		layout, err := computeEncoderLayerLayout(extractor, i, cfg)
		if err != nil {
			return nil, fmt.Errorf("encoder: Load: layer %d layout: %w", i, err)
		}
		buf, err := packEncoderLayerData(extractor, i, layout)
		if err != nil {
			return nil, fmt.Errorf("encoder: Load: layer %d pack: %w", i, err)
		}
		d, err := ctx.Driver.Alloc(int64(len(buf)))
		if err != nil {
			return nil, fmt.Errorf("encoder: Load: layer %d alloc: %w", i, err)
		}
		if err := ctx.Driver.MemcpyH2D(d, buf); err != nil {
			return nil, fmt.Errorf("encoder: Load: layer %d upload: %w", i, err)
		}
		layouts[i] = layout
		dLayers[i] = d
	}

	m := &LoadedModel{
		ctx: ctx, eng: eng, driver: ctx.Driver,
		tok: tok, cfg: cfg,
		embLayout: embLayout, dEmb: dEmb,
		layerLayouts: layouts, dLayers: dLayers,
		progs: prog.NewCache[fwdKey](maxEncoderPrograms),
	}

	if cfg.RelativeAttention {
		if embLayout.RelEmbeddingsOffset < 0 {
			return nil, fmt.Errorf("encoder: Load: cfg.RelativeAttention is set but no rel_embeddings tensor was found")
		}
		hiddenDim := embLayout.HiddenDim
		relRows := 2 * embLayout.PositionBuckets
		dRel := dEmb.Offset(embLayout.RelEmbeddingsOffset, int64(relRows*hiddenDim)*4)

		if embLayout.RelEmbdNormWeightOffset >= 0 {
			dNormW := dEmb.Offset(embLayout.RelEmbdNormWeightOffset, int64(hiddenDim)*4)
			var dNormB backend.DevicePtr
			if embLayout.RelEmbdNormBiasOffset >= 0 {
				dNormB = dEmb.Offset(embLayout.RelEmbdNormBiasOffset, int64(hiddenDim)*4)
			}
			dNormed, err := ctx.Driver.Alloc(int64(relRows*hiddenDim) * 4)
			if err != nil {
				return nil, fmt.Errorf("encoder: Load: alloc rel_embeddings LayerNorm output: %w", err)
			}
			np := prog.NewPlan(eng, ctx)
			np.Call("LayerNorm", dRel, dNormW, dNormB, dNormed, relRows, hiddenDim, embLayout.LayerNormEPS)
			if err := np.RunOnce(); err != nil {
				_ = ctx.Driver.Free(dNormed)
				return nil, fmt.Errorf("encoder: Load: rel_embeddings LayerNorm: %w", err)
			}
			m.dRelEmbeddingsNormed = dNormed
			m.dRelEmbeddingsOwned = true
		} else {
			m.dRelEmbeddingsNormed = dRel
		}
		m.relEbdSize = embLayout.PositionBuckets
		m.maxRelativePositions = int(cfg.ContextLength)
		if m.maxRelativePositions <= 0 {
			m.maxRelativePositions = m.relEbdSize
		}
	}

	return m, nil
}

func i32ToBytes(s []int32) []byte {
	out := make([]byte, len(s)*4)
	for i, v := range s {
		u := intconv.Wrap[uint32](v)
		out[i*4+0] = intconv.Wrap[byte](u)
		out[i*4+1] = intconv.Wrap[byte](u >> 8)
		out[i*4+2] = intconv.Wrap[byte](u >> 16)
		out[i*4+3] = byte(u >> 24)
	}
	return out
}

func f32SliceToBytes(s []float32) []byte {
	out := make([]byte, len(s)*4)
	for i, v := range s {
		u := math.Float32bits(v)
		out[i*4+0] = intconv.Wrap[byte](u)
		out[i*4+1] = intconv.Wrap[byte](u >> 8)
		out[i*4+2] = intconv.Wrap[byte](u >> 16)
		out[i*4+3] = byte(u >> 24)
	}
	return out
}

func bytesToF32Slice(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		u := uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
		out[i] = math.Float32frombits(u)
	}
	return out
}

// TODO: add comment
func (m *LoadedModel) HiddenDim() int { return m.embLayout.HiddenDim }

// TODO: add comment
func (m *LoadedModel) MaxPositionEmbeddings() int { return m.embLayout.MaxPositionEmbeddings }

// MaxSeqLen is the longest token sequence (special tokens included) one forward pass takes: the position embedding
// table less the leading rows a fairseq-style checkpoint (XLM-R, formats.ModelConfig.PositionIDOffset) never indexes.
func (m *LoadedModel) MaxSeqLen() int {
	return m.embLayout.MaxPositionEmbeddings - int(m.cfg.PositionIDOffset)
}

// TODO: add comment
func (m *LoadedModel) TokenizeRaw(text string) ([]int32, error) {
	return m.tok.Encode(text, false, false)
}

// TODO: add comment
func (m *LoadedModel) ClsID() int32 { return m.tok.ClsID() }
func (m *LoadedModel) SepID() int32 { return m.tok.SepID() }

// TODO: add comment
// TODO: add comment
func (m *LoadedModel) Embed(sentence string) ([]float32, error) {
	ids, err := m.tok.Encode(sentence, true, true)
	if err != nil {
		return nil, fmt.Errorf("encoder: Embed: tokenize: %w", err)
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("encoder: Embed: empty token sequence")
	}
	tokenIDs32 := make([]int32, len(ids))
	typeIDs32 := make([]int32, len(ids))
	for i, id := range ids {
		tokenIDs32[i] = int32(id)
	}
	pooled, err := m.runPooled(tokenIDs32, typeIDs32)
	if err != nil {
		return nil, fmt.Errorf("encoder: Embed: %w", err)
	}
	return pooled, nil
}

// TODO: add comment
func (m *LoadedModel) EncodePairIDs(textA, textB string) (tokenIDs, tokenTypeIDs []int32, err error) {
	ids, types, err := m.tok.EncodePair(textA, textB)
	if err != nil {
		return nil, nil, err
	}
	if len(ids) == 0 {
		return nil, nil, fmt.Errorf("encoder: EncodePairIDs: empty token sequence")
	}
	return ids, types, nil
}

// TODO: add comment
func (m *LoadedModel) EncodeSingleIDs(text string) (tokenIDs, tokenTypeIDs []int32, err error) {
	ids, err := m.tok.Encode(text, true, true)
	if err != nil {
		return nil, nil, err
	}
	if len(ids) == 0 {
		return nil, nil, fmt.Errorf("encoder: EncodeSingleIDs: empty token sequence")
	}
	types := make([]int32, len(ids))
	return ids, types, nil
}

// TODO: add comment
func (m *LoadedModel) ForwardHidden(tokenIDs, tokenTypeIDs []int32) ([]float32, int, error) {
	dHidden, seqLen, err := m.runForward(tokenIDs, tokenTypeIDs)
	if err != nil {
		return nil, 0, fmt.Errorf("encoder: ForwardHidden: %w", err)
	}
	defer func() { _ = m.driver.Free(dHidden) }()

	hiddenDim := m.embLayout.HiddenDim
	outBytes := make([]byte, seqLen*hiddenDim*4)
	if err := m.driver.MemcpyD2H(outBytes, dHidden); err != nil {
		return nil, 0, err
	}
	return bytesToF32Slice(outBytes), seqLen, nil
}

// TODO: add comment
func (m *LoadedModel) ForwardHiddenDevice(tokenIDs, tokenTypeIDs []int32) (backend.DevicePtr, int, error) {
	dHidden, seqLen, err := m.runForward(tokenIDs, tokenTypeIDs)
	if err != nil {
		return nil, 0, fmt.Errorf("encoder: ForwardHiddenDevice: %w", err)
	}
	return dHidden, seqLen, nil
}

// TODO: add comment
func (m *LoadedModel) Driver() backend.GPUDriver { return m.driver }

// TODO: add comment
func (m *LoadedModel) Engine() backend.MathEngine { return m.eng }

// TODO: add comment
func (m *LoadedModel) Ctx() backend.DriverContext { return m.ctx }

func (m *LoadedModel) CLSHidden(tokenIDs, tokenTypeIDs []int32) ([]float32, error) {
	dCLS, err := m.CLSHiddenDevice(tokenIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}
	defer func() { _ = m.driver.Free(dCLS) }()

	hiddenDim := m.embLayout.HiddenDim
	outBytes := make([]byte, hiddenDim*4)
	if err := m.driver.MemcpyD2H(outBytes, dCLS); err != nil {
		return nil, err
	}
	return bytesToF32Slice(outBytes), nil
}

// TODO: add comment
func (m *LoadedModel) CLSHiddenDevice(tokenIDs, tokenTypeIDs []int32) (backend.DevicePtr, error) {
	dHidden, _, err := m.runForward(tokenIDs, tokenTypeIDs)
	if err != nil {
		return nil, fmt.Errorf("encoder: CLSHiddenDevice: %w", err)
	}
	defer func() { _ = m.driver.Free(dHidden) }()
	hiddenDim := m.embLayout.HiddenDim

	dCLS, err := m.driver.Alloc(int64(hiddenDim) * 4)
	if err != nil {
		return nil, err
	}
	if err := SelectCLS(m.ctx, dHidden, dCLS, hiddenDim); err != nil {
		_ = m.driver.Free(dCLS)
		return nil, fmt.Errorf("encoder: CLSHiddenDevice: %w", err)
	}
	return dCLS, nil
}

// TODO: add comment
func (m *LoadedModel) PoolerDevice(dCLSHidden backend.DevicePtr) (backend.DevicePtr, error) {
	if m.embLayout.PoolerDenseWeightOffset < 0 {
		return dCLSHidden, nil
	}
	hiddenDim := m.embLayout.HiddenDim
	bytes := int64(hiddenDim) * 4
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.pooler == nil {
		dW := m.dEmb.Offset(m.embLayout.PoolerDenseWeightOffset, int64(hiddenDim*hiddenDim)*4)
		var dB backend.DevicePtr
		if m.embLayout.PoolerDenseBiasOffset >= 0 {
			dB = m.dEmb.Offset(m.embLayout.PoolerDenseBiasOffset, bytes)
		}
		p := prog.NewPlan(m.eng, m.ctx)
		in, out := p.Input(bytes), p.Input(bytes)
		p.Call("MatMulCustom", in, dW, out, 1, hiddenDim, hiddenDim, false, true)
		if dB != nil {
			p.Call("BiasAdd", out, dB, out, 1, hiddenDim)
		}
		p.Call("SoftCap", out, out, float32(1.0), hiddenDim) // tanh
		c, err := p.Build()
		if err != nil {
			_ = m.driver.Free(dCLSHidden)
			return nil, fmt.Errorf("encoder: PoolerDevice: %w", err)
		}
		c.Aux = [2]backend.DevicePtr{in, out}
		m.pooler = c
	}
	io := m.pooler.Aux.([2]backend.DevicePtr)
	err := m.driver.MemcpyD2D(m.pooler.Ptr(io[0]), 0, dCLSHidden, 0, bytes)
	_ = m.driver.Free(dCLSHidden)
	if err != nil {
		return nil, fmt.Errorf("encoder: PoolerDevice: %w", err)
	}
	if err := m.pooler.Run(); err != nil {
		return nil, fmt.Errorf("encoder: PoolerDevice: %w", err)
	}
	dOut, err := m.driver.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	if err := m.driver.MemcpyD2D(dOut, 0, m.pooler.Ptr(io[1]), 0, bytes); err != nil {
		_ = m.driver.Free(dOut)
		return nil, fmt.Errorf("encoder: PoolerDevice: %w", err)
	}
	return dOut, nil
}

// runForward runs the compiled forward program of this sequence length and returns the hidden states [seqLen, hidden] in a
// fresh device buffer the caller owns.
func (m *LoadedModel) runForward(tokenIDs32, typeIDs32 []int32) (backend.DevicePtr, int, error) {
	seqLen := len(tokenIDs32)
	if err := m.checkInputs(tokenIDs32, typeIDs32); err != nil {
		return nil, 0, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	c, aux, err := m.forwardProgram(seqLen, fwdHidden, "", nil)
	if err != nil {
		return nil, 0, err
	}
	if err := m.stageAndRun(c, aux, tokenIDs32, typeIDs32); err != nil {
		return nil, 0, err
	}
	bytes := int64(seqLen) * int64(m.embLayout.HiddenDim) * 4
	dOut, err := m.driver.Alloc(bytes)
	if err != nil {
		return nil, 0, err
	}
	if err := m.driver.MemcpyD2D(dOut, 0, c.Ptr(aux.out), 0, bytes); err != nil {
		_ = m.driver.Free(dOut)
		return nil, 0, err
	}
	return dOut, seqLen, nil
}

// runPooled runs the program that also mean-pools the hidden states and returns the pooled vector on the host.
func (m *LoadedModel) runPooled(tokenIDs32, typeIDs32 []int32) ([]float32, error) {
	seqLen := len(tokenIDs32)
	if err := m.checkInputs(tokenIDs32, typeIDs32); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	c, aux, err := m.forwardProgram(seqLen, fwdPooled, "", nil)
	if err != nil {
		return nil, err
	}
	if err := m.stageAndRun(c, aux, tokenIDs32, typeIDs32); err != nil {
		return nil, err
	}
	out := make([]byte, m.embLayout.HiddenDim*4)
	if err := m.driver.MemcpyD2H(out, c.Ptr(aux.pooled)); err != nil {
		return nil, err
	}
	return bytesToF32Slice(out), nil
}

func (m *LoadedModel) checkInputs(tokenIDs32, typeIDs32 []int32) error {
	seqLen := len(tokenIDs32)
	if seqLen == 0 {
		return fmt.Errorf("empty token sequence")
	}
	if len(typeIDs32) != seqLen {
		return fmt.Errorf("tokenIDs/tokenTypeIDs length mismatch (%d vs %d)", seqLen, len(typeIDs32))
	}
	el := m.embLayout
	addPositionEmbeddings := m.cfg.Architecture != "deberta" || m.cfg.PositionBiasedInput
	if el.PositionEmbdOffset >= 0 && addPositionEmbeddings {
		if last := seqLen - 1 + int(m.cfg.PositionIDOffset); last >= el.MaxPositionEmbeddings {
			return fmt.Errorf("sequence length %d (last position id %d) exceeds the position embedding table of %d entries", seqLen, last, el.MaxPositionEmbeddings)
		}
	}
	return nil
}

func (m *LoadedModel) stageAndRun(c *prog.Compiled, aux *fwdAux, tokenIDs32, typeIDs32 []int32) error {
	if err := m.driver.MemcpyH2D(c.Ptr(aux.tok), i32ToBytes(tokenIDs32)); err != nil {
		return err
	}
	if err := m.driver.MemcpyH2D(c.Ptr(aux.typ), i32ToBytes(typeIDs32)); err != nil {
		return err
	}
	return c.Run()
}

// TODO: add comment
func (m *LoadedModel) Close() {
	m.mu.Lock()
	m.progs.Release()
	m.pooler.Release()
	m.pooler = nil
	m.mu.Unlock()
	if m.dEmb != nil {
		_ = m.driver.Free(m.dEmb)
	}
	for _, d := range m.dLayers {
		if d != nil {
			_ = m.driver.Free(d)
		}
	}
	if m.dRelEmbeddingsOwned && m.dRelEmbeddingsNormed != nil {
		_ = m.driver.Free(m.dRelEmbeddingsNormed)
	}
}
