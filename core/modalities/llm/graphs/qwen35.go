// Package graphs: Qwen3.5 ("qwen35") hybrid Gated-DeltaNet architecture.
//
// This file is entirely additive -- it reuses gpuer's generic ProgramBuilder
// primitives and modelrunner/graph/blocks' architecture-agnostic pieces
// (BuildMLPBlock, BuildHighwayPLE -- both already no-op correctly for a
// model with no PLE weights) but writes its own attention/DeltaNet block
// builders rather than routing through blocks.BuildAttentionBlock, whose
// signature and internal assumptions (single fixed-width Q projection, no
// output gate) don't fit this architecture's full-attention sublayer. This
// keeps blocks/attention.go and blocks/layer.go completely untouched, so
// every existing architecture (Gemma-4, LLaMA-family) is provably
// unaffected -- see the plan file's Phase 3/4 regression notes.
//
// Two sublayer kinds alternate by layer index (ModelConfig.LayerIsLinearAttn,
// derived from real tensor presence, not a hardcoded formula -- see
// modelrunner/formats/gguf/layer_extractor.go):
//
//   - Full attention (~1 in 4 layers): ordinary GQA + partial RoPE, but with
//     a doubled-width Q projection ([query,gate] chunked per head) and a
//     sigmoid(gate) multiply on the attention output before Wo -- see
//     buildQwen35FullAttentionBlock.
//   - Gated DeltaNet (the rest): causal conv1d+SiLU -> reshape the combined
//     Q/K/V projection's row-interleaved GEMM output into planar Q/K/V
//     (DeinterleaveQKV) -> per-head L2-norm -> the recurrent delta-rule scan
//     (gpuer's new gated_delta_rule_kernel, with RMSNormGated fused into its
//     output) -- see buildQwen35DeltaNetBlock.
//
// Both sublayer kinds share the exact same MLP (BuildMLPBlock) and PLE
// highway (BuildHighwayPLE, a no-op here) -- only the attention step
// differs, mirroring blocks.BuildTransformerLayer's own step structure
// without needing to modify it.
package graphs

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// ---------------------------------------------------------------------
// Persistent buffer layout: DeltaNet recurrent state + conv history.
// ---------------------------------------------------------------------

// TODO: add comment
func Qwen35DeltaNetLayout(batch int, layerIsLinearAttn []bool, numVHeads, headDim, convDim, convKernel int) (stateOff, histOff map[int]uint64, totalStateFloats, totalHistFloats uint64) {
	if batch < 1 {
		batch = 1
	}
	perLayerStatePerSeq := uint64(numVHeads * headDim * headDim)
	perLayerHistPerSeq := uint64(convDim * (convKernel - 1))
	perLayerState := uint64(batch) * perLayerStatePerSeq
	perLayerHist := uint64(batch) * perLayerHistPerSeq

	stateOff = make(map[int]uint64)
	histOff = make(map[int]uint64)
	compactIdx := uint64(0)
	for l, isLinear := range layerIsLinearAttn {
		if isLinear {
			stateOff[l] = compactIdx * perLayerState
			histOff[l] = compactIdx * perLayerHist
			compactIdx++
		}
	}
	totalStateFloats = compactIdx * perLayerState
	totalHistFloats = compactIdx * perLayerHist
	return stateOff, histOff, totalStateFloats, totalHistFloats
}

// TODO: add comment
func Qwen35FullAttnKVLayout(slots KVSlots, batch int, layerIsLinearAttn []bool, nKVHeads, headDim int) (kOff map[int]uint64, totalKFloats, perSeqFloats, totalFloats uint64) {
	spec := kvSpec(slots, batch, len(layerIsLinearAttn), nKVHeads, headDim)
	spec.HasKV = func(l int) bool { return !layerIsLinearAttn[l] }
	l := kvlayout.Build(spec)
	return l.KOffsetMap, l.TotalKFloats, l.PerSeqFloats, l.TotalFloats
}

// ---------------------------------------------------------------------
// Scratch activation layout.
// ---------------------------------------------------------------------

// Qwen35Scratch holds the float offsets BuildQwen35BatchedKernel's two
// sublayer builders read/write, reused across every layer (the same way
// gengine.ActivationMemoryPlan's fields are reused across every Gemma-4/
// LLaMA layer) since layers run strictly sequentially within one dispatch.
// MLP is a real gengine.ActivationMemoryPlan (just the 6 fields
// blocks.BuildMLPBlock/BuildHighwayPLE actually read -- HiddenIn, FFNIn,
// FFNGate, FFNUp, FFNActOut, FFNDownOut) so those functions can be reused
// completely unmodified; qwen35's own head-count shapes don't fit
// gengine.CreateActivationMemoryPlan's single-nHeads assumption, so this
// type is populated by CreateQwen35Scratch below instead of that function.
type Qwen35Scratch struct {
	HiddenIn, NormIn uint64

	// Full-attention sublayer.
	QGateRaw   uint64 // [rows, nHeads, 2*headDim] -- raw doubled Q projection
	ActQ       uint64 // [rows, nHeads, headDim] -- deinterleaved query half
	Gate       uint64 // [rows, nHeads, headDim] -- deinterleaved gate half
	ActK       uint64 // [rows, nKVHeads, headDim]
	ActV       uint64 // [rows, nKVHeads, headDim]
	AttnScores uint64 // [B, nHeads, 16, headDim+2] -- FlashAttentionBatchedDecodeSplit partials
	AttnOut    uint64 // [rows, nHeads, headDim]

	// Gated DeltaNet sublayer.
	MixedQKVRaw  uint64 // [rows, convDim] -- raw attn_qkv projection, pre-conv
	MixedQKVConv uint64 // [rows, convDim] -- post conv1d+SiLU, ROW-INTERLEAVED (each row's Q/K/V channels contiguous, the natural GEMM/conv layout)
	QKVPlanar    uint64 // [Q(rows*keyDim), K(rows*keyDim), V(rows*valueDim)] -- DeinterleaveQKV's PLANAR reshape of MixedQKVConv; MUST immediately precede BetaRaw with no gap (see buildQwen35DeltaNetBlock's GatedDeltaRule call)
	BetaRaw      uint64 // [rows, numVHeads]
	AlphaRaw     uint64 // [rows, numVHeads]
	ZGate        uint64 // [rows, valueDim] -- attn_gate projection
	DeltaOut     uint64 // [rows, valueDim] -- recurrence+RMSNormGated output, pre out_proj

	MLP gengine.ActivationMemoryPlan

	TotalFloats uint64
}

// TODO: add comment
func CreateQwen35Scratch(hiddenDim, interDim int, fullAttnNHeads, fullAttnNKVHeads, fullAttnHeadDim int, numVHeads, numKHeads, deltaHeadDim, convDim int, batchB, rows int) Qwen35Scratch {
	var s Qwen35Scratch
	var curr uint64

	valueDim := numVHeads * deltaHeadDim

	s.HiddenIn = curr
	curr += uint64(hiddenDim * rows)
	s.NormIn = curr
	curr += uint64(hiddenDim * rows)

	s.QGateRaw = curr
	curr += uint64(rows * fullAttnNHeads * fullAttnHeadDim * 2)
	s.ActQ = curr
	curr += uint64(rows * fullAttnNHeads * fullAttnHeadDim)
	s.Gate = curr
	curr += uint64(rows * fullAttnNHeads * fullAttnHeadDim)
	s.ActK = curr
	curr += uint64(rows * fullAttnNKVHeads * fullAttnHeadDim)
	s.ActV = curr
	curr += uint64(rows * fullAttnNKVHeads * fullAttnHeadDim)
	s.AttnScores = curr
	nRows := rows
	if nRows < 1 {
		nRows = 1
	}
	curr += uint64(nRows * fullAttnNHeads * 16 * (fullAttnHeadDim + 2))
	s.AttnOut = curr
	curr += uint64(rows * fullAttnNHeads * fullAttnHeadDim)

	s.MixedQKVRaw = curr
	curr += uint64(rows * convDim)
	s.MixedQKVConv = curr
	curr += uint64(rows * convDim)
	s.QKVPlanar = curr
	curr += uint64(rows * convDim)
	s.BetaRaw = curr
	curr += uint64(rows * numVHeads)
	s.AlphaRaw = curr
	curr += uint64(rows * numVHeads)
	s.ZGate = curr
	curr += uint64(rows * valueDim)
	s.DeltaOut = curr
	curr += uint64(rows * valueDim)

	s.MLP.HiddenIn = s.HiddenIn
	s.MLP.FFNIn = curr
	curr += uint64(hiddenDim * rows)
	s.MLP.FFNGate = curr
	curr += uint64(interDim * rows)
	s.MLP.FFNUp = curr
	curr += uint64(interDim * rows)
	s.MLP.FFNActOut = curr
	curr += uint64(interDim * rows)
	s.MLP.FFNDownOut = curr
	curr += uint64(hiddenDim * rows)

	s.TotalFloats = curr
	return s
}

// ---------------------------------------------------------------------
// Per-layer block builders.
// ---------------------------------------------------------------------

// TODO: add comment
func buildQwen35FullAttentionBlock(
	b *gprogram.ProgramBuilder,
	s Qwen35Scratch,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	nHeads, nKVHeads, headDim, hiddenDim int,
	rotaryDim int,
	thetaBase float32,
	kCacheOffset, vCacheOffset uint64,
	rmsNormEPS float32,
	normType uint32,
	fallbackQuant gprogram.VMQuantType,
	batchB, rows int,
	rot *blocks.ActivationRotation,
) *gprogram.ProgramBuilder {
	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}
	wInputNorm := getOff(layout.InputRMSNormOffset)
	wQ := getOff(layout.WqOffset)
	wK := getOff(layout.WkOffset)
	wV := getOff(layout.WvOffset)
	wWo := getOff(layout.WoOffset)
	wQNorm := getOff(layout.WqNormOffset)
	wKNorm := getOff(layout.WkNormOffset)

	quantQ := blocks.ToVMQuant(layout.WqQuant, fallbackQuant)
	quantK := blocks.ToVMQuant(layout.WkQuant, fallbackQuant)
	quantV := blocks.ToVMQuant(layout.WvQuant, fallbackQuant)
	quantWo := blocks.ToVMQuant(layout.WoQuant, fallbackQuant)

	qkScale := float32(1.0 / math.Sqrt(float64(headDim)))

	b = b.RMSNormBatched(s.HiddenIn, wInputNorm, s.NormIn, hiddenDim, rmsNormEPS, normType, rows)
	b = rot.Forward(b, s.NormIn, rows, hiddenDim)
	b = b.QuantizedGEMM(s.NormIn, wQ, s.QGateRaw, rows, hiddenDim, nHeads*headDim*2, quantQ)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_q", s.NormIn, s.QGateRaw, rows)
	b = b.DeinterleaveHalves(s.QGateRaw, s.ActQ, s.Gate, rows, nHeads, headDim)
	b = b.
		QuantizedGEMM(s.NormIn, wK, s.ActK, rows, hiddenDim, nKVHeads*headDim, quantK).
		QuantizedGEMM(s.NormIn, wV, s.ActV, rows, hiddenDim, nKVHeads*headDim, quantV)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_k", s.NormIn, s.ActK, rows)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_v", s.NormIn, s.ActV, rows)

	b = b.QKVNorm(s.ActQ, s.ActK, 0, wQNorm, wKNorm, rows*nHeads, rows*nKVHeads, headDim, rmsNormEPS, 0x100|1)
	b = b.RoPEAdvanced(s.ActQ, s.ActK, nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
		Mode: gprogram.RO_PE_NEO_X, RotaryDim: rotaryDim, ThetaBase: thetaBase, BatchedDecode: true,
	})
	b = blocks.RotateForQuantizedKV(b, s.ActQ, rows, nHeads, headDim)
	b = blocks.RotateForQuantizedKV(b, s.ActK, rows, nKVHeads, headDim)
	b = blocks.RotateForQuantizedKV(b, s.ActV, rows, nKVHeads, headDim)
	b = b.KVStoreBatchedDecode(s.ActK, s.ActV, kCacheOffset, vCacheOffset, nKVHeads, headDim, 0, false)

	bN := rows
	if bN < 1 {
		bN = 1
	}
	b = b.FlashAttentionBatchedDecodeSplit(s.ActQ, kCacheOffset, vCacheOffset, s.AttnOut, s.AttnScores, bN, nHeads, nKVHeads, headDim, qkScale, 0, 0)
	b = blocks.AttnMassTap(b, s.ActQ, kCacheOffset, bN, nHeads, nKVHeads, headDim, qkScale, 0, 0, 0, false, false, 0) // measurement tap (off unless blocks.AttnMassBuild); the DeltaNet layers of this model have no softmax attention and no slot
	b = blocks.RotateForQuantizedKV(b, s.AttnOut, bN, nHeads, headDim)
	b = b.Sigmoid(s.Gate, s.Gate, rows*nHeads*headDim)
	b = b.ElementwiseMul(s.AttnOut, s.Gate, s.AttnOut, rows*nHeads*headDim)
	b = rot.Forward(b, s.AttnOut, rows, nHeads*headDim)
	b = b.QuantizedGEMM(s.AttnOut, wWo, s.MLP.FFNDownOut, rows, nHeads*headDim, hiddenDim, quantWo)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_output", s.AttnOut, s.MLP.FFNDownOut, rows)

	b = b.ResidualAdd(s.HiddenIn, s.MLP.FFNDownOut, s.HiddenIn, rows*hiddenDim, 1.0)
	return b
}

// TODO: add comment
func buildQwen35DeltaNetBlock(
	b *gprogram.ProgramBuilder,
	s Qwen35Scratch,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	numVHeads, numKHeads, headDim, hiddenDim, convKernel int,
	stateOffset, convHistoryOffset uint64,
	rmsNormEPS float32,
	normType uint32,
	fallbackQuant gprogram.VMQuantType,
	batchB, rowsPerSeq int,
	rot *blocks.ActivationRotation,
) *gprogram.ProgramBuilder {
	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}
	wInputNorm := getOff(layout.InputRMSNormOffset)
	wQKV := getOff(layout.SSMQKVOffset)
	wGate := getOff(layout.SSMGateOffset)
	wAlpha := getOff(layout.SSMAlphaOffset)
	wBeta := getOff(layout.SSMBetaOffset)
	wConv := getOff(layout.SSMConv1DOffset)
	wOut := getOff(layout.SSMOutOffset)
	ssmABiasNorm := getOff(layout.SSMAOffset)

	quantQKV := blocks.ToVMQuant(layout.SSMQKVQuant, fallbackQuant)
	quantGate := blocks.ToVMQuant(layout.SSMGateQuant, fallbackQuant)
	quantAlpha := blocks.ToVMQuant(layout.SSMAlphaQuant, fallbackQuant)
	quantBeta := blocks.ToVMQuant(layout.SSMBetaQuant, fallbackQuant)

	keyDim := numKHeads * headDim
	valueDim := numVHeads * headDim
	convDim := 2*keyDim + valueDim
	rows := batchB * rowsPerSeq

	b = b.RMSNormBatched(s.HiddenIn, wInputNorm, s.NormIn, hiddenDim, rmsNormEPS, normType, rows)
	b = b.
		QuantizedGEMM(s.NormIn, wAlpha, s.AlphaRaw, rows, hiddenDim, numVHeads, quantAlpha).
		QuantizedGEMM(s.NormIn, wBeta, s.BetaRaw, rows, hiddenDim, numVHeads, quantBeta)
	b = rot.Forward(b, s.NormIn, rows, hiddenDim)
	b = b.
		QuantizedGEMM(s.NormIn, wQKV, s.MixedQKVRaw, rows, hiddenDim, convDim, quantQKV).
		QuantizedGEMM(s.NormIn, wGate, s.ZGate, rows, hiddenDim, valueDim, quantGate)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_qkv", s.NormIn, s.MixedQKVRaw, rows)
	b = blocks.AddLoRA(b, s.MLP, layout, "attn_gate", s.NormIn, s.ZGate, rows)

	b = b.CausalConv1DSiLU(s.MixedQKVRaw, wConv, convHistoryOffset, s.MixedQKVConv, rows, convDim, convKernel, rowsPerSeq)

	b = b.DeinterleaveQKV(s.MixedQKVConv, s.QKVPlanar, rows, keyDim, valueDim)

	qOff := s.QKVPlanar
	kOff := qOff + uint64(rows*keyDim)
	const l2Eps = 1e-6
	b = b.L2NormQK(qOff, rows, numKHeads, headDim, l2Eps)
	b = b.L2NormQK(kOff, rows, numKHeads, headDim, l2Eps)
	b = b.Scale(qOff, qOff, rows*keyDim, float32(1.0/math.Sqrt(float64(headDim))))

	b = b.GatedDeltaRule(stateOffset, qOff, ssmABiasNorm, s.DeltaOut, batchB, rowsPerSeq, numVHeads, numKHeads, headDim, 1e-6, backend.DELTANET_GATE_SILU)

	outIn := s.DeltaOut
	if rot != nil {
		b = rot.ForwardGrouped(b, s.DeltaOut, s.ZGate, rows, valueDim)
		outIn = s.ZGate
	}
	b = b.QuantizedGEMM(outIn, wOut, s.MLP.FFNDownOut, rows, valueDim, hiddenDim, blocks.ToVMQuant(layout.SSMOutQuant, fallbackQuant))
	b = blocks.AddLoRA(b, s.MLP, layout, "ssm_out", outIn, s.MLP.FFNDownOut, rows)
	b = b.ResidualAdd(s.HiddenIn, s.MLP.FFNDownOut, s.HiddenIn, rows*hiddenDim, 1.0)
	return b
}

// ---------------------------------------------------------------------
// Top-level per-layer loop.
// ---------------------------------------------------------------------

// Qwen35Config bundles BuildQwen35BatchedKernel's per-call parameters.
type Qwen35Config struct {
	HiddenDim, InterDim                               int
	FullAttnNHeads, FullAttnNKVHeads, FullAttnHeadDim int
	NumVHeads, NumKHeads, DeltaHeadDim, ConvKernel    int
	RopeTheta                                         float32
	FallbackQuant                                     gprogram.VMQuantType
	BatchB, RowsPerSeq                                int // dispatch shape: BatchB sequences x RowsPerSeq positions each

	// Rotation is non-nil for Hadamard-folded checkpoints (Prism ternary Bonsai): every folded
	// projection's input is rotated first (see blocks.ActivationRotation).
	Rotation *blocks.ActivationRotation

	// PinnedByLayer[l], when present, routes cold layer l's FFN decode GEMVs
	// through blocks.QuantizedGEMVPinnedSplit instead of a plain GEMV -- see
	// gemma4E.go's identical pinnedByLayer parameter for the shared mechanism.
	// nil (the zero value) means every layer falls back to a plain GEMV,
	// exactly like before this field existed.
	PinnedByLayer map[int]blocks.FFNPinnedSplit

	// LoRARank/LoRAMaxOut: the low-rank adapter branch (0 = model loaded without LoRA support); the
	// widest adapted projection output sizes the shared delta scratch.
	LoRARank, LoRAMaxOut int
}

// TODO: add comment
func BuildQwen35BatchedKernel(
	b *gprogram.ProgramBuilder,
	cfg Qwen35Config,
	numLayers int,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fullAttnKVOffsets map[int]uint64, fullAttnTotalKFloats uint64,
	deltaStateOffsets, deltaHistOffsets map[int]uint64,
) *gprogram.ProgramBuilder {
	layerFn := qwen35LayerBuilder(cfg, layouts, residentLayers, layerLogicalOffsets, fullAttnKVOffsets, fullAttnTotalKFloats, deltaStateOffsets, deltaHistOffsets)
	for l := 0; l < layersToBuild(numLayers); l++ {
		blocks.AttnMassCurrentLayer = l // the measurement tap (if on) records which layer its slot is in
		b = layerFn(b, l)
	}
	blocks.AttnMassCurrentLayer = -1
	return b
}

// TODO: add comment
func BuildQwen35Layered(
	cfg Qwen35Config,
	numLayers int,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fullAttnKVOffsets map[int]uint64, fullAttnTotalKFloats uint64,
	deltaStateOffsets, deltaHistOffsets map[int]uint64,
) (gengine.LayeredPrograms, error) {
	layerFn := qwen35LayerBuilder(cfg, layouts, residentLayers, layerLogicalOffsets, fullAttnKVOffsets, fullAttnTotalKFloats, deltaStateOffsets, deltaHistOffsets)
	return BuildLayered(numLayers, nil, layerFn, nil)
}

// TODO: add comment
func qwen35LayerBuilder(
	cfg Qwen35Config,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fullAttnKVOffsets map[int]uint64, fullAttnTotalKFloats uint64,
	deltaStateOffsets, deltaHistOffsets map[int]uint64,
) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
	rows := cfg.BatchB * cfg.RowsPerSeq
	if rows < 1 {
		rows = 1
	}
	scratch := CreateQwen35Scratch(cfg.HiddenDim, cfg.InterDim, cfg.FullAttnNHeads, cfg.FullAttnNKVHeads, cfg.FullAttnHeadDim, cfg.NumVHeads, cfg.NumKHeads, cfg.DeltaHeadDim, 2*cfg.NumKHeads*cfg.DeltaHeadDim+cfg.NumVHeads*cfg.DeltaHeadDim, cfg.BatchB, rows).WithLoRA(rows, cfg.LoRARank, cfg.LoRAMaxOut)

	return func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		var layout gkvcache.TransformerWeightsLayout
		if l < len(layouts) {
			layout = layouts[l]
		}

		layerBase := LayerBase(residentLayers, layerLogicalOffsets, l)

		eps := layout.RMSNormEPS
		if eps <= 0 {
			eps = 1e-5
		}
		normType := uint32(layout.NormType)

		if layout.FFNRMSNormOffset < 0 {
			layout.FFNRMSNormOffset = layout.PostAttnRMSNormOffset
		}

		if layout.IsLinearAttn {
			stateOff := deltaStateOffsets[l]
			histOff := deltaHistOffsets[l]
			{
				b = buildQwen35DeltaNetBlock(b, scratch, layout, layerBase,
					cfg.NumVHeads, cfg.NumKHeads, cfg.DeltaHeadDim, cfg.HiddenDim, cfg.ConvKernel,
					stateOff, histOff, eps, normType, cfg.FallbackQuant, cfg.BatchB, cfg.RowsPerSeq, cfg.Rotation)
			}
		} else {
			rotaryDim := cfg.FullAttnHeadDim
			if layout.RotaryDim > 0 {
				rotaryDim = int(layout.RotaryDim)
			}
			theta := cfg.RopeTheta
			if layout.RoPETheta > 0 {
				theta = layout.RoPETheta
			}
			kOff := fullAttnKVOffsets[l]
			vOff := fullAttnTotalKFloats + kOff
			{
				b = buildQwen35FullAttentionBlock(b, scratch, layout, layerBase,
					cfg.FullAttnNHeads, cfg.FullAttnNKVHeads, cfg.FullAttnHeadDim, cfg.HiddenDim,
					rotaryDim, theta, kOff, vOff, eps, normType, cfg.FallbackQuant, cfg.BatchB, rows, cfg.Rotation)
			}
		}

		{
			var pinned *blocks.FFNPinnedSplit
			if hs, ok := cfg.PinnedByLayer[l]; ok {
				hsCopy := hs
				pinned = &hsCopy
			}
			fuseMLPResidual := blocks.CanFuseMLPDownResidual(layout, pinned, rows, cfg.FallbackQuant)
			b = blocks.BuildMLPBlock(b, scratch.MLP, layout, layerBase, cfg.HiddenDim, cfg.InterDim, eps, normType, cfg.FallbackQuant, true, rows, pinned, fuseMLPResidual, cfg.Rotation)
			if !fuseMLPResidual {
				b = b.ResidualAdd(scratch.HiddenIn, scratch.MLP.FFNDownOut, scratch.HiddenIn, rows*cfg.HiddenDim, 1.0)
			}
		}
		b = blocks.BuildHighwayPLE(b, scratch.MLP, layout, layerBase, cfg.HiddenDim, 0, l, eps, normType, cfg.FallbackQuant, rows)
		return b
	}
}

// WithLoRA reserves the low-rank adapter scratch (see gengine.ActivationMemoryPlan.WithLoRA) after
// the scratch's existing regions, in the MLP plan the attention and delta-net blocks pass to
// blocks.AddLoRA as well. Unchanged for rank <= 0.
func (s Qwen35Scratch) WithLoRA(rows, rank, maxOut int) Qwen35Scratch {
	if rank <= 0 {
		return s
	}
	s.MLP.LoRATmp = s.TotalFloats
	s.MLP.LoRADelta = s.MLP.LoRATmp + uint64(rows*rank)
	s.TotalFloats = s.MLP.LoRADelta + uint64(rows*maxOut)
	return s
}
