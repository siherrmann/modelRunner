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

// Gemma4ELayerHeadDim is the KV head width of each Gemma-4 layer: swaHeadDim
// on a sliding-window layer (isSWA[j]), 512 on a global one.
func Gemma4ELayerHeadDim(isSWA []bool, swaHeadDim int) func(int) int {
	return func(j int) int { return gemma4ELayerHeadDim(isSWA, j, swaHeadDim) }
}

// gemma4ELayerHeadDim is Gemma4ELayerHeadDim for layer j.
func gemma4ELayerHeadDim(isSWA []bool, j, swaHeadDim int) int {
	if j < len(isSWA) && isSWA[j] {
		return swaHeadDim
	}
	return 512
}

// Gemma4EWindowFor is the sliding-window span of each Gemma-4 layer: the
// model's window (512 when it reports none) on a sliding-window layer
// (isSWA[j]), 0 on a global one.
func Gemma4EWindowFor(isSWA []bool, sliding int) func(int) int {
	if sliding <= 0 {
		sliding = 512
	}
	return func(j int) int {
		if j < len(isSWA) && isSWA[j] {
			return sliding
		}
		return 0
	}
}

// Gemma4ESpec is the KV layout spec of a Gemma-4 stack; isSWA says which layers
// are windowed and sliding is the model's sliding-window span, which decides how
// long the ring of each windowed layer is.
func Gemma4ESpec(slots KVSlots, batch, numLayers, nKVHeads, swaHeadDim, sliding int, isSWA []bool) kvlayout.Spec {
	spec := kvSpec(slots, batch, numLayers, nKVHeads, 0)
	spec.HeadDimFor = Gemma4ELayerHeadDim(isSWA, swaHeadDim)
	spec.WindowFor = Gemma4EWindowFor(isSWA, sliding)
	return spec
}

// Gemma4EKVLayout is the one-sequence KV layout of a Gemma-4 stack.
func Gemma4EKVLayout(slots KVSlots, numLayers, nKVHeads, swaHeadDim, sliding int, isSWA []bool) kvlayout.Layout {
	return kvlayout.Build(Gemma4ESpec(slots, 1, numLayers, nKVHeads, swaHeadDim, sliding, isSWA))
}

// Gemma4EBatchedKVLayout is the KV layout of a Gemma-4 stack decoding batch sequences.
func Gemma4EBatchedKVLayout(slots KVSlots, batch, numLayers, nKVHeads, swaHeadDim, sliding int, isSWA []bool) kvlayout.Layout {
	return kvlayout.Build(Gemma4ESpec(slots, batch, numLayers, nKVHeads, swaHeadDim, sliding, isSWA))
}

// layoutsIsSWA is the sliding-window flag of every resolved layer.
func layoutsIsSWA(layouts []gkvcache.TransformerWeightsLayout) []bool {
	out := make([]bool, len(layouts))
	for i, l := range layouts {
		out[i] = l.IsSWA
	}
	return out
}

// UseMRoPE / MRoPESections: set by the batched runner around an
// image-bearing request's PREFILL graph build ONLY (never the decode or
// speculative-verify builds -- see modalities/llm/batched.go and
// blocks.LayerConfig.UseMRoPE's doc comment for why decode never needs
// this). BuildLlamaBatchedKernel reads these into each layer's
// LayerConfig.UseMRoPE/MRoPESections; Gemma-4 and Qwen3.5 have no M-RoPE
// architecture today, so their builders never read these.
var UseMRoPE bool
var MRoPESections [2]int

// TODO: add comment
func BuildSingleGemma4ELayerKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layerIdx, numLayers int,
	hiddenDim, defaultInterDim, defaultNHeads, defaultNKVHeads, defaultHeadDim, pleDim int,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
	opts ...any,
) *gprogram.ProgramBuilder {
	if layerIdx >= len(layouts) {
		return b
	}
	layout := layouts[layerIdx]

	layerBase := uint64(0)
	if layerIdx < len(residentLayers) && residentLayers[layerIdx] != nil && residentLayers[0] != nil {
		layerBase = uint64(residentLayers[layerIdx].RawPointer() - residentLayers[0].RawPointer())
	}

	interDim := defaultInterDim
	if layout.IntermediateDim > 0 {
		interDim = layout.IntermediateDim
	}
	nHeads := defaultNHeads
	nKVHeads := defaultNKVHeads
	headDim := defaultHeadDim
	isSWA := layout.IsSWA

	if layout.HeadDim > 0 {
		headDim = int(layout.HeadDim)
	} else if isSWA {
		headDim = 256
	} else {
		headDim = 512
	}

	refLayer := layerIdx
	if layout.RefKVLayer >= 0 {
		refLayer = layout.RefKVLayer
	}
	isSharedKV := (refLayer != layerIdx)

	rotaryDim := 512
	if isSWA {
		rotaryDim = 256
	}
	if layout.RotaryDim > 0 {
		rotaryDim = int(layout.RotaryDim)
	}

	scaleVal := float32(1.0)
	if layout.LayerOutputScale > 0 {
		scaleVal = layout.LayerOutputScale
	}

	kvNKV := defaultNKVHeads
	if nKVHeads > 0 {
		kvNKV = nKVHeads
	}
	kvl := Gemma4EKVLayout(kvSlots, numLayers, kvNKV, defaultHeadDim, layout.SlidingWindow, layoutsIsSWA(layouts))
	kCacheOffset := kvl.KOffset(refLayer)
	vCacheOffset := kvl.VOffset(refLayer)

	thetaBase := float32(1000000.0)
	if layout.RoPETheta > 0 {
		thetaBase = layout.RoPETheta
	} else if isSWA {
		thetaBase = 10000.0
	}
	windowSize := 0
	if isSWA {
		windowSize = layout.SlidingWindow
		if windowSize <= 0 {
			windowSize = 512
		}
	}
	qkScale := float32(1.0)
	if layout.QKScale > 0 {
		qkScale = layout.QKScale
	}

	attnSoftcap := layout.AttnSoftcap
	rmsNormEPS := layout.RMSNormEPS
	if rmsNormEPS <= 0 {
		rmsNormEPS = 1e-6
	}
	normType := uint32(layout.NormType)

	cfg := blocks.LayerConfig{
		HiddenDim:     hiddenDim,
		InterDim:      interDim,
		NHeads:        nHeads,
		NKVHeads:      nKVHeads,
		HeadDim:       headDim,
		PLEDim:        pleDim,
		RotaryDim:     rotaryDim,
		ThetaBase:     thetaBase,
		QKScale:       qkScale,
		AttnSoftcap:   attnSoftcap,
		WindowSize:    windowSize,
		RingSlots:     kvl.RingOf(refLayer),
		IsSharedKV:    isSharedKV,
		IsSwiGLU:      false,
		RMSNormEPS:    rmsNormEPS,
		NormType:      normType,
		FallbackQuant: fallbackQuant,
		ScaleVal:      scaleVal,
		KCacheOffset:  kCacheOffset,
		BatchSize:     batchSize,
		VCacheOffset:  vCacheOffset,
	}

	return blocks.BuildTransformerLayer(b, mem, layout, layerBase, layerIdx, cfg)
}

// TODO: add comment
func BuildGemma4ELayered(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, defaultInterDim, defaultNHeads, defaultNKVHeads, defaultHeadDim, pleDim int,
	layerInterDims, layerHeadCounts, layerKVHeadCounts, layerHeadDims []uint32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	tokenEmbdQuant, pleQuant gprogram.VMQuantType,
	// tail
	finalNormOff, lmHeadOff, tokenEmbdOff uint64, headVocab int,
	headQuant gprogram.VMQuantType, finalSoftcap float32, normType uint32,
	// pinnedByLayer[l] (when present) routes cold layer l's FFN decode GEMVs through
	// the pinned-split path against the pinned-row store.
	pinnedByLayer map[int]blocks.FFNPinnedSplit,
	kvSlots KVSlots,
) (gengine.LayeredPrograms, error) {
	var buildPre func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder
	if pleDim > 0 && numLayers > 0 {
		buildPre = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			projScale := float32(1.0 / math.Sqrt(float64(hiddenDim)))
			b.PLEUpdateWithScale(mem.HiddenIn, mem.PLEScratch, mem.TokenIds, numLayers, pleDim, hiddenDim, projScale, pleQuant)
			return b
		}
	}

	isSWA := layoutsIsSWA(layouts)
	buildLayer := func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		interDim := defaultInterDim
		if l < len(layerInterDims) && layerInterDims[l] > 0 {
			interDim = int(layerInterDims[l])
		}
		nHeads := defaultNHeads
		if l < len(layerHeadCounts) && layerHeadCounts[l] > 0 {
			nHeads = int(layerHeadCounts[l])
		}
		nKVHeads := defaultNKVHeads
		if l < len(layerKVHeadCounts) && layerKVHeadCounts[l] > 0 {
			nKVHeads = int(layerKVHeadCounts[l])
		}
		headDim := defaultHeadDim
		if l < len(layouts) && layouts[l].HeadDim > 0 {
			headDim = int(layouts[l].HeadDim)
		} else if l < len(layerHeadDims) && layerHeadDims[l] > 0 {
			headDim = int(layerHeadDims[l])
		}
		layerBase := LayerBase(residentLayers, layerLogicalOffsets, l)
		var ffnPinned *blocks.FFNPinnedSplit
		if hs, ok := pinnedByLayer[l]; ok {
			hsCopy := hs
			ffnPinned = &hsCopy
		}
		return BuildGemma4EBlock(b, mem, l, layouts[l], layerBase,
			hiddenDim, interDim, nHeads, nKVHeads, headDim, pleDim, fallbackQuant, numLayers, batchSize, ffnPinned, defaultHeadDim, kvSlots, isSWA)
	}

	return BuildLayered(numLayers, buildPre, buildLayer, nil)
}

// TODO: add comment
func BuildGemma4EKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, defaultInterDim, defaultNHeads, defaultNKVHeads, defaultHeadDim, pleDim int,
	layerInterDims []uint32,
	layerHeadCounts []uint32,
	layerKVHeadCounts []uint32,
	layerHeadDims []uint32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
	opts ...any,
) *gprogram.ProgramBuilder {

	if pleDim > 0 && numLayers > 0 {
		projScale := float32(1.0 / math.Sqrt(float64(hiddenDim)))
		pleQuant := gprogram.QUANT_FP_32
		if len(opts) >= 5 {
			if q, ok := opts[4].(gprogram.VMQuantType); ok {
				pleQuant = q
			}
		} else if len(opts) >= 4 {
			if q, ok := opts[3].(gprogram.VMQuantType); ok {
				pleQuant = q
			}
		}
		b.PLEUpdateWithScale(mem.HiddenIn, mem.PLEScratch, mem.TokenIds, numLayers, pleDim, hiddenDim, projScale, pleQuant)
	}

	isSWA := layoutsIsSWA(layouts)
	for layerIdx := 0; layerIdx < layersToBuild(numLayers); layerIdx++ {
		interDim := defaultInterDim
		if layerIdx < len(layerInterDims) && layerInterDims[layerIdx] > 0 {
			interDim = int(layerInterDims[layerIdx])
		}
		nHeads := defaultNHeads
		if layerIdx < len(layerHeadCounts) && layerHeadCounts[layerIdx] > 0 {
			nHeads = int(layerHeadCounts[layerIdx])
		}
		nKVHeads := defaultNKVHeads
		if layerIdx < len(layerKVHeadCounts) && layerKVHeadCounts[layerIdx] > 0 {
			nKVHeads = int(layerKVHeadCounts[layerIdx])
		}
		headDim := defaultHeadDim
		if layerIdx < len(layouts) && layouts[layerIdx].HeadDim > 0 {
			headDim = int(layouts[layerIdx].HeadDim)
		} else if layerIdx < len(layerHeadDims) && layerHeadDims[layerIdx] > 0 {
			headDim = int(layerHeadDims[layerIdx])
		}

		layerBase := LayerBase(residentLayers, layerLogicalOffsets, layerIdx)

		b = BuildGemma4EBlock(
			b, mem, layerIdx,
			layouts[layerIdx], layerBase,
			hiddenDim, interDim, nHeads, nKVHeads, headDim, pleDim,
			fallbackQuant, numLayers, batchSize, nil, defaultHeadDim, kvSlots, isSWA,
		)
	}
	return b
}

// TODO: add comment
func BuildGemma4EBlock(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layerIdx int,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	hiddenDim, interDim, nHeads, nKVHeads, headDim, pleDim int,
	fallbackQuant gprogram.VMQuantType,
	numLayers int,
	batchSize int,
	ffnPinned *blocks.FFNPinnedSplit,
	swaHeadDim int, // headDim of the SWA (non-global) layers — for the KV-cache prefix-sum layout
	kvSlots KVSlots, // per-sequence context ceiling — must match VMRuntimeState.MaxSeqLen
	layerIsSWA []bool, // the sliding-window flag of every layer, for the KV-cache layout
) *gprogram.ProgramBuilder {
	isSWA := layout.IsSWA
	if layout.HeadDim > 0 {
		headDim = int(layout.HeadDim)
	}
	if swaHeadDim <= 0 {
		swaHeadDim = 256
	}

	refLayer := layerIdx
	if layout.RefKVLayer >= 0 {
		refLayer = layout.RefKVLayer
	}
	isSharedKV := (refLayer != layerIdx)

	rotaryDim := 512
	if isSWA {
		rotaryDim = 256
	}
	if layout.RotaryDim > 0 {
		rotaryDim = int(layout.RotaryDim)
	}

	scaleVal := float32(1.0)
	if layout.LayerOutputScale > 0 {
		scaleVal = layout.LayerOutputScale
	}

	kvl := Gemma4EKVLayout(kvSlots, numLayers, nKVHeads, swaHeadDim, layout.SlidingWindow, layerIsSWA)
	kCacheOffset := kvl.KOffset(refLayer)
	vCacheOffset := kvl.VOffset(refLayer)

	thetaBase := float32(1000000.0)
	if layout.RoPETheta > 0 {
		thetaBase = layout.RoPETheta
	} else if isSWA {
		thetaBase = 10000.0
	}
	windowSize := 0
	if isSWA {
		windowSize = layout.SlidingWindow
		if windowSize <= 0 {
			windowSize = 512
		}
	}

	qkScale := float32(1.0)
	if layout.QKScale > 0 {
		qkScale = layout.QKScale
	}

	attnSoftcap := layout.AttnSoftcap
	rmsNormEPS := layout.RMSNormEPS
	if rmsNormEPS <= 0 {
		rmsNormEPS = 1e-6
	}
	normType := uint32(layout.NormType)

	cfg := blocks.LayerConfig{
		HiddenDim:     hiddenDim,
		InterDim:      interDim,
		NHeads:        nHeads,
		NKVHeads:      nKVHeads,
		HeadDim:       headDim,
		PLEDim:        pleDim,
		RotaryDim:     rotaryDim,
		ThetaBase:     thetaBase,
		QKScale:       qkScale,
		AttnSoftcap:   attnSoftcap,
		WindowSize:    windowSize,
		RingSlots:     kvl.RingOf(refLayer),
		IsSharedKV:    isSharedKV,
		IsSwiGLU:      false,
		RMSNormEPS:    rmsNormEPS,
		NormType:      normType,
		FallbackQuant: fallbackQuant,
		ScaleVal:      scaleVal,
		KCacheOffset:  kCacheOffset,
		BatchSize:     batchSize,
		VCacheOffset:  vCacheOffset,
		FFNPinned:     ffnPinned,
	}

	return blocks.BuildTransformerLayer(b, mem, layout, layerBase, layerIdx, cfg)
}
