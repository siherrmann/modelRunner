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

// UseMRoPE makes the graph build in progress rotate by three-axis positions. The batched runner sets it around the prefill programs of a request with
// an image, never around a decode program: a generated token has the same position on every axis. The LLaMA stack passes it on in
// blocks.LayerConfig, the Qwen 3.5 and Qwen 4 stacks through leadingRoPE. Gemma 4 has no such positions.
var UseMRoPE bool

// MRoPESections are the frequencies of the T and the H axis while UseMRoPE is set.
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

// Gemma4EStack is the stack of the Gemma 4 models with per-layer embeddings (E2B, E4B), which are prepared once before the first layer.
// pinned holds the pinned-row splits of streamed layers (nil = none).
func Gemma4EStack(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, defaultInterDim, defaultNHeads, defaultNKVHeads, defaultHeadDim, pleDim int,
	layerInterDims, layerHeadCounts, layerKVHeadCounts, layerHeadDims []uint32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	pleQuant gprogram.VMQuantType,
	kvSlots KVSlots,
	pinned map[int]blocks.FFNPinnedSplit,
) Stack {
	var pre func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder
	if pleDim > 0 {
		pre = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			projScale := float32(1.0 / math.Sqrt(float64(hiddenDim)))
			return b.PLEUpdateWithScale(mem.HiddenIn, mem.PLEScratch, mem.TokenIds, numLayers, pleDim, hiddenDim, projScale, pleQuant)
		}
	}
	isSWA := layoutsIsSWA(layouts)
	return Stack{NumLayers: numLayers, Pre: pre, Layer: func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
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
		return BuildGemma4EBlock(b, mem, l, layouts[l], layerBase,
			hiddenDim, interDim, nHeads, nKVHeads, headDim, pleDim, fallbackQuant, numLayers, batchSize, pinnedSplit(pinned, l), defaultHeadDim, kvSlots, isSWA)
	}}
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
