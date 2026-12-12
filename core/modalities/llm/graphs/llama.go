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

// LlamaBatchedKVLayout is the KV layout of a llama-family stack decoding batch
// sequences; windowFor gives each layer's sliding-window span (nil: none), see
// SlidingWindowFor.
func LlamaBatchedKVLayout(slots KVSlots, batch, numLayers, nKVHeads, headDim int, windowFor func(int) int) kvlayout.Layout {
	spec := kvSpec(slots, batch, numLayers, nKVHeads, headDim)
	spec.WindowFor = windowFor
	return kvlayout.Build(spec)
}

// TODO: add comment
func BuildLlamaBatchedKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, intermediateDim, nHeads, nKVHeads, headDim int,
	ropeTheta float32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
) *gprogram.ProgramBuilder {
	layerFn := llamaLayerBuilder(mem, numLayers, hiddenDim, intermediateDim, nHeads, nKVHeads, headDim,
		ropeTheta, layouts, residentLayers, layerLogicalOffsets, fallbackQuant, batchSize, kvSlots, nil)
	for l := 0; l < layersToBuild(numLayers); l++ {
		b = layerFn(b, l)
	}
	return b
}

// TODO: add comment
func BuildLlamaLayered(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, intermediateDim, nHeads, nKVHeads, headDim int,
	ropeTheta float32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
	// pinnedByLayer[l] (when present) routes streamed layer l's FFN decode GEMVs through the pinned-split path.
	pinnedByLayer map[int]blocks.FFNPinnedSplit,
) (gengine.LayeredPrograms, error) {
	layerFn := llamaLayerBuilder(mem, numLayers, hiddenDim, intermediateDim, nHeads, nKVHeads, headDim,
		ropeTheta, layouts, residentLayers, layerLogicalOffsets, fallbackQuant, batchSize, kvSlots, pinnedByLayer)
	return BuildLayered(numLayers, nil, layerFn, nil)
}

// TODO: add comment
func llamaLayerBuilder(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, intermediateDim, nHeads, nKVHeads, headDim int,
	ropeTheta float32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
	// pinnedByLayer[l] (when present) routes streamed layer l's FFN decode GEMVs through the pinned-split path.
	pinnedByLayer map[int]blocks.FFNPinnedSplit,
) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
	if ropeTheta <= 0 {
		ropeTheta = 10000.0
	}
	if headDim <= 0 && nHeads > 0 {
		headDim = hiddenDim / nHeads
	}
	if nKVHeads <= 0 {
		nKVHeads = nHeads
	}
	kvl := LlamaBatchedKVLayout(kvSlots, 1, numLayers, nKVHeads, headDim, layoutsWindowFor(layouts))

	return func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		var layout gkvcache.TransformerWeightsLayout
		if l < len(layouts) {
			layout = layouts[l]
		}
		layout.PostAttnRMSNormOffset = -1
		layout.PostRMSNormOffset = -1
		layout.PostFFWRMSNormOffset = -1
		layout.PostLayerNormOffset = -1
		layout.PostNormOffset = -1
		layout.InpGateOffset = -1
		layout.ProjOffset = -1
		layout.AttnSoftcap = 0
		layout.LayerOutputScale = 0

		hd := headDim
		if layout.HeadDim > 0 {
			hd = int(layout.HeadDim)
		}
		theta := ropeTheta
		if layout.RoPETheta > 0 {
			theta = layout.RoPETheta
		}
		rotaryDim := hd
		if layout.RotaryDim > 0 {
			rotaryDim = int(layout.RotaryDim)
		}
		qkScale := float32(1.0 / math.Sqrt(float64(hd)))
		if layout.QKScale > 0 {
			qkScale = layout.QKScale
		}
		eps := layout.RMSNormEPS
		if eps <= 0 {
			eps = 1e-5
		}
		refLayer := l
		if layout.RefKVLayer >= 0 && layout.RefKVLayer < numLayers {
			refLayer = int(layout.RefKVLayer)
		}

		layerBase := LayerBase(residentLayers, layerLogicalOffsets, l)

		cfg := blocks.LayerConfig{
			HiddenDim:   hiddenDim,
			InterDim:    intermediateDim,
			NHeads:      nHeads,
			NKVHeads:    nKVHeads,
			HeadDim:     hd,
			PLEDim:      0,
			RotaryDim:   rotaryDim,
			ThetaBase:   theta,
			QKScale:     qkScale,
			AttnSoftcap: layout.AttnSoftcap,
			WindowSize:  layoutsWindowFor(layouts)(l),
			RingSlots:   kvl.RingOf(refLayer),
			IsSharedKV:  refLayer != l,
			IsSwiGLU:    true,
			// Qwen3 normalises Q and K per head (q_norm / k_norm); LLaMA, Mistral, Qwen2 and SmolLM2 do not. No
			// member of the family normalises V.
			NoQKNorm:        layout.WqNormOffset < 0 || layout.WkNormOffset < 0,
			NoVNorm:         true,
			NoPostAttnNorm:  true,
			RoPEInterleaved: !layout.RoPEHalfSplit,
			HasQKVBias:      (layout.WqBiasOffset >= 0 || layout.WkBiasOffset >= 0 || layout.WvBiasOffset >= 0),
			UseMRoPE:        UseMRoPE,
			MRoPESections:   MRoPESections,
			RMSNormEPS:      eps,
			NormType:        uint32(layout.NormType),
			FallbackQuant:   fallbackQuant,
			ScaleVal:        1.0,
			KCacheOffset:    kvl.KOffset(refLayer),
			VCacheOffset:    kvl.VOffset(refLayer),
			BatchSize:       batchSize,
		}
		if ps, ok := pinnedByLayer[l]; ok {
			cfg.FFNPinned = &ps
		}

		return blocks.BuildTransformerLayer(b, mem, layout, layerBase, l, cfg)
	}
}
