package graphs

import (
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// Gemma4ABatchedKVLayout is the KV layout of a Gemma-4 MoE stack decoding batch
// sequences; isSWA says which layers are windowed.
func Gemma4ABatchedKVLayout(slots KVSlots, batch, numLayers, nKVHeads, headDim, sliding int, isSWA []bool) kvlayout.Layout {
	if nKVHeads < 1 {
		nKVHeads = 1
	}
	if headDim < 1 {
		headDim = 256
	}
	spec := kvSpec(slots, batch, numLayers, nKVHeads, headDim)
	spec.WindowFor = Gemma4EWindowFor(isSWA, sliding)
	return kvlayout.Build(spec)
}

// slidingWindowOf is the sliding-window span the layers report (they all report
// the same one), 0 when none does.
func slidingWindowOf(layouts []gkvcache.TransformerWeightsLayout) int {
	for _, l := range layouts {
		if l.SlidingWindow > 0 {
			return l.SlidingWindow
		}
	}
	return 0
}

// Gemma4AStack is the stack of the Gemma 4 models without per-layer embeddings. pinned holds the pinned-row splits of streamed layers
// (nil = none).
func Gemma4AStack(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	hiddenDim, defaultInterDim, defaultNHeads, defaultNKVHeads, defaultHeadDim int,
	layerInterDims, layerHeadCounts, layerKVHeadCounts, layerHeadDims []uint32,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
	kvSlots KVSlots,
	pinned map[int]blocks.FFNPinnedSplit,
) Stack {
	kvl := Gemma4ABatchedKVLayout(kvSlots, batchSize, numLayers, defaultNKVHeads, defaultHeadDim, slidingWindowOf(layouts), layoutsIsSWA(layouts))

	return Stack{NumLayers: numLayers, Layer: func(b *gprogram.ProgramBuilder, layerIdx int) *gprogram.ProgramBuilder {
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

		var layout gkvcache.TransformerWeightsLayout
		if layerIdx < len(layouts) {
			layout = layouts[layerIdx]
		}

		isSWA := layout.IsSWA
		rotaryDim := headDim
		if layout.RotaryDim > 0 {
			rotaryDim = int(layout.RotaryDim)
		}
		thetaBase := float32(1000000.0)
		if isSWA {
			thetaBase = 10000.0
		}
		if layout.RoPETheta > 0 {
			thetaBase = layout.RoPETheta
		}
		windowSize := layout.SlidingWindow
		if isSWA && windowSize <= 0 {
			windowSize = 512
		}
		qkScale := float32(1.0)
		if layout.QKScale > 0 {
			qkScale = layout.QKScale
		}
		eps := layout.RMSNormEPS
		if eps <= 0 {
			eps = 1e-6
		}
		refLayer := layerIdx
		if layout.RefKVLayer >= 0 && layout.RefKVLayer < numLayers {
			refLayer = int(layout.RefKVLayer)
		}

		layerBase := LayerBase(residentLayers, layerLogicalOffsets, layerIdx)

		cfg := blocks.LayerConfig{
			HiddenDim:     hiddenDim,
			InterDim:      interDim,
			NHeads:        nHeads,
			NKVHeads:      nKVHeads,
			HeadDim:       headDim,
			PLEDim:        0,
			RotaryDim:     rotaryDim,
			ThetaBase:     thetaBase,
			QKScale:       qkScale,
			AttnSoftcap:   layout.AttnSoftcap,
			WindowSize:    windowSize,
			RingSlots:     kvl.RingOf(refLayer),
			IsSharedKV:    refLayer != layerIdx,
			IsSwiGLU:      false,
			RMSNormEPS:    eps,
			NormType:      uint32(layout.NormType),
			FallbackQuant: fallbackQuant,
			ScaleVal:      1.0,
			KCacheOffset:  kvl.KOffset(refLayer),
			VCacheOffset:  kvl.VOffset(refLayer),
			BatchSize:     batchSize,
			FFNPinned:     pinnedSplit(pinned, layerIdx),
		}

		return blocks.BuildTransformerLayer(b, mem, layout, layerBase, layerIdx, cfg)
	}}
}
