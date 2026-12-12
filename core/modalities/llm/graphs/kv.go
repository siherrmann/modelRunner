package graphs

import (
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

const (
	DEFAULT_KV_SLOTS KVSlots = 4096 // TODO: add info
)

// KVSlots is a per-sequence KV-cache position count: the real context ceiling
// for one load. It is a distinct type, not a plain int, because it has to be
// threaded through signatures that already take numLayers, nKVHeads, headDim
// and interDim as bare ints -- as a plain int a transposed argument would
// compile and then silently misaddress the whole KV cache.
//
// Whatever value reaches these layout functions MUST also reach
// gprogram.VMRuntimeState.MaxSeqLen for the same dispatch. gpuer's KV shaders
// index (h*maxSeqLen + pos)*headDim + d, so the Go-side stride and the
// shader-side stride are the same number and disagreeing on it sends a layer's
// writes into its neighbour's region.
//
// DefaultKVSlots is what every architecture hardcoded independently before
// round 3. It remains the fallback when a model reports no usable context
// length, not a hard limit -- see llm.ResolveContextSlots.
type KVSlots int

// DefaultKVSlots is the fallback per-sequence context ceiling.

// SlidingWindowFor is the sliding-window span of each layer of a model whose
// extractor reports layerIsSWA per layer (or, when it reports none, one window
// for every layer): the span for a windowed layer, 0 for a full-attention one.
// It is the rule the layer resolver applies to LayerConfig.IsSWA / SlidingWindow.
func SlidingWindowFor(layerIsSWA []bool, sliding int) func(int) int {
	return func(j int) int {
		if sliding <= 0 {
			return 0
		}
		if j < len(layerIsSWA) {
			if layerIsSWA[j] {
				return sliding
			}
			return 0
		}
		return sliding
	}
}

// layoutsWindowFor is SlidingWindowFor read off the resolved per-layer layouts.
func layoutsWindowFor(layouts []gkvcache.TransformerWeightsLayout) func(int) int {
	return func(j int) int {
		if j >= 0 && j < len(layouts) && layouts[j].IsSWA {
			return layouts[j].SlidingWindow
		}
		return 0
	}
}

// TODO: add comment
func kvSpec(slots KVSlots, batch, numLayers, nKVHeads, headDim int) kvlayout.Spec {
	return kvlayout.Spec{
		Slots:      int(slots),
		NumLayers:  numLayers,
		Batch:      batch,
		NumKVHeads: nKVHeads,
		HeadDim:    headDim,
	}
}
