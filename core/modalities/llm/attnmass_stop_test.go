package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

func TestAttnMassStopLayers(t *testing.T) {
	dense := func(n int) []blocks.AttnMassLayer {
		out := make([]blocks.AttnMassLayer, n)
		for i := range out {
			out[i] = blocks.AttnMassLayer{Slot: i, Layer: -1}
		}
		return out
	}
	// a hybrid model of 8 layers: every 4th layer (3, 7) has attention, so 2 slots
	hybrid := []blocks.AttnMassLayer{{Slot: 0, Layer: 3}, {Slot: 1, Layer: 7}}
	hybridNoLayer := []blocks.AttnMassLayer{{Slot: 0, Layer: -1}, {Slot: 1, Layer: -1}}

	assert.Equal(t, 5, attnMassStopLayers(dense(8), 5, 8, false), "one tap per layer: the slot is the layer")
	assert.Equal(t, 0, attnMassStopLayers(dense(8), 8, 8, false), "the last layer weighted: nothing to cut")
	assert.Equal(t, 0, attnMassStopLayers(dense(8), 0, 8, false), "no weight")
	assert.Equal(t, 4, attnMassStopLayers(hybrid, 1, 8, true), "hybrid: stop behind layer 3 (the first attention layer)")
	assert.Equal(t, 0, attnMassStopLayers(hybrid, 2, 8, true), "hybrid: the last attention layer is the last layer")
	assert.Equal(t, 0, attnMassStopLayers(hybrid, 1, 8, false), "slots that are not layers and a model that is not hybrid: full")
	assert.Equal(t, 0, attnMassStopLayers(hybridNoLayer, 1, 8, true), "a builder that does not name its layers: full")
	assert.Equal(t, 0, attnMassStopLayers(dense(3), 9, 3, false), "weight past the slots")
}
