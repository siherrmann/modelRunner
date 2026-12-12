package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// pieces is a layered build of n pieces, with the weight layer of each when the pieces are not the layers.
func pieces(n int, layerOf ...int) gengine.LayeredPrograms {
	return gengine.LayeredPrograms{Layers: make([]*gprogram.KernelProgram, n), LayerOf: layerOf}
}

func Test_newStreamPlan(t *testing.T) {
	t.Run("a stack of one piece per layer streams its tail", func(t *testing.T) {
		p := newStreamPlan(pieces(6), 4)
		for i := 0; i < 4; i++ {
			assert.Equalf(t, i, p.layer(i), "piece %d", i)
			assert.Falsef(t, p.cold(i), "piece %d is resident", i)
			assert.Equalf(t, -1, p.rank(i), "piece %d", i)
			assert.Equalf(t, -1, p.cache(i), "piece %d", i)
		}
		assert.Equal(t, 2, p.numCold())
		assert.Equal(t, []int{4, 5}, p.coldSeq)
		assert.Equal(t, 0, p.rank(4))
		assert.Equal(t, 1, p.rank(5))
		assert.Equal(t, 0, p.cache(4), "the cold cache is indexed from the first cold layer")
		assert.Equal(t, 1, p.cache(5))
	})

	t.Run("a looped stack maps every visit onto its own layer", func(t *testing.T) {
		// two prelude layers, a core of 2 layers over 3 passes, one coda layer
		layerOf := []int{0, 1, 2, 3, 2, 3, 2, 3, 4}
		p := newStreamPlan(pieces(len(layerOf), layerOf...), 3)
		assert.Equal(t, 2, p.layer(4), "the second pass visits layer 2 again")
		assert.False(t, p.cold(0))
		assert.False(t, p.cold(2), "layer 2 is resident, so every visit of it is")
		assert.False(t, p.cold(4))
		assert.True(t, p.cold(3), "layer 3 is cold in every pass")
		assert.True(t, p.cold(5))
		assert.True(t, p.cold(8))
	})

	t.Run("the cold pieces of a looped stack are not a contiguous tail", func(t *testing.T) {
		layerOf := []int{0, 1, 2, 3, 2, 3, 2, 3, 4}
		p := newStreamPlan(pieces(len(layerOf), layerOf...), 3)
		require.Equal(t, []int{3, 5, 7, 8}, p.coldSeq, "the visits of layer 3 in each pass, then the coda")
		assert.Equal(t, 0, p.rank(3))
		assert.Equal(t, 1, p.rank(5))
		assert.Equal(t, 3, p.rank(8))
		assert.Equal(t, 4, p.numCold())
	})

	t.Run("the visits of one cold layer share its cached copy", func(t *testing.T) {
		layerOf := []int{0, 1, 2, 3, 2, 3, 2, 3, 4}
		p := newStreamPlan(pieces(len(layerOf), layerOf...), 3)
		assert.Equal(t, 0, p.cache(3))
		assert.Equal(t, 0, p.cache(5), "the second visit of layer 3 reads the copy the first one left")
		assert.Equal(t, 0, p.cache(7))
		assert.Equal(t, 1, p.cache(8), "the coda layer has its own")
	})

	t.Run("every layer resident means nothing to stage", func(t *testing.T) {
		p := newStreamPlan(pieces(4), 4)
		assert.Zero(t, p.numCold())
		assert.Empty(t, p.coldSeq)
	})
}

func Test_streamPlan_coldAt(t *testing.T) {
	p := newStreamPlan(pieces(5, 0, 1, 1, 2, 3), 2)
	t.Run("gives the piece of a cold rank", func(t *testing.T) {
		assert.Equal(t, 3, p.coldAt(0))
		assert.Equal(t, 4, p.coldAt(1))
	})
	t.Run("past the end there is nothing to stage", func(t *testing.T) {
		assert.Equal(t, -1, p.coldAt(2))
		assert.Equal(t, -1, p.coldAt(-1))
	})
}
