package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
)

func TestSlidingWindowFor(t *testing.T) {
	t.Run("per-layer flags decide which layers are windowed", func(t *testing.T) {
		f := SlidingWindowFor([]bool{true, false, true}, 128)
		assert.Equal(t, 128, f(0))
		assert.Equal(t, 0, f(1))
		assert.Equal(t, 128, f(2))
	})

	t.Run("layers beyond the flag slice use the single window", func(t *testing.T) {
		f := SlidingWindowFor([]bool{false}, 64)
		assert.Equal(t, 0, f(0))
		assert.Equal(t, 64, f(1))
		assert.Equal(t, 64, f(100))
	})

	t.Run("no per-layer flags means every layer is windowed", func(t *testing.T) {
		f := SlidingWindowFor(nil, 32)
		for j := 0; j < 5; j++ {
			assert.Equal(t, 32, f(j), "layer %d", j)
		}
	})

	t.Run("a non-positive window disables windowing everywhere", func(t *testing.T) {
		for _, sliding := range []int{0, -1} {
			f := SlidingWindowFor([]bool{true, true}, sliding)
			assert.Equal(t, 0, f(0))
			assert.Equal(t, 0, f(5))
		}
	})
}

func Test_layoutsWindowFor(t *testing.T) {
	layouts := []gkvcache.TransformerWeightsLayout{
		{IsSWA: true, SlidingWindow: 256},
		{IsSWA: false, SlidingWindow: 256},
		{IsSWA: true, SlidingWindow: 0},
	}
	f := layoutsWindowFor(layouts)

	t.Run("SWA layers report their own window", func(t *testing.T) {
		assert.Equal(t, 256, f(0))
	})

	t.Run("non-SWA layers report zero even with a window set", func(t *testing.T) {
		assert.Equal(t, 0, f(1))
	})

	t.Run("an SWA layer with no window reports zero", func(t *testing.T) {
		assert.Equal(t, 0, f(2))
	})

	t.Run("out-of-range layers and nil layouts report zero", func(t *testing.T) {
		assert.Equal(t, 0, f(3))
		assert.Equal(t, 0, layoutsWindowFor(nil)(0))
	})

	t.Run("a negative layer index reports zero", func(t *testing.T) {
		assert.Equal(t, 0, f(-1))
	})
}

func Test_kvSpec(t *testing.T) {
	t.Run("fields are copied into the right slots", func(t *testing.T) {
		s := kvSpec(DEFAULT_KV_SLOTS, 4, 42, 2, 256)
		assert.Equal(t, 4096, s.Slots)
		assert.Equal(t, 4, s.Batch)
		assert.Equal(t, 42, s.NumLayers)
		assert.Equal(t, 2, s.NumKVHeads)
		assert.Equal(t, 256, s.HeadDim)
	})

	t.Run("per-layer hooks stay unset", func(t *testing.T) {
		s := kvSpec(DEFAULT_KV_SLOTS, 1, 1, 1, 1)
		assert.Nil(t, s.HeadDimFor)
		assert.Nil(t, s.HasKV)
		assert.Nil(t, s.KVHeadsFor)
	})

	t.Run("the default slot count is 4096", func(t *testing.T) {
		require.Equal(t, KVSlots(4096), DEFAULT_KV_SLOTS)
		assert.Equal(t, 4096, kvSpec(DEFAULT_KV_SLOTS, 1, 1, 1, 1).Slots)
	})

	t.Run("a custom slot count is passed through", func(t *testing.T) {
		assert.Equal(t, 77, kvSpec(KVSlots(77), 1, 1, 1, 1).Slots)
	})
}
