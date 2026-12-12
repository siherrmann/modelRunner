package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/require"
)

func TestLayerBase(t *testing.T) {
	t.Run("explicit logical offsets win", func(t *testing.T) {
		offs := []uint64{0, 100, 250, 400}
		for l, want := range offs {
			assert.Equal(t, want, LayerBase(nil, offs, l), "layer %d", l)
		}
	})

	t.Run("falls back to pointer differences within one buffer", func(t *testing.T) {
		g, err := gpuer.New(gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer g.Close()

		base, err := g.Driver.Alloc(1024)
		require.NoError(t, err)
		defer g.Driver.Free(base)

		layers := []backend.DevicePtr{base, base.Offset(256, 256), base.Offset(512, 256)}
		assert.Equal(t, uint64(0), LayerBase(layers, nil, 0))
		assert.Equal(t, uint64(256), LayerBase(layers, nil, 1))
		assert.Equal(t, uint64(512), LayerBase(layers, nil, 2))
	})

	t.Run("out-of-range and empty inputs yield 0 rather than panicking", func(t *testing.T) {
		assert.Equal(t, uint64(0), LayerBase(nil, nil, 0))
		assert.Equal(t, uint64(0), LayerBase(nil, nil, 7))
		assert.Equal(t, uint64(0), LayerBase(nil, []uint64{5}, -1))
		assert.Equal(t, uint64(0), LayerBase(nil, []uint64{5}, 3))
		assert.Equal(t, uint64(0), LayerBase([]backend.DevicePtr{nil, nil}, nil, 1))
	})

	t.Run("a short offsets array falls through to the pointer path", func(t *testing.T) {
		assert.Equal(t, uint64(0), LayerBase(nil, []uint64{0, 100}, 2))
	})
}
