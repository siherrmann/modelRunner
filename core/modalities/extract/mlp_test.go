package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewGPUMLP(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("uploads all four tensors and records the dimensions", func(t *testing.T) {
		w1 := []float32{1, 2, 3, 4, 5, 6}
		b1 := []float32{7, 8, 9}
		w2 := []float32{10, 11, 12}
		b2 := []float32{13}
		p, err := newGPUMLP(drv, w1, b1, w2, b2, 2, 3, 1)
		require.NoError(t, err)
		defer p.close(drv)

		assert.Equal(t, 2, p.InDim)
		assert.Equal(t, 3, p.MidDim)
		assert.Equal(t, 1, p.OutDim)

		got, err := downloadFloat32(drv, p.dW1, len(w1))
		require.NoError(t, err)
		assert.Equal(t, w1, got)
		got, err = downloadFloat32(drv, p.dB1, len(b1))
		require.NoError(t, err)
		assert.Equal(t, b1, got)
		got, err = downloadFloat32(drv, p.dW2, len(w2))
		require.NoError(t, err)
		assert.Equal(t, w2, got)
		got, err = downloadFloat32(drv, p.dB2, len(b2))
		require.NoError(t, err)
		assert.Equal(t, b2, got)
	})

}

func TestGpuMLP_close(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("frees all four buffers without panicking", func(t *testing.T) {
		p, err := newGPUMLP(drv, []float32{1}, []float32{1}, []float32{1}, []float32{1}, 1, 1, 1)
		require.NoError(t, err)
		assert.NotPanics(t, func() { p.close(drv) })
	})
}
