package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewGPULSTMWeights(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("uploads all four tensors and records the dimensions", func(t *testing.T) {
		wih := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		whh := []float32{9, 10, 11, 12, 13, 14, 15, 16}
		bih := []float32{0.1, 0.2, 0.3, 0.4}
		bhh := []float32{0.5, 0.6, 0.7, 0.8}
		w, err := newGPULSTMWeights(drv, wih, whh, bih, bhh, 1, 2)
		require.NoError(t, err)
		defer w.close(drv)

		assert.Equal(t, 1, w.HiddenDim)
		assert.Equal(t, 2, w.InputDim)
		for _, c := range []struct {
			name string
			p    backend.DevicePtr
			want []float32
		}{
			{"weight_ih", w.dWeightIH, wih},
			{"weight_hh", w.dWeightHH, whh},
			{"bias_ih", w.dBiasIH, bih},
			{"bias_hh", w.dBiasHH, bhh},
		} {
			got, err := downloadFloat32(drv, c.p, len(c.want))
			require.NoError(t, err, c.name)
			assert.Equal(t, c.want, got, c.name)
		}
	})
}

func TestGpuLSTMWeights_close(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("frees all four buffers without panicking", func(t *testing.T) {
		w, err := newGPULSTMWeights(drv, []float32{1, 1, 1, 1}, []float32{1, 1, 1, 1}, []float32{0, 0, 0, 0}, []float32{0, 0, 0, 0}, 1, 1)
		require.NoError(t, err)
		assert.NotPanics(t, func() { w.close(drv) })
	})
}
