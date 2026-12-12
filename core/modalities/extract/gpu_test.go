package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestUploadFloat32(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("round-trips values including negatives and extremes", func(t *testing.T) {
		in := []float32{0, 1, -1, 3.5, -0.25, 1e10, -1e-10}
		d, err := uploadFloat32(drv, in)
		require.NoError(t, err)
		defer drv.Free(d)

		got, err := downloadFloat32(drv, d, len(in))
		require.NoError(t, err)
		assert.Equal(t, in, got)
	})

	t.Run("uploaded buffer is a copy of the host slice", func(t *testing.T) {
		in := []float32{1, 2, 3}
		d, err := uploadFloat32(drv, in)
		require.NoError(t, err)
		defer drv.Free(d)

		in[0] = 99
		got, err := downloadFloat32(drv, d, 3)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, got)
	})
}

func TestUploadInt32(t *testing.T) {
	_, _, drv := newTestGPU(t)

	t.Run("round-trips values including negatives", func(t *testing.T) {
		in := []int32{0, 1, -1, 2147483647, -2147483648}
		d, err := uploadInt32(drv, in)
		require.NoError(t, err)
		defer drv.Free(d)

		got := make([]int32, len(in))
		require.NoError(t, backend.ReadSlice(drv, d, got))
		assert.Equal(t, in, got)
	})
}

func TestDownloadFloat32(t *testing.T) {
	_, _, drv := newTestGPU(t)

	d, err := uploadFloat32(drv, []float32{1, 2, 3, 4})
	require.NoError(t, err)
	defer drv.Free(d)

	t.Run("full download returns every element", func(t *testing.T) {
		got, err := downloadFloat32(drv, d, 4)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, got)
	})

	t.Run("prefix download returns the first n elements", func(t *testing.T) {
		got, err := downloadFloat32(drv, d, 2)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2}, got)
	})

	t.Run("zero elements returns an empty slice", func(t *testing.T) {
		got, err := downloadFloat32(drv, d, 0)
		require.NoError(t, err)
		assert.Empty(t, got)
	})
}
