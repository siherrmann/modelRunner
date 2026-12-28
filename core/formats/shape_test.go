package formats

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCheckShape(t *testing.T) {
	t.Run("scalar", func(t *testing.T) {
		n, err := CheckShape(nil)
		require.NoError(t, err)
		assert.Equal(t, uint64(1), n)
	})
	t.Run("matrix", func(t *testing.T) {
		n, err := CheckShape([]uint64{3, 5})
		require.NoError(t, err)
		assert.Equal(t, uint64(15), n)
	})
	t.Run("empty dimension", func(t *testing.T) {
		n, err := CheckShape([]uint64{0, 5})
		require.NoError(t, err)
		assert.Zero(t, n)
	})
	t.Run("dimension above 32 bits", func(t *testing.T) {
		_, err := CheckShape([]uint64{0, math.MaxInt32 + 1})
		assert.ErrorContains(t, err, "too large")
	})
	t.Run("product overflows", func(t *testing.T) {
		_, err := CheckShape([]uint64{1 << 30, 1 << 30, 1 << 30})
		assert.ErrorContains(t, err, "too many elements")
	})
}
