package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRandom_Matrix(t *testing.T) {
	t.Run("a name always gives the same tensor", func(t *testing.T) {
		r := &arch.Random{Seed: 1}
		a, err := r.Matrix("w", 3, 2)
		require.NoError(t, err)
		b, err := r.Matrix("w", 3, 2)
		require.NoError(t, err)
		assert.Same(t, a, b)
	})
	t.Run("rejects a second shape for the same name", func(t *testing.T) {
		r := &arch.Random{Seed: 1}
		_, err := r.Matrix("w", 3, 2)
		require.NoError(t, err)
		_, err = r.Matrix("w", 2, 3)
		assert.ErrorContains(t, err, `"w" requested as 2x3 but created as 3x2`)
	})
}

func TestRandom_Vector(t *testing.T) {
	t.Run("starts at the default and is cached", func(t *testing.T) {
		r := &arch.Random{Seed: 1, TrainBase: true}
		v, err := r.Vector("n", 3, 1)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 1, 1}, v.W.Data)
		assert.True(t, v.Trainable)
		again, err := r.Vector("n", 3, 0)
		require.NoError(t, err)
		assert.Same(t, v, again)
	})
}
