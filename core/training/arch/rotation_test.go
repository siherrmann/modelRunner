package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// rotCtx is a builder context over one input value "x" with the given rotation.
func rotCtx(r *arch.Rotation) *arch.Ctx {
	return &arch.Ctx{B: autograd.NewBuilder("x"), Spec: &arch.Spec{Hidden: 4, Rot: r}}
}

// run evaluates value name for x.
func run(t *testing.T, c *arch.Ctx, name string, x []float32) []float32 {
	t.Helper()
	r, err := c.B.Build().Forward(map[string]*tensor.T{"x": tensor.FromData(x, 1, len(x))}, []string{name}, autograd.Options{})
	require.NoError(t, err)
	return r.Value(name).Data
}

func TestCtx_Rotate(t *testing.T) {
	rot := &arch.Rotation{Block: 2, Signs: map[int][]float32{4: {1, -1, 1, 1}}, Folded: map[string]bool{"w": true}}
	t.Run("signs and transforms the input of a folded weight", func(t *testing.T) {
		c := rotCtx(rot)
		// signs: 1,-2 | 3,4; the 2x2 transform of each pair is (a+b, a-b)/sqrt(2)
		const h = 0.70710678
		assert.InDeltaSlice(t, []float32{-1 * h, 3 * h, 7 * h, -1 * h}, run(t, c, c.Rotate("w", "x", 4), []float32{1, 2, 3, 4}), 1e-6)
	})
	t.Run("leaves other inputs alone", func(t *testing.T) {
		assert.Equal(t, "x", rotCtx(rot).Rotate("v", "x", 4))
		assert.Equal(t, "x", rotCtx(nil).Rotate("w", "x", 4))
	})
	t.Run("fails without signs for the width", func(t *testing.T) {
		c := rotCtx(rot)
		assert.Equal(t, "x", c.Rotate("w", "x", 8))
		assert.ErrorContains(t, c.Err, "no sign vector for width 8")
	})
}

func TestCtx_RotateGrouped(t *testing.T) {
	t.Run("does nothing without a rotation", func(t *testing.T) {
		assert.Equal(t, "x", rotCtx(nil).RotateGrouped("w", "x", 4))
	})
	t.Run("hands the value-head permutation to the transform", func(t *testing.T) {
		const perm = 1 | 2<<12 | 2<<22 // head width 1, 2 key heads, 2 value heads each
		c := rotCtx(&arch.Rotation{Block: 1, Signs: map[int][]float32{4: {1, 1, 1, 1}}, Folded: map[string]bool{"w": true}, GroupedPerm: perm})
		// tiled heads k0 k1 k0 k1 become grouped k0 k0 k1 k1
		assert.Equal(t, []float32{1, 3, 2, 4}, run(t, c, c.RotateGrouped("w", "x", 4), []float32{1, 2, 3, 4}))
	})
}

func TestCtx_UnrotateEmbedding(t *testing.T) {
	signs := map[int][]float32{4: {1, -1, -1, 1}}
	t.Run("undoes the rotation of the stored embedding", func(t *testing.T) {
		c := rotCtx(&arch.Rotation{Block: 4, Signs: signs, Folded: map[string]bool{"w": true}, InverseEmbed: true})
		back := c.UnrotateEmbedding(c.Rotate("w", "x", 4))
		require.NotEqual(t, "x", back)
		assert.InDeltaSlice(t, []float32{1, 2, 3, 4}, run(t, c, back, []float32{1, 2, 3, 4}), 1e-6)
	})
	t.Run("leaves an embedding in the model basis alone", func(t *testing.T) {
		assert.Equal(t, "x", rotCtx(nil).UnrotateEmbedding("x"))
		assert.Equal(t, "x", rotCtx(&arch.Rotation{Block: 4, Signs: signs}).UnrotateEmbedding("x"))
	})
	t.Run("fails without signs for the hidden width", func(t *testing.T) {
		c := rotCtx(&arch.Rotation{Block: 4, InverseEmbed: true})
		assert.Equal(t, "x", c.UnrotateEmbedding("x"))
		assert.ErrorContains(t, c.Err, "no sign vector for width 4")
	})
}
