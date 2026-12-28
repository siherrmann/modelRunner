package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestHadamard_Kind(t *testing.T) {
	t.Run("is hadamard", func(t *testing.T) {
		assert.Equal(t, "hadamard", (&ops.Hadamard{}).Kind())
	})
}

func TestHadamard_Forward(t *testing.T) {
	x := tensor.FromData([]float32{1, 2, 3, 5}, 1, 4)
	t.Run("transforms every block on its own", func(t *testing.T) {
		y, _ := (&ops.Hadamard{Block: 2}).Forward([]*tensor.T{x})
		const h = 0.70710678
		assert.InDeltaSlice(t, []float32{3 * h, -1 * h, 8 * h, -2 * h}, y.Data, 1e-6)
	})
	for name, h := range map[string]*ops.Hadamard{
		"refuses a missing block":                {Name: "h"},
		"refuses a block that is no power of 2":  {Name: "h", Block: 3},
		"refuses a width that is no whole block": {Name: "h", Block: 8},
	} {
		t.Run(name, func(t *testing.T) {
			requirePanic(t, `hadamard "h": width 4 is not a multiple of the power-of-two block`, func() { h.Forward([]*tensor.T{x}) })
		})
	}
	t.Run("refuses too few signs", func(t *testing.T) {
		h := &ops.Hadamard{Name: "h", Block: 4, Mode: ops.HadamardSignsAfter, Signs: []float32{1, 1}}
		requirePanic(t, "2 signs for width 4", func() { h.Forward([]*tensor.T{x}) })
	})
}

func TestHadamard_Backward(t *testing.T) {
	t.Run("skips a gradient nobody needs", func(t *testing.T) {
		assertNoInputGrad(t, &ops.Hadamard{Block: 2}, tensor.FromData([]float32{1, 2}, 1, 2))
	})
}
