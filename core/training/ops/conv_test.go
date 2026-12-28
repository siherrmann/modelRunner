package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestCausalConv1D_Kind(t *testing.T) {
	t.Run("is causal_conv1d", func(t *testing.T) {
		assert.Equal(t, "causal_conv1d", (&ops.CausalConv1D{}).Kind())
	})
}

func TestHeadSlice_Kind(t *testing.T) {
	t.Run("is head_slice", func(t *testing.T) {
		assert.Equal(t, "head_slice", (&ops.HeadSlice{}).Kind())
	})
}

func TestCausalConv1D_Forward(t *testing.T) {
	c := &ops.CausalConv1D{Name: "conv", C: 2, K: 2, Weight: &ops.Param{W: tensor.FromData([]float32{10, 1, 100, 2}, 2, 2)}}
	t.Run("every channel sees its own past only", func(t *testing.T) {
		y, _ := c.Forward([]*tensor.T{tensor.FromData([]float32{1, 2, 3, 4, 5, 6}, 3, 2)})
		// y[t] = w0*x[t-1] + w1*x[t]
		assert.Equal(t, []float32{1, 4, 13, 208, 35, 412}, y.Data)
	})
	t.Run("refuses another width", func(t *testing.T) {
		requirePanic(t, `conv1d "conv": input width 3, want 2`, func() { c.Forward([]*tensor.T{tensor.New(1, 3)}) })
	})
}
