package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestRMSNorm_Kind(t *testing.T) {
	t.Run("is rmsnorm", func(t *testing.T) {
		assert.Equal(t, "rmsnorm", (&ops.RMSNorm{}).Kind())
	})
}

func TestLayerNorm_Kind(t *testing.T) {
	t.Run("is layernorm", func(t *testing.T) {
		assert.Equal(t, "layernorm", (&ops.LayerNorm{}).Kind())
	})
}

func TestRMSNorm_Backward(t *testing.T) {
	t.Run("skips a gradient nobody needs", func(t *testing.T) {
		assertNoInputGrad(t, &ops.RMSNorm{Dim: 2}, tensor.FromData([]float32{1, 2}, 1, 2))
	})
}

func TestLayerNorm_Backward(t *testing.T) {
	t.Run("skips a gradient nobody needs", func(t *testing.T) {
		assertNoInputGrad(t, &ops.LayerNorm{Dim: 2}, tensor.FromData([]float32{1, 2}, 1, 2))
	})
}

func TestLayerNorm_Forward(t *testing.T) {
	t.Run("without weight and bias centres and scales every group", func(t *testing.T) {
		y, _ := (&ops.LayerNorm{Dim: 2}).Forward([]*tensor.T{tensor.FromData([]float32{1, 3, 10, 50}, 1, 4)})
		assert.InDeltaSlice(t, []float32{-1, 1, -1, 1}, y.Data, 1e-6)
	})
}
