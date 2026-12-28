package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestGatedDeltaRule_Kind(t *testing.T) {
	t.Run("is gated_delta_rule", func(t *testing.T) {
		assert.Equal(t, "gated_delta_rule", (&ops.GatedDeltaRule{}).Kind())
	})
}

func TestGatedRMSNorm_Kind(t *testing.T) {
	t.Run("is gated_rmsnorm", func(t *testing.T) {
		assert.Equal(t, "gated_rmsnorm", (&ops.GatedRMSNorm{}).Kind())
	})
}

func TestL2Norm_Kind(t *testing.T) {
	t.Run("is l2norm", func(t *testing.T) {
		assert.Equal(t, "l2norm", (&ops.L2Norm{}).Kind())
	})
}

func TestGatedDeltaRule_Forward(t *testing.T) {
	t.Run("without a stated spacing the state is kept every 16 steps", func(t *testing.T) {
		const T, d = 35, 2
		op := deltaOp(rand.New(rand.NewSource(1)), 1, 1, d, 0)
		_, saved := op.Forward(deltaInputs(rand.New(rand.NewSource(2)), T, 1, 1, d))
		assert.Len(t, saved.([][]float32)[0], 3*d*d, "states before steps 0, 16 and 32")
	})
	t.Run("a huge alpha forgets the state", func(t *testing.T) {
		op := &ops.GatedDeltaRule{NV: 1, NK: 1, D: 1, A: &ops.Param{W: tensor.FromData([]float32{-1}, 1)}, DtBias: &ops.Param{W: tensor.New(1)}}
		one := func(v ...float32) *tensor.T { return tensor.FromData(v, len(v), 1) }
		// beta = sigmoid(50) = 1, so every step writes k*(v - m) and reads it back with q; the decay exp(-softplus(alpha)) is 1/2 for
		// alpha 0 and exp(-50), nothing, for alpha 50
		y, _ := op.Forward([]*tensor.T{one(1, 1), one(1, 0), one(8, 0), one(50, 50), one(0, 50)})
		assert.InDeltaSlice(t, []float32{8, 0}, y.Data, 1e-6)
		y, _ = op.Forward([]*tensor.T{one(1, 1), one(1, 0), one(8, 0), one(50, 50), one(0, 0)})
		assert.InDeltaSlice(t, []float32{8, 4}, y.Data, 1e-6)
	})
}
