package ops_test

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHeadLoss_Kind(t *testing.T) {
	t.Run("is headloss", func(t *testing.T) {
		assert.Equal(t, "headloss", (&ops.HeadLoss{}).Kind())
	})
}

func TestHeadLoss_Params(t *testing.T) {
	w := dense(2, 1, 1, 2)
	t.Run("owns a dense head", func(t *testing.T) {
		assert.Equal(t, []*ops.Param{w.P}, (&ops.HeadLoss{W: w}).Params())
	})
	t.Run("owns nothing of a quantized head", func(t *testing.T) {
		assert.Empty(t, (&ops.HeadLoss{W: plainWeight{w}}).Params())
	})
}

func TestHeadLoss_Forward(t *testing.T) {
	t.Run("weighs the loss and the hits of every row", func(t *testing.T) {
		h := &ops.HeadLoss{W: plainWeight{dense(2, 1, 0, 1)}} // logits (0, x)
		x := tensor.FromData([]float32{float32(math.Log(3)), 7, float32(math.Log(3))}, 3, 1)
		out, _ := h.Forward([]*tensor.T{x, {Shape: []int{3}, IDs: []int32{1, 0, 0}, Data: []float32{2, 0, 0.5}}})
		// P(1) = 3/4, so row 0 costs ln(4/3) and row 2, whose target is id 0, ln 4; row 1 is masked
		assert.InDelta(t, 2*math.Log(4.0/3)+0.5*math.Log(4), float64(out.Data[0]), 1e-6)
		assert.Equal(t, 2.5, h.LastWeight)
		assert.Equal(t, 2.0, h.LastCorrect)
	})
	t.Run("a fully masked sequence costs nothing", func(t *testing.T) {
		h := &ops.HeadLoss{W: dense(2, 1, 0, 1)}
		tg := &tensor.T{Shape: []int{1}, IDs: []int32{1}, Data: []float32{0}}
		x := tensor.FromData([]float32{3}, 1, 1)
		out, saved := h.Forward([]*tensor.T{x, tg})
		require.Equal(t, []float32{0}, out.Data)
		g := h.Backward(&ops.BackCtx{In: []*tensor.T{x, tg}, Out: out, Saved: saved}, tensor.FromData([]float32{1}, 1))
		assert.Equal(t, []float32{0}, g[0].Data)
	})
}
