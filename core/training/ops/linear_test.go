package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestLinear_Kind(t *testing.T) {
	t.Run("is linear", func(t *testing.T) {
		assert.Equal(t, "linear", (&ops.Linear{}).Kind())
	})
}

func TestEmbedding_Kind(t *testing.T) {
	t.Run("is embedding", func(t *testing.T) {
		assert.Equal(t, "embedding", (&ops.Embedding{}).Kind())
	})
}

func TestNewDense(t *testing.T) {
	t.Run("reads the shape as rows of output features", func(t *testing.T) {
		d := dense(2, 3, 1, 2, 3, 4, 5, 6)
		assert.Equal(t, []int{2, 3, 2, 3}, []int{d.Out(), d.In(), d.Rows(), d.Dim()})
	})
	t.Run("refuses a tensor that is no matrix", func(t *testing.T) {
		requirePanic(t, `"v": want 2-D weight, got [3]`, func() { ops.NewDense(&ops.Param{Name: "v", W: tensor.New(3)}) })
	})
}

func TestLinear_Forward(t *testing.T) {
	t.Run("refuses another input width", func(t *testing.T) {
		l := &ops.Linear{Name: "l", W: dense(1, 2, 1, 2)}
		requirePanic(t, `linear "l": input width 3, weight expects 2`, func() { l.Forward([]*tensor.T{tensor.New(1, 3)}) })
	})
}

func TestEmbedding_Params(t *testing.T) {
	d := dense(2, 1, 1, 2)
	t.Run("owns a dense table", func(t *testing.T) {
		assert.Equal(t, []*ops.Param{d.P}, (&ops.Embedding{Table: d}).Params())
	})
	t.Run("owns nothing of another table", func(t *testing.T) {
		assert.Empty(t, (&ops.Embedding{Table: plainRows{d}}).Params())
	})
}

func TestEmbedding_Forward(t *testing.T) {
	t.Run("no stated scale means 1", func(t *testing.T) {
		y, _ := (&ops.Embedding{Table: dense(3, 1, 5, 6, 7)}).Forward([]*tensor.T{tensor.Ids([]int32{2, 0})})
		assert.Equal(t, []float32{7, 5}, y.Data)
	})
}

func TestEmbedding_Backward(t *testing.T) {
	t.Run("no stated scale means 1 and repeated ids add up", func(t *testing.T) {
		d := dense(3, 1, 5, 6, 7)
		d.P.Trainable = true
		(&ops.Embedding{Table: d}).Backward(&ops.BackCtx{In: []*tensor.T{tensor.Ids([]int32{2, 0, 2})}}, tensor.FromData([]float32{1, 10, 100}, 3, 1))
		assert.Equal(t, []float32{10, 0, 101}, d.P.G.Data)
	})
}
