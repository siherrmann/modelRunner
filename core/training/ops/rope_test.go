package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestRoPE_Kind(t *testing.T) {
	t.Run("is rope", func(t *testing.T) {
		assert.Equal(t, "rope", (&ops.RoPE{}).Kind())
	})
}

func TestRoPE_Forward(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	x := gradcheck.Randn(rng, 1, 4, 8)
	t.Run("stated positions replace the row index", func(t *testing.T) {
		whole, _ := (&ops.RoPE{NHeads: 2, HeadDim: 4, Theta: 100}).Forward([]*tensor.T{x})
		tail := tensor.FromData(append(append([]float32(nil), x.Data[24:]...), x.Data[8:16]...), 2, 8)
		picked, _ := (&ops.RoPE{NHeads: 2, HeadDim: 4, Theta: 100, Positions: []int{3, 1}}).Forward([]*tensor.T{tail})
		assert.Equal(t, whole.Data[24:], picked.Data[:8])
		assert.Equal(t, whole.Data[8:16], picked.Data[8:])
	})
	t.Run("an offset shifts every row", func(t *testing.T) {
		whole, _ := (&ops.RoPE{NHeads: 2, HeadDim: 4, Theta: 100}).Forward([]*tensor.T{x})
		tail, _ := (&ops.RoPE{NHeads: 2, HeadDim: 4, Theta: 100, PosOffset: 2}).Forward([]*tensor.T{tensor.FromData(x.Data[16:], 2, 8)})
		assert.Equal(t, whole.Data[16:], tail.Data)
	})
}

func TestRoPE_Backward(t *testing.T) {
	t.Run("skips a gradient nobody needs", func(t *testing.T) {
		assertNoInputGrad(t, &ops.RoPE{NHeads: 1, HeadDim: 2, Theta: 100}, tensor.FromData([]float32{1, 2}, 1, 2))
	})
}
