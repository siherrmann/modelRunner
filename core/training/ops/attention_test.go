package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestAttention_Kind(t *testing.T) {
	t.Run("is attention", func(t *testing.T) {
		assert.Equal(t, "attention", (&ops.Attention{}).Kind())
	})
}

func TestAttention_Backward(t *testing.T) {
	const T, hd = 6, 4
	rng := rand.New(rand.NewSource(31))
	in := func() []*tensor.T {
		return []*tensor.T{gradcheck.Randn(rng, 1, T, 2*hd), gradcheck.Randn(rng, 1, T, hd), gradcheck.Randn(rng, 1, T, hd)}
	}
	for _, window := range []int{0, 2} {
		a := &ops.Attention{NHeads: 2, NKV: 1, HeadDim: hd, Window: window}
		x := in()
		segs := tensor.Ids([]int32{0, 0, 2, 2, 2, 2})
		packed := []*tensor.T{x[0], x[1], x[2], segs}
		name := map[int]string{0: "full attention", 2: "sliding window"}[window]
		t.Run(name+" over segments has the gradient of finite differences", func(t *testing.T) {
			gradcheck.Op(t, "segments", a, packed, gradcheck.Options{})
		})
		t.Run(name+" over segments equals the segments alone", func(t *testing.T) {
			got, _ := a.Forward(packed)
			var want []float32
			for _, r := range [][2]int{{0, 2}, {2, 6}} {
				part := make([]*tensor.T, 3)
				for i := range part {
					w := x[i].Cols()
					part[i] = tensor.FromData(x[i].Data[r[0]*w:r[1]*w], r[1]-r[0], w)
				}
				o, _ := a.Forward(part)
				want = append(want, o.Data...)
			}
			assert.InDeltaSlice(t, want, got.Data, 1e-6)
		})
	}
	t.Run("the segment input gets no gradient", func(t *testing.T) {
		a := &ops.Attention{NHeads: 2, NKV: 1, HeadDim: hd}
		x := append(in(), tensor.Ids(make([]int32, T)))
		y, saved := a.Forward(x)
		g := a.Backward(&ops.BackCtx{In: x, Out: y, Saved: saved, NeedIn: []bool{true, true, true, false}}, y)
		assert.Len(t, g, 4)
		assert.Nil(t, g[3])
	})
}
