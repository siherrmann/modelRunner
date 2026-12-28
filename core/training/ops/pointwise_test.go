package ops_test

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
)

func TestAct_Kind(t *testing.T) {
	t.Run("is act", func(t *testing.T) {
		assert.Equal(t, "act", (&ops.Act{}).Kind())
	})
}

func TestGLU_Kind(t *testing.T) {
	t.Run("is glu", func(t *testing.T) {
		assert.Equal(t, "glu", (&ops.GLU{}).Kind())
	})
}

func TestSoftcap_Kind(t *testing.T) {
	t.Run("is softcap", func(t *testing.T) {
		assert.Equal(t, "softcap", (&ops.Softcap{}).Kind())
	})
}

func TestAdd_Kind(t *testing.T) {
	t.Run("is add", func(t *testing.T) {
		assert.Equal(t, "add", (&ops.Add{}).Kind())
	})
}

func TestScale_Kind(t *testing.T) {
	t.Run("is scale", func(t *testing.T) {
		assert.Equal(t, "scale", (&ops.Scale{}).Kind())
	})
}

func TestMul_Kind(t *testing.T) {
	t.Run("is mul", func(t *testing.T) {
		assert.Equal(t, "mul", (&ops.Mul{}).Kind())
	})
}

func TestLastRow_Kind(t *testing.T) {
	t.Run("is lastrow", func(t *testing.T) {
		assert.Equal(t, "lastrow", (&ops.LastRow{}).Kind())
	})
}

func TestSliceCols_Kind(t *testing.T) {
	t.Run("is slicecols", func(t *testing.T) {
		assert.Equal(t, "slicecols", (&ops.SliceCols{}).Kind())
	})
}

func TestAct_Forward(t *testing.T) {
	x := tensor.FromData([]float32{-2, 0, 0.5}, 1, 3)
	for fn, want := range map[ops.ActKind]func(float64) float64{
		ops.ActReLU:    func(v float64) float64 { return math.Max(v, 0) },
		ops.ActSigmoid: func(v float64) float64 { return 1 / (1 + math.Exp(-v)) },
		ops.ActSiLU:    func(v float64) float64 { return v / (1 + math.Exp(-v)) },
		ops.ActGELU:    func(v float64) float64 { return v * math.Erfc(-v/math.Sqrt2) / 2 },
	} {
		t.Run("computes "+string(fn), func(t *testing.T) {
			y, _ := (&ops.Act{Fn: fn}).Forward([]*tensor.T{x})
			for i, v := range x.Data {
				assert.InDelta(t, want(float64(v)), float64(y.Data[i]), 1e-6)
			}
		})
	}
	t.Run("refuses an unknown activation", func(t *testing.T) {
		requirePanic(t, `unknown activation "mish"`, func() { (&ops.Act{Fn: "mish"}).Forward([]*tensor.T{x}) })
	})
}

func TestAct_Backward(t *testing.T) {
	x := tensor.FromData([]float32{-2, -0.3, 0.5, 1.5}, 2, 2) // away from the kink of ReLU
	for _, fn := range []ops.ActKind{ops.ActReLU, ops.ActSigmoid} {
		t.Run(string(fn)+" has the gradient of finite differences", func(t *testing.T) {
			gradcheck.Op(t, string(fn), &ops.Act{Fn: fn}, []*tensor.T{x}, gradcheck.Options{})
		})
	}
	t.Run("refuses an unknown activation", func(t *testing.T) {
		requirePanic(t, `unknown activation "mish"`, func() { (&ops.Act{Fn: "mish"}).Backward(&ops.BackCtx{In: []*tensor.T{x}}, x) })
	})
}

func TestLastRow_Forward(t *testing.T) {
	x := tensor.FromData([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	for index, want := range map[int][]float32{0: {1, 2}, 1: {3, 4}, -1: {5, 6}, -3: {1, 2}} {
		t.Run(map[bool]string{true: "counts from the end", false: "counts from the start"}[index < 0], func(t *testing.T) {
			y, _ := (&ops.LastRow{Index: index}).Forward([]*tensor.T{x})
			assert.Equal(t, want, y.Data)
		})
	}
}
