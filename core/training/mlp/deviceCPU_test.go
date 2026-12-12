package mlp

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func up(t *testing.T, d *CPU, v []float32) Tensor {
	t.Helper()
	x, err := d.Alloc(len(v))
	require.NoError(t, err)
	require.NoError(t, d.Upload(x, v))
	return x
}

func down(t *testing.T, d *CPU, x Tensor) []float32 {
	t.Helper()
	out := make([]float32, x.Len())
	require.NoError(t, d.Download(x, out))
	return out
}

func TestCpuTensor_Len(t *testing.T) {
	assert.Equal(t, 3, (&cpuTensor{d: make([]float32, 3)}).Len())
}

func TestNewCPU(t *testing.T) {
	assert.NotNil(t, NewCPU())
}

func Test_ct(t *testing.T) {
	t.Run("own tensor", func(t *testing.T) { assert.NotNil(t, ct(&cpuTensor{})) })
	t.Run("foreign tensor panics", func(t *testing.T) {
		assert.Panics(t, func() { ct(foreign{}) })
	})
}

type foreign struct{}

func (foreign) Len() int { return 0 }

func TestCPU_Name(t *testing.T) { assert.Equal(t, "cpu", NewCPU().Name()) }

func TestCPU_Alloc(t *testing.T) {
	x, err := NewCPU().Alloc(4)
	require.NoError(t, err)
	assert.Equal(t, 4, x.Len())
	_, err = NewCPU().Alloc(-1)
	assert.Error(t, err)
}

func TestCPU_Upload(t *testing.T) {
	d := NewCPU()
	x, _ := d.Alloc(2)
	assert.Error(t, d.Upload(x, []float32{1, 2, 3}), "too large")
	require.NoError(t, d.Upload(x, []float32{1, 2}))
	assert.Equal(t, []float32{1, 2}, down(t, d, x))
}

func TestCPU_Download(t *testing.T) {
	d := NewCPU()
	x := up(t, d, []float32{1, 2})
	assert.Error(t, d.Download(x, make([]float32, 3)))
}

func TestCPU_MatMul(t *testing.T) {
	d := NewCPU()
	a := up(t, d, []float32{1, 2, 3, 4, 5, 6})    // [2,3]
	b := up(t, d, []float32{7, 8, 9, 10, 11, 12}) // [3,2]
	cases := []struct {
		name           string
		a, b           Tensor
		m, n, k        int
		transA, transB bool
		want           []float32
	}{
		{"plain", a, b, 2, 2, 3, false, false, []float32{58, 64, 139, 154}},
		{"transA", a, a, 3, 3, 2, true, false, []float32{17, 22, 27, 22, 29, 36, 27, 36, 45}},
		{"transB", a, a, 2, 2, 3, false, true, []float32{14, 32, 32, 77}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out, _ := d.Alloc(c.m * c.n)
			require.NoError(t, d.MatMul(c.a, c.b, out, c.m, c.n, c.k, c.transA, c.transB))
			assert.Equal(t, c.want, down(t, d, out))
		})
	}
	t.Run("too small", func(t *testing.T) {
		out, _ := d.Alloc(1)
		assert.Error(t, d.MatMul(a, b, out, 2, 2, 3, false, false))
	})
}

func TestCPU_BiasAddRows(t *testing.T) {
	d := NewCPU()
	y := up(t, d, []float32{1, 2, 3, 4})
	require.NoError(t, d.BiasAddRows(y, up(t, d, []float32{10, 20}), 2, 2))
	assert.Equal(t, []float32{11, 22, 13, 24}, down(t, d, y))
}

func TestActValue(t *testing.T) {
	cases := map[model.TabularActivation][2]float64{ // x=1: value
		model.TABULAR_ACT_RELU: {1, 1}, model.TABULAR_ACT_SIGMOID: {1, 1 / (1 + math.Exp(-1))}, model.TABULAR_ACT_SILU: {1, 1 / (1 + math.Exp(-1))},
		model.TABULAR_ACT_GELU: {1, 0.8413447460685429}, model.TABULAR_ACT_GELU_TANH: {1, 0.8411919906082768},
	}
	for a, c := range cases {
		t.Run(a.String(), func(t *testing.T) { assert.InDelta(t, c[1], float64(ActValue(float32(c[0]), a)), 1e-6) })
	}
	t.Run("relu negative", func(t *testing.T) { assert.Equal(t, float32(0), ActValue(-2, model.TABULAR_ACT_RELU)) })
}

func TestActGrad(t *testing.T) {
	for _, a := range []model.TabularActivation{model.TABULAR_ACT_SILU, model.TABULAR_ACT_GELU, model.TABULAR_ACT_GELU_TANH, model.TABULAR_ACT_SIGMOID, model.TABULAR_ACT_RELU} {
		for _, x := range []float64{-2.3, -0.4, 0.7, 1.9} {
			t.Run(a.String(), func(t *testing.T) {
				const h = 1e-3
				num := (float64(ActValue(float32(x+h), a)) - float64(ActValue(float32(x-h), a))) / (2 * h)
				assert.InDelta(t, num, float64(ActGrad(float32(x), a)), 2e-3)
			})
		}
	}
}

func TestCPU_ActFwd(t *testing.T) {
	d := NewCPU()
	y, _ := d.Alloc(3)
	require.NoError(t, d.ActFwd(up(t, d, []float32{-1, 0, 2}), y, 3, model.TABULAR_ACT_RELU))
	assert.Equal(t, []float32{0, 0, 2}, down(t, d, y))
}

func TestCPU_ActBwd(t *testing.T) {
	d := NewCPU()
	dx, _ := d.Alloc(3)
	require.NoError(t, d.ActBwd(up(t, d, []float32{-1, 0.5, 2}), up(t, d, []float32{3, 3, 3}), dx, 3, model.TABULAR_ACT_RELU))
	assert.Equal(t, []float32{0, 3, 3}, down(t, d, dx))
}

func TestCPU_ColSum(t *testing.T) {
	d := NewCPU()
	g := up(t, d, []float32{100, 100}) // overwritten, not accumulated
	require.NoError(t, d.ColSum(up(t, d, []float32{1, 2, 3, 4, 5, 6}), g, 3, 2))
	assert.Equal(t, []float32{9, 12}, down(t, d, g))
}

func TestCPU_AdamWStep(t *testing.T) {
	// same reference formula as gpuer's TestAdamwStepKernel
	d := NewCPU()
	p := AdamW{LR: 0.01, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: 0.1}
	w, g, m, v := []float32{0.5, -0.3}, []float32{0.2, -0.1}, []float32{0.01, 0.02}, []float32{0.001, 0.002}
	W, G, M, V := up(t, d, w), up(t, d, g), up(t, d, m), up(t, d, v)
	require.NoError(t, d.AdamWStep(W, G, M, V, 2, p, 3))
	bc1, bc2 := 1-math.Pow(0.9, 3), 1-math.Pow(0.999, 3)
	gotW := down(t, d, W)
	for i := range w {
		mi := 0.9*float64(m[i]) + 0.1*float64(g[i])
		vi := 0.999*float64(v[i]) + 0.001*float64(g[i])*float64(g[i])
		want := float64(w[i]) - 0.01*((mi/bc1)/(math.Sqrt(vi/bc2)+1e-8)+0.1*float64(w[i]))
		assert.InDelta(t, want, float64(gotW[i]), 1e-6)
	}
}

func TestCPU_Sync(t *testing.T)  { assert.NoError(t, NewCPU().Sync()) }
func TestCPU_Free(t *testing.T)  { assert.NotPanics(t, func() { NewCPU().Free(&cpuTensor{}) }) }
func TestCPU_Close(t *testing.T) { assert.NoError(t, NewCPU().Close()) }
