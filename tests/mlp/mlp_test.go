// Package mlp_test checks modelrunner/training/mlp on real GPU hardware against the CPU reference.
// Opt in: CODER_E2E=1 go test -count=1 -timeout 600s ./tests/mlp/
package mlp_test

import (
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/mlp"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func gpu(t *testing.T) *mlp.GPU {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real GPU: set CODER_E2E=1")
	}
	d, err := mlp.NewGPU(gpuer.PLATFORM_AUTO)
	if err != nil {
		t.Skipf("no GPU: %v", err)
	}
	t.Cleanup(func() { _ = d.Close() })
	return d
}

func rnd(n int, seed int64) []float32 {
	r := rand.New(rand.NewSource(seed))
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return v
}

func near(t *testing.T, want, got []float32, tol float64, what string) {
	t.Helper()
	require.Len(t, got, len(want), what)
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(want[i]-got[i]))/(1+math.Abs(float64(want[i]))))
	}
	assert.LessOrEqual(t, worst, tol, what)
}

// TestGPU runs every Device operation on the GPU and on the CPU reference and compares them,
// then trains the same model on both devices.
func TestGPU(t *testing.T) {
	g := gpu(t)
	c := mlp.NewCPU()
	run := func(name string, n int, op func(d mlp.Device, ts []mlp.Tensor) error, inputs ...[]float32) {
		t.Run(name, func(t *testing.T) {
			var outs [2][]float32
			for k, d := range []mlp.Device{c, g} {
				var ts []mlp.Tensor
				for _, in := range inputs {
					x, err := d.Alloc(len(in))
					require.NoError(t, err)
					require.NoError(t, d.Upload(x, in))
					ts = append(ts, x)
				}
				out, err := d.Alloc(n)
				require.NoError(t, err)
				ts = append(ts, out)
				require.NoError(t, op(d, ts))
				outs[k] = make([]float32, n)
				require.NoError(t, d.Download(out, outs[k]))
			}
			near(t, outs[0], outs[1], 1e-4, name)
		})
	}
	for _, mk := range [][3]int{{7, 5, 3}, {64, 33, 129}, {256, 16, 64}} {
		m, n, k := mk[0], mk[1], mk[2]
		for _, tr := range [][2]bool{{false, false}, {true, false}, {false, true}} {
			run("matmul", m*n, func(d mlp.Device, ts []mlp.Tensor) error {
				return d.MatMul(ts[0], ts[1], ts[2], m, n, k, tr[0], tr[1])
			}, rnd(m*k, 1), rnd(k*n, 2))
		}
	}
	for _, act := range []model.TabularActivation{model.TABULAR_ACT_SILU, model.TABULAR_ACT_GELU, model.TABULAR_ACT_GELU_TANH, model.TABULAR_ACT_RELU, model.TABULAR_ACT_SIGMOID} {
		act := act
		run("act_fwd/"+act.String(), 1001, func(d mlp.Device, ts []mlp.Tensor) error { return d.ActFwd(ts[0], ts[1], 1001, act) }, rnd(1001, 3))
		run("act_bwd/"+act.String(), 1001, func(d mlp.Device, ts []mlp.Tensor) error { return d.ActBwd(ts[0], ts[1], ts[2], 1001, act) }, rnd(1001, 4), rnd(1001, 5))
	}
	run("bias_add_rows", 300, func(d mlp.Device, ts []mlp.Tensor) error {
		if err := d.Upload(ts[1], rnd(300, 6)); err != nil { // ts = [bias, output]
			return err
		}
		return d.BiasAddRows(ts[1], ts[0], 20, 15)
	}, rnd(15, 7))
	run("colsum", 37, func(d mlp.Device, ts []mlp.Tensor) error { return d.ColSum(ts[0], ts[1], 50, 37) }, rnd(50*37, 8))
	run("adamw", 777, func(d mlp.Device, ts []mlp.Tensor) error {
		w := ts[3]
		if err := d.Upload(w, rnd(777, 9)); err != nil {
			return err
		}
		return d.AdamWStep(w, ts[0], ts[1], ts[2], 777, mlp.DefaultAdamW(), 3)
	}, rnd(777, 10), rnd(777, 11), func() []float32 { // v must be >= 0
		v := rnd(777, 12)
		for i := range v {
			v[i] = v[i] * v[i]
		}
		return v
	}())

	t.Run("training matches the CPU reference", func(t *testing.T) {
		spec := model.TabularSpec{Inputs: 6, Hidden: []int{32, 16}, Outputs: 1, Act: model.TABULAR_ACT_GELU, Task: model.TABULAR_BINARY}
		r := rand.New(rand.NewSource(1))
		var ds model.TabularDataset
		for i := 0; i < 1000; i++ {
			row := make([]float32, 6)
			for j := range row {
				row[j] = float32(r.NormFloat64())
			}
			y := float32(0)
			if row[0]*row[1]+0.5*row[2] > 0 {
				y = 1
			}
			ds.X, ds.Y = append(ds.X, row), append(ds.Y, y)
		}
		cfg := mlp.DefaultConfig()
		cfg.Epochs, cfg.BatchSize, cfg.Patience = 5, 128, 0
		var hist [2]*model.TabularHistory
		for k, d := range []mlp.Device{c, g} {
			m, err := mlp.NewMLP(spec, 3)
			require.NoError(t, err)
			hist[k], err = mlp.Fit(d, m, ds, model.TabularDataset{}, cfg)
			require.NoError(t, err)
		}
		for e := range hist[0].Epochs {
			assert.InDelta(t, hist[0].Epochs[e].TrainLoss, hist[1].Epochs[e].TrainLoss, 1e-3, "epoch %d", e+1)
		}
	})
}
