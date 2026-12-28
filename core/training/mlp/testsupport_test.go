package mlp

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// xorData is a noisy XOR problem: label = (x0 > 0) != (x1 > 0); x2 is noise.
func xorData(n int, seed int64) model.TabularDataset {
	rng := rand.New(rand.NewSource(seed))
	d := model.TabularDataset{}
	for i := 0; i < n; i++ {
		a, b := rng.Float64()*2-1, rng.Float64()*2-1
		y := float32(0)
		if (a > 0) != (b > 0) {
			y = 1
		}
		d.X = append(d.X, []float32{float32(a), float32(b), float32(rng.NormFloat64())})
		d.Y = append(d.Y, y)
	}
	return d
}

// sineData: y = sin(3x) + 0.5x on [-1, 1].
func sineData(n int, seed int64) model.TabularDataset {
	rng := rand.New(rand.NewSource(seed))
	d := model.TabularDataset{}
	for i := 0; i < n; i++ {
		x := rng.Float64()*2 - 1
		d.X = append(d.X, []float32{float32(x)})
		d.Y = append(d.Y, float32(math.Sin(3*x)+0.5*x))
	}
	return d
}

// blobData: three Gaussian clusters in 2D, class = cluster id.
func blobData(n int, seed int64) model.TabularDataset {
	rng := rand.New(rand.NewSource(seed))
	centers := [][2]float64{{-2, 0}, {2, 0}, {0, 2.5}}
	d := model.TabularDataset{}
	for i := 0; i < n; i++ {
		c := i % 3
		d.X = append(d.X, []float32{float32(centers[c][0] + rng.NormFloat64()*0.6), float32(centers[c][1] + rng.NormFloat64()*0.6)})
		d.Y = append(d.Y, float32(c))
	}
	return d
}

func smallSpec(task model.TabularTask, act model.TabularActivation, outputs int) model.TabularSpec {
	return model.TabularSpec{Inputs: 3, Hidden: []int{5, 4}, Outputs: outputs, Act: act, Task: task}
}

func randRows(rows, cols int, seed int64) [][]float32 {
	rng := rand.New(rand.NewSource(seed))
	x := make([][]float32, rows)
	for i := range x {
		x[i] = make([]float32, cols)
		for j := range x[i] {
			x[i][j] = float32(rng.NormFloat64())
		}
	}
	return x
}

// lossOf runs a forward pass on the CPU device and returns the loss (float64 for finite differences).
func lossOf(m *MLP, x [][]float32, y []float32) float64 {
	dev := NewCPU()
	n, err := NewNetwork(dev, m, len(x), false)
	if err != nil {
		panic(err)
	}
	defer n.Close()
	buf := make([]float32, len(x)*m.Spec.Inputs)
	m.Standardize(x, buf)
	_ = n.SetInput(buf)
	o, _ := n.Forward(len(x))
	out := make([]float32, len(x)*m.Spec.Outputs)
	_ = dev.Download(o, out)
	return LossGrad(m.Spec.Task, out, y, nil, len(x), m.Spec.Outputs, 1, make([]float32, len(out)))
}

// failingDevice is the CPU device whose failOn-th operation (1-based, 0: none) reports assert.AnError. live counts the tensors in use.
type failingDevice struct {
	*CPU
	failOn, calls, live int
}

func (d *failingDevice) op(run func() error) error {
	d.calls++
	if d.calls == d.failOn {
		return assert.AnError
	}
	return run()
}

func (d *failingDevice) Alloc(n int) (t Tensor, err error) {
	err = d.op(func() error { t, err = d.CPU.Alloc(n); d.live++; return err })
	return t, err
}

func (d *failingDevice) Free(t Tensor) { d.live--; d.CPU.Free(t) }

func (d *failingDevice) Upload(t Tensor, v []float32) error {
	return d.op(func() error { return d.CPU.Upload(t, v) })
}

func (d *failingDevice) Download(t Tensor, v []float32) error {
	return d.op(func() error { return d.CPU.Download(t, v) })
}

func (d *failingDevice) MatMul(a, b, c Tensor, m, n, k int, ta, tb bool) error {
	return d.op(func() error { return d.CPU.MatMul(a, b, c, m, n, k, ta, tb) })
}

func (d *failingDevice) BiasAddRows(y, b Tensor, rows, cols int) error {
	return d.op(func() error { return d.CPU.BiasAddRows(y, b, rows, cols) })
}

func (d *failingDevice) ActFwd(x, y Tensor, n int, act model.TabularActivation) error {
	return d.op(func() error { return d.CPU.ActFwd(x, y, n, act) })
}

func (d *failingDevice) ActBwd(x, dy, dx Tensor, n int, act model.TabularActivation) error {
	return d.op(func() error { return d.CPU.ActBwd(x, dy, dx, n, act) })
}

func (d *failingDevice) ColSum(dy, g Tensor, rows, cols int) error {
	return d.op(func() error { return d.CPU.ColSum(dy, g, rows, cols) })
}

func (d *failingDevice) AdamWStep(w, g, m, v Tensor, n int, p AdamW, step int) error {
	return d.op(func() error { return d.CPU.AdamWStep(w, g, m, v, n, p, step) })
}

func (d *failingDevice) Sync() error { return d.op(d.CPU.Sync) }

// requireEveryFailureReported runs a function once to count its device operations, then again with each of them failing: it has to return
// the error and to free every tensor.
func requireEveryFailureReported(t *testing.T, run func(dev Device) error) {
	t.Helper()
	probe := &failingDevice{CPU: NewCPU()}
	require.NoError(t, run(probe))
	require.Zero(t, probe.live)
	for n := 1; n <= probe.calls; n++ {
		d := &failingDevice{CPU: NewCPU(), failOn: n}
		require.ErrorIs(t, run(d), assert.AnError, "operation %d of %d", n, probe.calls)
		require.Zero(t, d.live, "tensors left after operation %d of %d", n, probe.calls)
	}
}
