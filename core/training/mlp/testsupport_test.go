package mlp

import (
	"math"
	"math/rand"

	"github.com/siherrmann/modelrunner/model"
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
