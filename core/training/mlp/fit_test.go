package mlp

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDataset_Len(t *testing.T) {
	assert.Equal(t, 2, model.TabularDataset{X: [][]float32{{1}, {2}}}.Len())
}

func TestDefaultConfig(t *testing.T) {
	c := DefaultConfig()
	assert.Equal(t, 256, c.BatchSize)
	assert.Equal(t, 10, c.Patience)
}

func TestLossGrad(t *testing.T) {
	t.Run("regression", func(t *testing.T) {
		g := make([]float32, 2)
		l := LossGrad(model.TABULAR_REGRESSION, []float32{1, 3}, []float32{0, 1}, nil, 2, 1, 1, g)
		assert.InDelta(t, 2.5, l, 1e-9)
		assert.Equal(t, []float32{1, 2}, g)
	})
	t.Run("binary at zero logit", func(t *testing.T) {
		g := make([]float32, 1)
		l := LossGrad(model.TABULAR_BINARY, []float32{0}, []float32{1}, nil, 1, 1, 1, g)
		assert.InDelta(t, math.Ln2, l, 1e-9)
		assert.InDelta(t, -0.5, float64(g[0]), 1e-7)
	})
	t.Run("binary positive weight", func(t *testing.T) {
		g := make([]float32, 1)
		LossGrad(model.TABULAR_BINARY, []float32{0}, []float32{1}, nil, 1, 1, 3, g)
		assert.InDelta(t, -1.5, float64(g[0]), 1e-7)
	})
	t.Run("binary is stable for huge logits", func(t *testing.T) {
		g := make([]float32, 1)
		l := LossGrad(model.TABULAR_BINARY, []float32{-1000}, []float32{1}, nil, 1, 1, 1, g)
		assert.InDelta(t, 1000, l, 1e-6)
	})
	t.Run("multiclass", func(t *testing.T) {
		g := make([]float32, 3)
		l := LossGrad(model.TABULAR_MULTICLASS, []float32{0, 0, 0}, []float32{1}, nil, 1, 3, 1, g)
		assert.InDelta(t, math.Log(3), l, 1e-9)
		assert.InDelta(t, -2.0/3, float64(g[1]), 1e-6)
	})
	t.Run("row weights", func(t *testing.T) {
		g := make([]float32, 2)
		l := LossGrad(model.TABULAR_REGRESSION, []float32{1, 0}, []float32{0, 0}, []float32{3, 1}, 2, 1, 1, g)
		assert.InDelta(t, 0.75, l, 1e-9)
	})
}

func TestDataset_check(t *testing.T) {
	s := model.TabularSpec{Inputs: 2, Outputs: 1, Task: model.TABULAR_BINARY}
	assert.Error(t, model.TabularDataset{}.Check(s), "empty")
	assert.Error(t, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{}}.Check(s), "targets")
	assert.Error(t, model.TabularDataset{X: [][]float32{{1}}, Y: []float32{1}}.Check(s), "features")
	assert.Error(t, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}, W: []float32{1, 1}}.Check(s), "weights")
	mc := model.TabularSpec{Inputs: 2, Outputs: 3, Task: model.TABULAR_MULTICLASS}
	assert.Error(t, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{3}}.Check(mc), "class out of range")
	assert.Error(t, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{0.5}}.Check(mc), "non-integer class")
	assert.NoError(t, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{2}}.Check(mc))
}

func TestTargetsOf(t *testing.T) {
	d := model.TabularDataset{X: [][]float32{{0}, {0}, {0}}, Y: []float32{1, 2, 3, 4, 5, 6}, W: []float32{7, 8, 9}}
	y, w := targetsOf(d, []int{2, 0}, model.TabularSpec{Inputs: 1, Outputs: 2})
	assert.Equal(t, []float32{5, 6, 1, 2}, y)
	assert.Equal(t, []float32{9, 7}, w)
}

func Test_evalLoss(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 1, Outputs: 1, Task: model.TABULAR_REGRESSION}, 1)
	m.W, m.B = [][]float32{{0}}, [][]float32{{0}}
	n, _ := NewNetwork(NewCPU(), m, 2, false)
	l, err := evalLoss(n, m, model.TabularDataset{X: [][]float32{{1}, {2}, {3}}, Y: []float32{1, 1, 2}}, 1)
	require.NoError(t, err)
	assert.InDelta(t, 2.0, l, 1e-9)
}

func Test_runEpoch(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 1, Outputs: 1, Task: model.TABULAR_REGRESSION}, 1)
	m.W, m.B = [][]float32{{1e30}}, [][]float32{{0}}
	n, _ := NewNetwork(NewCPU(), m, 2, true)
	_, err := runEpoch(n, m, model.TabularDataset{X: [][]float32{{1e30}}, Y: []float32{0}}, []int{0}, DefaultConfig(), true)
	assert.Error(t, err, "non-finite loss is an error, not silent garbage")
}

func TestFit(t *testing.T) {
	t.Run("binary XOR", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 3, Hidden: []int{16, 16}, Outputs: 1, Act: model.TABULAR_ACT_GELU, Task: model.TABULAR_BINARY}, 1)
		tr, va := xorData(800, 1), xorData(300, 2)
		cfg := DefaultConfig()
		cfg.BatchSize, cfg.Epochs = 64, 150
		cfg.Optimizer.LR = 0.01
		h, err := Fit(NewCPU(), m, tr, va, cfg)
		require.NoError(t, err)
		n, _ := NewNetwork(NewCPU(), m, 128, false)
		p, err := n.Predict(m, va.X)
		require.NoError(t, err)
		correct := 0
		for i := range p {
			if (p[i] > 0.5) == (va.Y[i] > 0.5) {
				correct++
			}
		}
		assert.Greater(t, float64(correct)/float64(len(p)), 0.9, "XOR needs the hidden layers")
		assert.Greater(t, AUC(p, va.Y), 0.95)
		assert.Equal(t, "cpu", h.Device)
		assert.GreaterOrEqual(t, h.BestEpoch, 1)
	})
	t.Run("regression sine", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 1, Hidden: []int{32}, Outputs: 1, Act: model.TABULAR_ACT_SILU, Task: model.TABULAR_REGRESSION}, 2)
		cfg := DefaultConfig()
		cfg.BatchSize, cfg.Epochs, cfg.Patience = 32, 200, 0
		cfg.Optimizer.LR = 0.01
		h, err := Fit(NewCPU(), m, sineData(500, 3), model.TabularDataset{}, cfg)
		require.NoError(t, err)
		assert.Less(t, h.Epochs[len(h.Epochs)-1].TrainLoss, 0.01)
	})
	t.Run("multiclass blobs", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 2, Hidden: []int{8}, Outputs: 3, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_MULTICLASS}, 3)
		cfg := DefaultConfig()
		cfg.BatchSize, cfg.Epochs = 32, 60
		cfg.Optimizer.LR = 0.02
		va := blobData(300, 5)
		_, err := Fit(NewCPU(), m, blobData(600, 4), va, cfg)
		require.NoError(t, err)
		n, _ := NewNetwork(NewCPU(), m, 64, false)
		p, _ := n.Predict(m, va.X)
		correct := 0
		for i := 0; i < va.Len(); i++ {
			best := 0
			for c := 1; c < 3; c++ {
				if p[i*3+c] > p[i*3+best] {
					best = c
				}
			}
			if float32(best) == va.Y[i] {
				correct++
			}
		}
		assert.Greater(t, float64(correct)/float64(va.Len()), 0.9)
	})
	t.Run("early stopping keeps the best epoch", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 3, Hidden: []int{64}, Outputs: 1, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_BINARY}, 4)
		cfg := DefaultConfig()
		cfg.BatchSize, cfg.Epochs, cfg.Patience = 16, 300, 5
		cfg.Optimizer.LR = 0.05
		h, err := Fit(NewCPU(), m, xorData(60, 7), xorData(200, 8), cfg) // tiny train set: overfits
		require.NoError(t, err)
		assert.Less(t, len(h.Epochs), 300, "stopped early")
		n, _ := NewNetwork(NewCPU(), m, 256, false)
		l, _ := evalLoss(n, m, xorData(200, 8), 1)
		assert.InDelta(t, h.BestLoss, l, 1e-6, "model holds the best epoch's weights")
	})
	t.Run("invalid input", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
		_, err := Fit(NewCPU(), m, model.TabularDataset{}, model.TabularDataset{}, DefaultConfig())
		assert.Error(t, err)
		_, err = Fit(NewCPU(), m, model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}}, model.TabularDataset{}, Config{})
		assert.Error(t, err)
	})
	t.Run("reports whichever device operation fails and keeps the weights", func(t *testing.T) {
		for _, val := range []model.TabularDataset{{}, xorData(4, 2)} {
			requireEveryFailureReported(t, func(dev Device) error {
				m, err := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_GELU, 1), 1)
				require.NoError(t, err)
				before := m.Clone()
				cfg := DefaultConfig()
				cfg.BatchSize, cfg.Epochs = 4, 2
				_, err = Fit(dev, m, xorData(6, 1), val, cfg)
				if err != nil {
					require.Equal(t, before.W, m.W)
					require.Equal(t, before.B, m.B)
				}
				return err
			})
		}
	})
	t.Run("refuses a validation set of another shape", func(t *testing.T) {
		m, err := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_GELU, 1), 1)
		require.NoError(t, err)
		_, err = Fit(NewCPU(), m, xorData(6, 1), model.TabularDataset{X: [][]float32{{1}}, Y: []float32{0}}, DefaultConfig())
		assert.ErrorContains(t, err, "validation set: ")
	})
	t.Run("stops when the loss is not finite", func(t *testing.T) {
		m, err := NewMLP(model.TabularSpec{Inputs: 1, Hidden: []int{4}, Outputs: 1, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_REGRESSION}, 1)
		require.NoError(t, err)
		before := m.Clone()
		cfg := DefaultConfig()
		cfg.Epochs = 3
		_, err = Fit(NewCPU(), m, model.TabularDataset{X: [][]float32{{1}, {2}}, Y: []float32{math.MaxFloat32, math.MaxFloat32}}, model.TabularDataset{}, cfg)
		if assert.ErrorContains(t, err, "loss became") {
			assert.Equal(t, before.W, m.W)
		}
	})
}

func TestAUC(t *testing.T) {
	assert.Equal(t, 1.0, AUC([]float32{0.1, 0.2, 0.8, 0.9}, []float32{0, 0, 1, 1}))
	assert.Equal(t, 0.0, AUC([]float32{0.9, 0.8, 0.2, 0.1}, []float32{0, 0, 1, 1}))
	assert.Equal(t, 0.5, AUC([]float32{0.5, 0.5, 0.5, 0.5}, []float32{0, 1, 0, 1}), "ties count half")
	assert.True(t, math.IsNaN(AUC([]float32{0.5}, []float32{1})), "one class only")
}
