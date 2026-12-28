package mlp

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNetwork_alloc(t *testing.T) {
	n := &Network{Dev: NewCPU()}
	_, err := n.alloc(-1)
	assert.Error(t, err)
}

func TestNewNetwork(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	_, err := NewNetwork(NewCPU(), m, 0, false)
	assert.Error(t, err)
	n, err := NewNetwork(NewCPU(), m, 4, true)
	require.NoError(t, err)
	defer n.Close()
	assert.Equal(t, 3, n.layers())
}

func TestNetwork_layers(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
	n, _ := NewNetwork(NewCPU(), m, 1, false)
	assert.Equal(t, 1, n.layers())
}

func TestNetwork_Forward(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 2, Hidden: []int{2}, Outputs: 1, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_REGRESSION}, 1)
	m.W = [][]float32{{1, -1, 2, 1}, {1, 1}}
	m.B = [][]float32{{0, 0.5}, {0.25}}
	n, _ := NewNetwork(NewCPU(), m, 2, false)
	require.NoError(t, n.SetInput([]float32{1, 2, -1, 0}))
	o, err := n.Forward(2)
	require.NoError(t, err)
	out := make([]float32, 2)
	require.NoError(t, n.Dev.Download(o, out))
	// row 1: h = relu([1*1+2*2, 1*-1+2*1+0.5]) = [5, 1.5] -> 6.75 ; row 2: h = relu([-1, 1.5]) = [0, 1.5] -> 1.75
	assert.Equal(t, []float32{6.75, 1.75}, out)
	_, err = n.Forward(3)
	assert.Error(t, err, "batch larger than MaxBatch")
}

func TestNetwork_SetInput(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
	n, _ := NewNetwork(NewCPU(), m, 1, false)
	assert.Error(t, n.SetInput([]float32{1, 2, 3}))
	assert.NoError(t, n.SetInput([]float32{1, 2}))
}

// TestNetwork_Backward checks every gradient against central finite differences of the loss.
func TestNetwork_Backward(t *testing.T) {
	cases := []struct {
		task    model.TabularTask
		outputs int
		y       []float32
	}{
		{model.TABULAR_REGRESSION, 2, []float32{0.3, -1, 1.2, 0.5, -0.4, 2}},
		{model.TABULAR_BINARY, 1, []float32{1, 0, 1}},
		{model.TABULAR_MULTICLASS, 3, []float32{2, 0, 1}},
	}
	for _, c := range cases {
		for _, act := range []model.TabularActivation{model.TABULAR_ACT_SILU, model.TABULAR_ACT_GELU, model.TABULAR_ACT_GELU_TANH, model.TABULAR_ACT_SIGMOID, model.TABULAR_ACT_RELU} {
			t.Run(c.task.String()+"/"+act.String(), func(t *testing.T) {
				m, err := NewMLP(smallSpec(c.task, act, c.outputs), 7)
				require.NoError(t, err)
				x := randRows(3, 3, 11)
				dev := NewCPU()
				n, err := NewNetwork(dev, m, 3, true)
				require.NoError(t, err)
				defer n.Close()
				buf := make([]float32, 9)
				m.Standardize(x, buf)
				require.NoError(t, n.SetInput(buf))
				o, err := n.Forward(3)
				require.NoError(t, err)
				out := make([]float32, 3*c.outputs)
				require.NoError(t, dev.Download(o, out))
				grad := make([]float32, len(out))
				LossGrad(c.task, out, c.y, nil, 3, c.outputs, 1, grad)
				require.NoError(t, n.Backward(grad, 3))
				gw, gb, err := n.Gradients()
				require.NoError(t, err)
				const h = 1e-3
				check := func(p *float32, analytic float32, what string) {
					orig := *p
					*p = orig + h
					lp := lossOf(m, x, c.y)
					*p = orig - h
					lm := lossOf(m, x, c.y)
					*p = orig
					num := (lp - lm) / (2 * h)
					assert.InDelta(t, num, float64(analytic), 2e-3+0.02*math.Abs(num), what)
				}
				for l := range m.W {
					for i := range m.W[l] {
						check(&m.W[l][i], gw[l][i], "weight")
					}
					for i := range m.B[l] {
						check(&m.B[l][i], gb[l][i], "bias")
					}
				}
			})
		}
	}
	t.Run("without gradients", func(t *testing.T) {
		m, _ := NewMLP(model.TabularSpec{Inputs: 1, Outputs: 1}, 1)
		n, _ := NewNetwork(NewCPU(), m, 1, false)
		assert.Error(t, n.Backward([]float32{1}, 1))
	})
}

func TestNetwork_Step(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 1, Outputs: 1, Task: model.TABULAR_REGRESSION}, 1)
	m.W, m.B = [][]float32{{0}}, [][]float32{{0}}
	n, _ := NewNetwork(NewCPU(), m, 1, true)
	require.NoError(t, n.SetInput([]float32{1}))
	_, _ = n.Forward(1)
	require.NoError(t, n.Backward([]float32{-1}, 1)) // loss decreases when the output grows
	require.NoError(t, n.Step(AdamW{LR: 0.1, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: 0}))
	require.NoError(t, n.CopyTo(m))
	assert.InDelta(t, 0.1, float64(m.W[0][0]), 1e-4, "first Adam step moves by lr")
	assert.InDelta(t, 0.1, float64(m.B[0][0]), 1e-4)
}

func TestNetwork_Gradients(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 1, Outputs: 1}, 1)
	n, _ := NewNetwork(NewCPU(), m, 1, false)
	_, _, err := n.Gradients()
	assert.Error(t, err)
	t.Run("reports whichever device operation fails", func(t *testing.T) {
		m, err := NewMLP(smallSpec(model.TABULAR_REGRESSION, model.TABULAR_ACT_RELU, 1), 1)
		require.NoError(t, err)
		requireEveryFailureReported(t, func(dev Device) error {
			n, err := NewNetwork(dev, m, 1, true)
			if err != nil {
				return err
			}
			defer n.Close()
			_, _, err = n.Gradients()
			return err
		})
	})
}

func TestNetwork_CopyTo(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	n, _ := NewNetwork(NewCPU(), m, 1, false)
	c := m.Clone()
	c.W[0][0] = 42
	require.NoError(t, n.CopyTo(c))
	assert.Equal(t, m.W, c.W)
}

func TestNetwork_Predict(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 3)
	n, _ := NewNetwork(NewCPU(), m, 2, false) // forces several batches
	p, err := n.Predict(m, randRows(5, 3, 1))
	require.NoError(t, err)
	require.Len(t, p, 5)
	for _, v := range p {
		assert.True(t, v > 0 && v < 1)
	}
	t.Run("reports whichever device operation fails", func(t *testing.T) {
		requireEveryFailureReported(t, func(dev Device) error {
			n, err := NewNetwork(dev, m, 2, false)
			if err != nil {
				return err
			}
			defer n.Close()
			_, err = n.Predict(m, randRows(3, 3, 1))
			return err
		})
	})
}

func TestNetwork_Close(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 3)
	n, _ := NewNetwork(NewCPU(), m, 2, true)
	n.Close()
	assert.Nil(t, n.w)
	assert.NotPanics(t, n.Close)
}
