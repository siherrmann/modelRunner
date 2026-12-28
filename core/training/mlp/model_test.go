package mlp

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTask_String(t *testing.T) {
	assert.Equal(t, "binary", model.TABULAR_BINARY.String())
	assert.Equal(t, "task(7)", model.TabularTask(7).String())
}

func TestParseTask(t *testing.T) {
	for _, k := range []model.TabularTask{model.TABULAR_REGRESSION, model.TABULAR_BINARY, model.TABULAR_MULTICLASS} {
		got, err := model.ParseTabularTask(k.String())
		require.NoError(t, err)
		assert.Equal(t, k, got)
	}
	_, err := model.ParseTabularTask("ranking")
	assert.Error(t, err)
}

func TestSpec_Validate(t *testing.T) {
	cases := []struct {
		name string
		s    model.TabularSpec
		ok   bool
	}{
		{"valid", model.TabularSpec{Inputs: 3, Hidden: []int{4}, Outputs: 1, Act: model.TABULAR_ACT_RELU}, true},
		{"no hidden layer", model.TabularSpec{Inputs: 3, Outputs: 1}, true},
		{"zero inputs", model.TabularSpec{Inputs: 0, Outputs: 1}, false},
		{"zero width", model.TabularSpec{Inputs: 3, Hidden: []int{0}, Outputs: 1}, false},
		{"multiclass needs 2 outputs", model.TabularSpec{Inputs: 3, Outputs: 1, Task: model.TABULAR_MULTICLASS}, false},
		{"bad activation", model.TabularSpec{Inputs: 3, Outputs: 1, Act: 9}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.ok {
				assert.NoError(t, c.s.Validate())
			} else {
				assert.Error(t, c.s.Validate())
			}
		})
	}
}

func TestSpec_dims(t *testing.T) {
	assert.Equal(t, []int{3, 5, 4, 2}, model.TabularSpec{Inputs: 3, Hidden: []int{5, 4}, Outputs: 2}.Dims())
}

func TestNewMLP(t *testing.T) {
	m, err := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	require.NoError(t, err)
	assert.Len(t, m.W, 3)
	assert.Len(t, m.W[0], 15)
	assert.Equal(t, []float32{1, 1, 1}, m.Std)
	m2, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	assert.Equal(t, m.W, m2.W, "deterministic per seed")
	_, err = NewMLP(model.TabularSpec{}, 1)
	assert.Error(t, err)
}

func TestMLP_FitStandardization(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
	m.FitStandardization([][]float32{{1, 5}, {3, 5}})
	assert.Equal(t, []float32{2, 5}, m.Mean)
	assert.Equal(t, []float32{1, 1}, m.Std, "constant feature keeps std 1")
	t.Run("a broken value does not count", func(t *testing.T) {
		nan, inf := float32(math.NaN()), float32(math.Inf(1))
		m, err := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
		require.NoError(t, err)
		m.FitStandardization([][]float32{{1, nan}, {nan, inf}, {3, nan}})
		assert.Equal(t, []float32{2, 0}, m.Mean)
		assert.Equal(t, []float32{1, 1}, m.Std)
	})
	t.Run("without rows keeps what is there", func(t *testing.T) {
		m.FitStandardization(nil)
		assert.Equal(t, []float32{2, 5}, m.Mean)
		assert.Equal(t, []float32{1, 1}, m.Std)
	})
}

func TestMLP_Standardize(t *testing.T) {
	m, _ := NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1}, 1)
	m.Mean, m.Std = []float32{1, 0}, []float32{2, 1}
	dst := make([]float32, 4)
	m.Standardize([][]float32{{3, 1}, {float32(math.NaN()), float32(math.Inf(1))}}, dst)
	assert.Equal(t, []float32{1, 1, 0, 0}, dst, "non-finite inputs become the mean")
}

func Test_finite(t *testing.T) {
	t.Run("a number is", func(t *testing.T) { assert.True(t, finite(-1.5)) })
	t.Run("NaN and the infinities are not", func(t *testing.T) {
		assert.False(t, finite(math.NaN()))
		assert.False(t, finite(math.Inf(1)))
		assert.False(t, finite(math.Inf(-1)))
	})
}

func TestMLP_Params(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	assert.Equal(t, 3*5+5+5*4+4+4*1+1, m.Params())
}

func TestMLP_Clone(t *testing.T) {
	m, _ := NewMLP(smallSpec(model.TABULAR_BINARY, model.TABULAR_ACT_RELU, 1), 1)
	c := m.Clone()
	c.W[0][0] = 99
	c.Spec.Hidden[0] = 99
	assert.NotEqual(t, float32(99), m.W[0][0])
	assert.Equal(t, 5, m.Spec.Hidden[0])
	t.Run("copies the metadata", func(t *testing.T) {
		m.Meta["features"] = "a"
		c := m.Clone()
		c.Meta["features"] = "b"
		assert.Equal(t, "a", m.Meta["features"])
	})
}

func TestOutputTransform(t *testing.T) {
	t.Run("binary", func(t *testing.T) {
		o := []float32{0}
		OutputTransform(model.TABULAR_BINARY, o, 1)
		assert.Equal(t, float32(0.5), o[0])
	})
	t.Run("multiclass rows sum to 1", func(t *testing.T) {
		o := []float32{1, 2, 3, 0, 0, 0}
		OutputTransform(model.TABULAR_MULTICLASS, o, 3)
		assert.InDelta(t, 1, float64(o[0]+o[1]+o[2]), 1e-6)
		assert.InDelta(t, 1.0/3, float64(o[4]), 1e-6)
	})
	t.Run("regression is identity", func(t *testing.T) {
		o := []float32{-3}
		OutputTransform(model.TABULAR_REGRESSION, o, 1)
		assert.Equal(t, float32(-3), o[0])
	})
}
