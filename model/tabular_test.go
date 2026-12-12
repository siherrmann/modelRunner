package model

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTabularTask_String(t *testing.T) {
	t.Run("names every task", func(t *testing.T) {
		assert.Equal(t, "regression", TABULAR_REGRESSION.String())
		assert.Equal(t, "binary", TABULAR_BINARY.String())
		assert.Equal(t, "multiclass", TABULAR_MULTICLASS.String())
		assert.Equal(t, "task(9)", TabularTask(9).String())
	})
}

func TestTabularTask_MarshalText(t *testing.T) {
	t.Run("a spec writes its task by name", func(t *testing.T) {
		b, err := json.Marshal(TabularSpec{Task: TABULAR_MULTICLASS})
		require.NoError(t, err)
		assert.Contains(t, string(b), `"task":"multiclass"`)
	})
}

func TestTabularTask_UnmarshalText(t *testing.T) {
	t.Run("reads a task by name", func(t *testing.T) {
		var task TabularTask
		require.NoError(t, task.UnmarshalText([]byte("binary")))
		assert.Equal(t, TABULAR_BINARY, task)
	})

	t.Run("an unknown name is an error", func(t *testing.T) {
		var task TabularTask
		assert.ErrorContains(t, task.UnmarshalText([]byte("ranking")), "unknown task")
	})
}

func TestParseTabularTask(t *testing.T) {
	t.Run("parses every name", func(t *testing.T) {
		for _, want := range []TabularTask{TABULAR_REGRESSION, TABULAR_BINARY, TABULAR_MULTICLASS} {
			got, err := ParseTabularTask(want.String())
			require.NoError(t, err)
			assert.Equal(t, want, got)
		}
	})

	t.Run("an unknown name is an error", func(t *testing.T) {
		_, err := ParseTabularTask("x")
		assert.Error(t, err)
	})
}

func TestTabularActivation_String(t *testing.T) {
	t.Run("names every activation", func(t *testing.T) {
		assert.Equal(t, "silu", TABULAR_ACT_SILU.String())
		assert.Equal(t, "gelu_tanh", TABULAR_ACT_GELU_TANH.String())
		assert.Equal(t, "activation(9)", TabularActivation(9).String())
	})
}

func TestTabularActivation_MarshalText(t *testing.T) {
	t.Run("a spec writes its activation by name", func(t *testing.T) {
		b, err := json.Marshal(TabularSpec{Act: TABULAR_ACT_RELU})
		require.NoError(t, err)
		assert.Contains(t, string(b), `"act":"relu"`)
	})
}

func TestTabularActivation_UnmarshalText(t *testing.T) {
	t.Run("a spec reads its activation and task by name", func(t *testing.T) {
		var s TabularSpec
		require.NoError(t, json.Unmarshal([]byte(`{"inputs":2,"hidden":[4],"outputs":1,"act":"gelu","task":"binary"}`), &s))
		assert.Equal(t, TabularSpec{Inputs: 2, Hidden: []int{4}, Outputs: 1, Act: TABULAR_ACT_GELU, Task: TABULAR_BINARY}, s)
	})

	t.Run("an unknown name is an error", func(t *testing.T) {
		var a TabularActivation
		assert.ErrorContains(t, a.UnmarshalText([]byte("tanh")), "unknown activation")
	})
}

func TestParseTabularActivation(t *testing.T) {
	t.Run("parses every name", func(t *testing.T) {
		for _, want := range []TabularActivation{TABULAR_ACT_SILU, TABULAR_ACT_GELU, TABULAR_ACT_GELU_TANH, TABULAR_ACT_RELU, TABULAR_ACT_SIGMOID} {
			got, err := ParseTabularActivation(want.String())
			require.NoError(t, err)
			assert.Equal(t, want, got)
		}
	})

	t.Run("an unknown name is an error", func(t *testing.T) {
		_, err := ParseTabularActivation("x")
		assert.Error(t, err)
	})
}

func TestTabularSpec_Validate(t *testing.T) {
	ok := TabularSpec{Inputs: 2, Hidden: []int{4}, Outputs: 1, Act: TABULAR_ACT_RELU, Task: TABULAR_BINARY}
	t.Run("a valid spec passes", func(t *testing.T) {
		assert.NoError(t, ok.Validate())
	})

	for name, mutate := range map[string]func(s *TabularSpec){
		"no inputs":                  func(s *TabularSpec) { s.Inputs = 0 },
		"an empty hidden layer":      func(s *TabularSpec) { s.Hidden = []int{0} },
		"multiclass with one output": func(s *TabularSpec) { s.Task = TABULAR_MULTICLASS },
		"an activation out of range": func(s *TabularSpec) { s.Act = 9 },
		"no outputs":                 func(s *TabularSpec) { s.Outputs = 0 },
	} {
		t.Run(name+" is refused", func(t *testing.T) {
			s := ok
			mutate(&s)
			assert.Error(t, s.Validate())
		})
	}
}

func TestTabularSpec_Dims(t *testing.T) {
	t.Run("the widths include input and output", func(t *testing.T) {
		assert.Equal(t, []int{3, 8, 4, 2}, TabularSpec{Inputs: 3, Hidden: []int{8, 4}, Outputs: 2}.Dims())
	})
}

func TestTabularDataset_Len(t *testing.T) {
	t.Run("counts the rows", func(t *testing.T) {
		assert.Equal(t, 2, TabularDataset{X: [][]float32{{1}, {2}}}.Len())
	})
}

func TestTabularDataset_Check(t *testing.T) {
	binary := TabularSpec{Inputs: 2, Outputs: 1, Task: TABULAR_BINARY}
	multi := TabularSpec{Inputs: 1, Outputs: 3, Task: TABULAR_MULTICLASS}
	t.Run("a dataset that fits passes", func(t *testing.T) {
		assert.NoError(t, TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}, W: []float32{2}}.Check(binary))
		assert.NoError(t, TabularDataset{X: [][]float32{{1}, {2}}, Y: []float32{0, 2}}.Check(multi))
	})

	for name, c := range map[string]struct {
		ds   TabularDataset
		spec TabularSpec
		want string
	}{
		"an empty dataset":     {TabularDataset{}, binary, "empty"},
		"too few targets":      {TabularDataset{X: [][]float32{{1, 2}}}, binary, "targets"},
		"a weight per row":     {TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}, W: []float32{1, 1}}, binary, "weights"},
		"a short row":          {TabularDataset{X: [][]float32{{1}}, Y: []float32{1}}, binary, "features"},
		"a class out of range": {TabularDataset{X: [][]float32{{1}}, Y: []float32{3}}, multi, "out of range"},
	} {
		t.Run(name+" is refused", func(t *testing.T) {
			assert.ErrorContains(t, c.ds.Check(c.spec), c.want)
		})
	}

	t.Run("the JSON form is x, y and w", func(t *testing.T) {
		var ds TabularDataset
		require.NoError(t, json.Unmarshal([]byte(`{"x":[[1,2]],"y":[1]}`), &ds))
		assert.Equal(t, TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}}, ds)
	})
}

func TestDefaultTabularTrainOptions(t *testing.T) {
	t.Run("trains 100 epochs in batches of 256", func(t *testing.T) {
		o := DefaultTabularTrainOptions()
		assert.Equal(t, 100, o.Epochs)
		assert.Equal(t, 256, o.BatchSize)
		assert.Equal(t, 10, o.Patience)
	})
}
