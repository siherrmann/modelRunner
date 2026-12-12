package tabular

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/mlp"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// binarySpec is the spec of the saved test model.
var binarySpec = model.TabularSpec{Inputs: 2, Hidden: []int{4}, Outputs: 1, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_BINARY}

// savedModel saves an untrained binary model with the features a and b and returns its path and the model.
func savedModel(t *testing.T) (string, *mlp.MLP) {
	t.Helper()
	m, err := mlp.NewMLP(binarySpec, 1)
	require.NoError(t, err)
	m.Meta["features"] = "a,b"
	p := filepath.Join(t.TempDir(), "m.safetensors")
	require.NoError(t, m.Save(p))
	return p, m
}

// cpuPipeline runs the model m on the CPU reference device, closed at the end of the test.
func cpuPipeline(t *testing.T, m *mlp.MLP) *Pipeline {
	t.Helper()
	p, err := newPipeline(m, mlp.NewCPU())
	require.NoError(t, err)
	t.Cleanup(func() { _ = p.Close() })
	return p
}

func TestNewPipeline(t *testing.T) {
	t.Run("loads a saved model on the CPU", func(t *testing.T) {
		path, _ := savedModel(t)
		p, err := NewPipeline(path, gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer p.Close()
		assert.Equal(t, "cpu", p.Device())
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := NewPipeline(filepath.Join(t.TempDir(), "missing"), gpuer.PLATFORM_CPU)
		assert.Error(t, err)
	})
}

func TestGetPredictor(t *testing.T) {
	t.Run("reads the spec, the features and the metadata", func(t *testing.T) {
		path, _ := savedModel(t)
		p, err := GetPredictor(path)
		require.NoError(t, err)
		assert.Equal(t, path, p.Path)
		assert.Equal(t, binarySpec, p.Spec)
		assert.Equal(t, []string{"a", "b"}, p.Features)
		assert.Equal(t, "a,b", p.Meta["features"])
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := GetPredictor(filepath.Join(t.TempDir(), "missing"))
		assert.Error(t, err)
	})
}

func Test_features(t *testing.T) {
	t.Run("splits the stored names", func(t *testing.T) {
		_, m := savedModel(t)
		assert.Equal(t, []string{"a", "b"}, features(m))
	})

	t.Run("a model without names has none", func(t *testing.T) {
		m, err := mlp.NewMLP(binarySpec, 1)
		require.NoError(t, err)
		assert.Nil(t, features(m))
	})
}

func Test_newPipeline(t *testing.T) {
	t.Run("runs an in-memory model and leaves the device open", func(t *testing.T) {
		_, m := savedModel(t)
		p, err := newPipeline(m, mlp.NewCPU())
		require.NoError(t, err)
		assert.NoError(t, p.Close())
	})
}

func TestPipeline_Device(t *testing.T) {
	t.Run("names the device", func(t *testing.T) {
		_, m := savedModel(t)
		assert.Equal(t, "cpu", cpuPipeline(t, m).Device())
	})
}

func TestPipeline_Spec(t *testing.T) {
	t.Run("is the spec of the model", func(t *testing.T) {
		_, m := savedModel(t)
		assert.Equal(t, binarySpec, cpuPipeline(t, m).Spec())
	})
}

func TestPipeline_Meta(t *testing.T) {
	t.Run("is a copy of the stored metadata", func(t *testing.T) {
		_, m := savedModel(t)
		p := cpuPipeline(t, m)
		p.Meta()["features"] = "x"
		assert.Equal(t, "a,b", p.Meta()["features"])
	})
}

func TestPipeline_Save(t *testing.T) {
	t.Run("a saved model loads again", func(t *testing.T) {
		_, m := savedModel(t)
		path := filepath.Join(t.TempDir(), "again.safetensors")
		require.NoError(t, cpuPipeline(t, m).Save(path))
		p, err := GetPredictor(path)
		require.NoError(t, err)
		assert.Equal(t, binarySpec, p.Spec)
	})
}

func TestPipeline_EvaluatePredictor(t *testing.T) {
	t.Run("is the AUC of a binary model", func(t *testing.T) {
		_, m := savedModel(t)
		auc, err := cpuPipeline(t, m).EvaluatePredictor(context.Background(), model.TabularDataset{X: [][]float32{{1, 2}, {-1, 0}}, Y: []float32{1, 0}})
		require.NoError(t, err)
		assert.True(t, auc == 0 || auc == 0.5 || auc == 1, "two rows give 0, 0.5 or 1, got %v", auc)
	})

	t.Run("a model that is not binary is refused", func(t *testing.T) {
		m, err := mlp.NewMLP(model.TabularSpec{Inputs: 2, Outputs: 1, Act: model.TABULAR_ACT_RELU, Task: model.TABULAR_REGRESSION}, 1)
		require.NoError(t, err)
		_, err = cpuPipeline(t, m).EvaluatePredictor(context.Background(), model.TabularDataset{X: [][]float32{{1, 2}}, Y: []float32{1}})
		assert.ErrorContains(t, err, "binary")
	})
}

func TestPipeline_Features(t *testing.T) {
	t.Run("are the stored feature names", func(t *testing.T) {
		_, m := savedModel(t)
		assert.Equal(t, []string{"a", "b"}, cpuPipeline(t, m).Features())
	})
}

func TestPipeline_CreatePrediction(t *testing.T) {
	t.Run("gives the numbers of the training-side network", func(t *testing.T) {
		path, m := savedModel(t)
		p, err := NewPipeline(path, gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer p.Close()
		got, err := p.CreatePrediction(context.Background(), [][]float32{{1, 2}, {-1, 0.5}})
		require.NoError(t, err)
		n, err := mlp.NewNetwork(mlp.NewCPU(), m, 2, false)
		require.NoError(t, err)
		want, err := n.Predict(m, [][]float32{{1, 2}, {-1, 0.5}})
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{want[0]}, {want[1]}}, got)
	})

	t.Run("a row with the wrong feature count is refused", func(t *testing.T) {
		_, m := savedModel(t)
		_, err := cpuPipeline(t, m).CreatePrediction(context.Background(), [][]float32{{1}})
		assert.Error(t, err)
	})

	t.Run("a closed pipeline is refused", func(t *testing.T) {
		_, m := savedModel(t)
		p := cpuPipeline(t, m)
		require.NoError(t, p.Close())
		_, err := p.CreatePrediction(context.Background(), [][]float32{{1, 2}})
		assert.Error(t, err)
	})

	t.Run("a cancelled context is refused", func(t *testing.T) {
		_, m := savedModel(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := cpuPipeline(t, m).CreatePrediction(ctx, [][]float32{{1, 2}})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestPipeline_Close(t *testing.T) {
	t.Run("a second close does nothing", func(t *testing.T) {
		_, m := savedModel(t)
		p, err := newPipeline(m, mlp.NewCPU())
		require.NoError(t, err)
		assert.NoError(t, p.Close())
		assert.NoError(t, p.Close())
	})
}
