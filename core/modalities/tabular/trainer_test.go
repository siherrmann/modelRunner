package tabular

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// separable is a binary dataset whose label is whether the first feature is positive.
func separable(n int) model.TabularDataset {
	var d model.TabularDataset
	for i := 0; i < n; i++ {
		x := float32(i%17)/8 - 1
		y := float32(0)
		if x > 0 {
			y = 1
		}
		d.X = append(d.X, []float32{x, float32(i%5) / 5})
		d.Y = append(d.Y, y)
	}
	return d
}

// cpuTrainer is a trainer on the CPU reference device, closed at the end of the test.
func cpuTrainer(t *testing.T) *Trainer {
	t.Helper()
	tr, err := NewTrainer(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = tr.Close() })
	return tr
}

func TestNewTrainer(t *testing.T) {
	t.Run("the cpu platform trains on the CPU", func(t *testing.T) {
		assert.Equal(t, "cpu", cpuTrainer(t).Device())
	})
}

func TestTrainer_Device(t *testing.T) {
	t.Run("names the device", func(t *testing.T) {
		assert.Equal(t, "cpu", cpuTrainer(t).Device())
	})
}

func TestTrainer_Close(t *testing.T) {
	t.Run("releases the device", func(t *testing.T) {
		tr, err := NewTrainer(gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		assert.NoError(t, tr.Close())
	})
}

func TestTrainer_CreatePredictor(t *testing.T) {
	spec := model.TabularSpec{Inputs: 2, Hidden: []int{8}, Outputs: 1, Act: model.TABULAR_ACT_GELU, Task: model.TABULAR_BINARY}

	t.Run("trains a model that separates the classes", func(t *testing.T) {
		tr := cpuTrainer(t)
		o := model.DefaultTabularTrainOptions()
		o.Epochs, o.BatchSize, o.LR = 200, 32, 1e-2
		epochs := 0
		o.Log = func(int, float64, float64) { epochs++ }
		p, h, err := tr.CreatePredictor(context.Background(), &model.Predictor{
			Spec: spec, Train: separable(300), Val: separable(60), Options: &o, Features: []string{"a", "b"}, Meta: map[string]string{"source": "test"},
		})
		require.NoError(t, err)
		defer p.Close()
		assert.Equal(t, len(h.Epochs), epochs)
		assert.Equal(t, spec, p.Spec())
		assert.Equal(t, []string{"a", "b"}, p.Features())

		auc, err := p.EvaluatePredictor(context.Background(), separable(60))
		require.NoError(t, err)
		assert.Greater(t, auc, 0.95)

		path := filepath.Join(t.TempDir(), "m.safetensors")
		require.NoError(t, p.Save(path))
		loaded, err := NewPipeline(path, gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer loaded.Close()
		assert.Equal(t, "a,b", loaded.Meta()["features"])
		assert.Equal(t, "test", loaded.Meta()["source"])
	})

	t.Run("nil options train with the defaults", func(t *testing.T) {
		p, h, err := cpuTrainer(t).CreatePredictor(context.Background(), &model.Predictor{Spec: spec, Train: separable(20)})
		require.NoError(t, err)
		defer p.Close()
		assert.Len(t, h.Epochs, model.DefaultTabularTrainOptions().Epochs)
	})

	t.Run("options without epochs are refused", func(t *testing.T) {
		_, _, err := cpuTrainer(t).CreatePredictor(context.Background(), &model.Predictor{Spec: spec, Train: separable(10), Options: &model.TabularTrainOptions{}})
		assert.ErrorContains(t, err, "Epochs and BatchSize")
	})

	t.Run("an invalid spec is refused", func(t *testing.T) {
		_, _, err := cpuTrainer(t).CreatePredictor(context.Background(), &model.Predictor{Spec: model.TabularSpec{}, Train: separable(10)})
		assert.Error(t, err)
	})

	t.Run("a dataset that does not fit the spec is refused", func(t *testing.T) {
		_, _, err := cpuTrainer(t).CreatePredictor(context.Background(), &model.Predictor{Spec: spec, Train: model.TabularDataset{X: [][]float32{{1}}, Y: []float32{1}}})
		assert.ErrorContains(t, err, "train set")
	})

	t.Run("a cancelled context is refused", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := cpuTrainer(t).CreatePredictor(ctx, &model.Predictor{Spec: spec, Train: separable(10)})
		assert.ErrorIs(t, err, context.Canceled)
	})
}
