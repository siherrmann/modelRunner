package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/model"
)

// fakePredictor is a KIND_PREDICTION engine that predicts the sum of every
// row and evaluates to auc, or fails with err.
type fakePredictor struct {
	plainEngine
	auc float64
	err error
}

// CreatePrediction returns the sum of every row.
func (f *fakePredictor) CreatePrediction(_ context.Context, x [][]float32) ([][]float32, error) {
	if f.err != nil {
		return nil, f.err
	}
	out := make([][]float32, len(x))
	for i, r := range x {
		var s float32
		for _, v := range r {
			s += v
		}
		out[i] = []float32{s}
	}
	return out, nil
}

// EvaluatePredictor returns auc, or fails with err.
func (f *fakePredictor) EvaluatePredictor(context.Context, model.TabularDataset) (float64, error) {
	return f.auc, f.err
}

// separable is a binary dataset whose label is whether the first feature is
// positive.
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

// trainedPredictor trains a small binary predictor on the CPU and returns the
// runner it was trained with and the saved predictor.
func trainedPredictor(t *testing.T) (*ModelRunner, *model.Predictor) {
	t.Helper()
	mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close(context.Background()) })
	o := model.DefaultTabularTrainOptions()
	o.Epochs, o.BatchSize, o.LR = 100, 32, 1e-2
	p, err := mr.CreatePredictor(context.Background(), &model.Predictor{
		Path:     filepath.Join(t.TempDir(), "p.safetensors"),
		Spec:     model.TabularSpec{Inputs: 2, Hidden: []int{8}, Outputs: 1, Act: model.TABULAR_ACT_GELU, Task: model.TABULAR_BINARY},
		Train:    separable(200),
		Val:      separable(40),
		Options:  &o,
		Features: []string{"a", "b"},
		Meta:     map[string]string{"source": "test"},
	})
	require.NoError(t, err)
	return mr, p
}

func TestModelRunner_CreatePredictor(t *testing.T) {
	ctx := context.Background()

	t.Run("trains and saves the model with its features and metadata", func(t *testing.T) {
		_, p := trainedPredictor(t)
		assert.NotEmpty(t, p.History.Epochs)
		assert.Equal(t, "cpu", p.History.Device)
		assert.Equal(t, []string{"a", "b"}, p.Features)
		assert.Equal(t, "test", p.Meta["source"])
		_, err := os.Stat(p.Path)
		assert.NoError(t, err)
	})

	t.Run("a predictor without a path is invalid", func(t *testing.T) {
		_, err := testRunner(t).CreatePredictor(ctx, &model.Predictor{})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a dataset that does not fit the spec fails", func(t *testing.T) {
		mr, err := Open(ctx, Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.CreatePredictor(ctx, &model.Predictor{
			Path:  filepath.Join(t.TempDir(), "p.safetensors"),
			Spec:  model.TabularSpec{Inputs: 3, Outputs: 1, Task: model.TABULAR_BINARY},
			Train: separable(10),
		})
		assert.ErrorContains(t, err, "create predictor")
	})

	t.Run("a folder that does not exist cannot hold the file", func(t *testing.T) {
		mr, err := Open(ctx, Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		o := model.TabularTrainOptions{Epochs: 1, BatchSize: 8}
		_, err = mr.CreatePredictor(ctx, &model.Predictor{
			Path:    filepath.Join(t.TempDir(), "nope", "p.safetensors"),
			Spec:    model.TabularSpec{Inputs: 2, Outputs: 1, Task: model.TABULAR_BINARY},
			Train:   separable(10),
			Options: &o,
		})
		assert.Error(t, err)
	})
}

func TestModelRunner_GetPredictor(t *testing.T) {
	ctx := context.Background()

	t.Run("reads the spec and the features of the file", func(t *testing.T) {
		mr, p := trainedPredictor(t)
		got, err := mr.GetPredictor(ctx, p.Path)
		require.NoError(t, err)
		assert.Equal(t, p.Spec, got.Spec)
		assert.Equal(t, []string{"a", "b"}, got.Features)
		assert.Equal(t, "test", got.Meta["source"])
	})

	t.Run("a missing file is not found", func(t *testing.T) {
		_, err := testRunner(t).GetPredictor(ctx, filepath.Join(t.TempDir(), "nope.safetensors"))
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a file that is no model fails", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "p.safetensors")
		require.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
		_, err := testRunner(t).GetPredictor(ctx, path)
		assert.ErrorContains(t, err, "get predictor")
	})

	t.Run("an empty path is invalid", func(t *testing.T) {
		_, err := testRunner(t).GetPredictor(ctx, "")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_EvaluatePredictor(t *testing.T) {
	ctx := context.Background()

	t.Run("a trained model separates the classes", func(t *testing.T) {
		mr, p := trainedPredictor(t)
		_, err := mr.CreateModel(ctx, &model.Model{ID: "p", Kind: model.KIND_PREDICTION, Path: p.Path})
		require.NoError(t, err)
		auc, err := mr.EvaluatePredictor(ctx, "p", separable(40))
		require.NoError(t, err)
		assert.Greater(t, auc, 0.9)
	})

	t.Run("returns the score of the engine", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "p", model.KIND_PREDICTION, &fakePredictor{auc: 0.75})
		auc, err := mr.EvaluatePredictor(ctx, "p", separable(2))
		require.NoError(t, err)
		assert.Equal(t, 0.75, auc)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).EvaluatePredictor(ctx, "nope", separable(2))
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "p", model.KIND_PREDICTION, &fakePredictor{err: boom})
		_, err := mr.EvaluatePredictor(ctx, "p", separable(2))
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `evaluate predictor "p"`)
	})
}
