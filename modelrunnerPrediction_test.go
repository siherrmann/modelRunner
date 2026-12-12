package modelrunner

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_loadPrediction(t *testing.T) {
	t.Run("loads a saved predictor", func(t *testing.T) {
		mr, p := trainedPredictor(t)
		m := &model.Model{Kind: model.KIND_PREDICTION, Path: p.Path}
		e, err := mr.loadPrediction(context.Background(), m)
		require.NoError(t, err)
		defer e.Close()
		assert.Equal(t, "mlp", m.Architecture)
		assert.Implements(t, (*predictionCreator)(nil), e)
	})

	t.Run("a missing file fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadPrediction(context.Background(), &model.Model{Kind: model.KIND_PREDICTION, Path: filepath.Join(t.TempDir(), "nope")})
		assert.Error(t, err)
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadPrediction(ctx, &model.Model{Kind: model.KIND_PREDICTION, Path: "/models/p"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreatePrediction(t *testing.T) {
	ctx := context.Background()

	t.Run("predicts every row in its order", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "p", model.KIND_PREDICTION, &fakePredictor{})
		got, err := mr.CreatePrediction(ctx, &model.Prediction{Model: "p", Inputs: [][]float32{{1, 2}, {3, 4}}})
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{3}, {7}}, got.Outputs)
		assert.Equal(t, [][]float32{{1, 2}, {3, 4}}, got.Inputs)
	})

	t.Run("a trained model predicts probabilities", func(t *testing.T) {
		mr, p := trainedPredictor(t)
		_, err := mr.CreateModel(ctx, &model.Model{ID: "p", Kind: model.KIND_PREDICTION, Path: p.Path})
		require.NoError(t, err)
		got, err := mr.CreatePrediction(ctx, &model.Prediction{Model: "p", Inputs: [][]float32{{0.9, 0}, {-0.9, 0}}})
		require.NoError(t, err)
		require.Len(t, got.Outputs, 2)
		assert.Greater(t, got.Outputs[0][0], got.Outputs[1][0])
	})

	t.Run("a prediction without inputs is invalid", func(t *testing.T) {
		_, err := testRunner(t).CreatePrediction(ctx, &model.Prediction{Model: "p"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.CreatePrediction(ctx, &model.Prediction{Model: "e", Inputs: [][]float32{{1}}})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "p", model.KIND_PREDICTION, &fakePredictor{err: boom})
		_, err := mr.CreatePrediction(ctx, &model.Prediction{Model: "p", Inputs: [][]float32{{1}}})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `create prediction on model "p"`)
	})
}
