package modelrunner

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/modalities/rerank"
	"github.com/siherrmann/modelrunner/model"
)

// fakeRanker records the input it was given and returns res or err.
type fakeRanker struct {
	plainEngine
	in  rerank.RerankInput
	res []rerank.RerankResult
	err error
}

// CreateRanking records in and returns res, or fails with err.
func (f *fakeRanker) CreateRanking(_ context.Context, in rerank.RerankInput) ([]rerank.RerankResult, error) {
	f.in = in
	return f.res, f.err
}

func TestModelRunner_loadRanking(t *testing.T) {
	t.Run("a folder without a checkpoint fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadRanking(context.Background(), &model.Model{Kind: model.KIND_RANKING, Path: filepath.Join(t.TempDir(), "nope")})
		assert.ErrorContains(t, err, "load ranking")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadRanking(ctx, &model.Model{Kind: model.KIND_RANKING, Path: "/models/r"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateRanking(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the scored documents in the order of the engine", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeRanker{res: []rerank.RerankResult{{Document: "b", Score: 2, Index: 1}, {Document: "a", Score: 1, Index: 0}}}
		addFake(mr, "r", model.KIND_RANKING, f)

		got, err := mr.CreateRanking(ctx, &model.Ranking{Model: "r", Query: "q", Documents: []string{"a", "b"}})
		require.NoError(t, err)
		assert.Equal(t, rerank.RerankInput{Query: "q", Documents: []string{"a", "b"}}, f.in)
		assert.Equal(t, []model.RankedEntry{{Index: 1, Document: "b", Score: 2}, {Index: 0, Document: "a", Score: 1}}, got.Results)
		assert.Equal(t, "q", got.Query)
	})

	t.Run("an invalid ranking is refused", func(t *testing.T) {
		mr := testRunner(t)
		_, err := mr.CreateRanking(ctx, &model.Ranking{Model: "r", Query: "q"})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.CreateRanking(ctx, &model.Ranking{Model: "r", Documents: []string{"a"}})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateRanking(ctx, &model.Ranking{Model: "nope", Query: "q", Documents: []string{"a"}})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{})
		_, err := mr.CreateRanking(ctx, &model.Ranking{Model: "e", Query: "q", Documents: []string{"a"}})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "r", model.KIND_RANKING, &fakeRanker{err: boom})
		_, err := mr.CreateRanking(ctx, &model.Ranking{Model: "r", Query: "q", Documents: []string{"a"}})
		assert.ErrorIs(t, err, boom)
	})
}
