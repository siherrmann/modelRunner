package modelrunner

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/modalities/segment"
	"github.com/siherrmann/modelrunner/model"
)

// fakeSegmenter records the input it was given and returns res or err.
type fakeSegmenter struct {
	plainEngine
	in  segment.SegmentInput
	res segment.SegmentResult
	err error
}

// CreateSegmentation records in and returns res, or fails with err.
func (f *fakeSegmenter) CreateSegmentation(_ context.Context, in segment.SegmentInput) (segment.SegmentResult, error) {
	f.in = in
	return f.res, f.err
}

func TestModelRunner_loadSegmentation(t *testing.T) {
	t.Run("a folder without a checkpoint fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadSegmentation(context.Background(), &model.Model{Kind: model.KIND_SEGMENTATION, Path: filepath.Join(t.TempDir(), "nope")})
		assert.ErrorContains(t, err, "load segmentation")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadSegmentation(ctx, &model.Model{Kind: model.KIND_SEGMENTATION, Path: "/models/s"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateSegmentation(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the sentences with their offsets", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeSegmenter{res: segment.SegmentResult{Sentences: []segment.Sentence{{Text: "A. ", Start: 0, End: 3}, {Text: "B.", Start: 3, End: 5}}}}
		addFake(mr, "s", model.KIND_SEGMENTATION, f)

		got, err := mr.CreateSegmentation(ctx, &model.Segmentation{Model: "s", Text: "A. B.", Threshold: 0.2})
		require.NoError(t, err)
		assert.Equal(t, segment.SegmentInput{Text: "A. B.", Threshold: 0.2}, f.in)
		assert.Equal(t, []model.Sentence{{Text: "A. ", Start: 0, End: 3}, {Text: "B.", Start: 3, End: 5}}, got.Sentences)
	})

	t.Run("an invalid segmentation is refused", func(t *testing.T) {
		mr := testRunner(t)
		_, err := mr.CreateSegmentation(ctx, &model.Segmentation{Model: "s"})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.CreateSegmentation(ctx, &model.Segmentation{Model: "s", Text: "a", Threshold: -1})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateSegmentation(ctx, &model.Segmentation{Model: "nope", Text: "a"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{})
		_, err := mr.CreateSegmentation(ctx, &model.Segmentation{Model: "e", Text: "a"})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "s", model.KIND_SEGMENTATION, &fakeSegmenter{err: boom})
		_, err := mr.CreateSegmentation(ctx, &model.Segmentation{Model: "s", Text: "a"})
		assert.ErrorIs(t, err, boom)
	})
}
