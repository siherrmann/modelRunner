package modelrunner

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/rerank"
	"github.com/siherrmann/modelrunner/model"
)

// fakeClassifier records the input it was given and returns res or err.
type fakeClassifier struct {
	plainEngine
	in  rerank.ClassifyInput
	res rerank.ClassifyResult
	err error
}

// CreateClassification records in and returns res, or fails with err.
func (f *fakeClassifier) CreateClassification(_ context.Context, in rerank.ClassifyInput) (rerank.ClassifyResult, error) {
	f.in = in
	return f.res, f.err
}

func TestModelRunner_CreateClassification(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the logits of the text", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeClassifier{res: rerank.ClassifyResult{Logits: []float32{0.5, -1}}}
		addFake(mr, "c", model.KIND_RANKING, f)

		got, err := mr.CreateClassification(ctx, &model.Classification{Model: "c", Text: "rm -rf /"})
		require.NoError(t, err)
		assert.Equal(t, "rm -rf /", f.in.Text)
		assert.Equal(t, []float32{0.5, -1}, got.Logits)
		assert.Equal(t, "rm -rf /", got.Text)
	})

	t.Run("a classification without text is refused", func(t *testing.T) {
		_, err := testRunner(t).CreateClassification(ctx, &model.Classification{Model: "c"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateClassification(ctx, &model.Classification{Model: "nope", Text: "t"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{})
		_, err := mr.CreateClassification(ctx, &model.Classification{Model: "e", Text: "t"})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "c", model.KIND_RANKING, &fakeClassifier{err: boom})
		_, err := mr.CreateClassification(ctx, &model.Classification{Model: "c", Text: "t"})
		assert.ErrorIs(t, err, boom)
	})
}
