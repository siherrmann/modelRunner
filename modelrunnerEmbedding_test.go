package modelrunner

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/embed"
	"github.com/siherrmann/modelrunner/model"
)

// fakeEmbedder records the input it was given and returns res or err.
type fakeEmbedder struct {
	plainEngine
	in  embed.EmbedInput
	res embed.EmbedResult
	err error
}

// CreateEmbedding records in and returns res, or fails with err.
func (f *fakeEmbedder) CreateEmbedding(_ context.Context, in embed.EmbedInput) (embed.EmbedResult, error) {
	f.in = in
	return f.res, f.err
}

func TestModelRunner_loadEmbedding(t *testing.T) {
	t.Run("a folder without a checkpoint fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadEmbedding(context.Background(), &model.Model{Kind: model.KIND_EMBEDDING, Path: filepath.Join(t.TempDir(), "nope")})
		assert.ErrorContains(t, err, "load embedding")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadEmbedding(ctx, &model.Model{Kind: model.KIND_EMBEDDING, Path: "/models/e"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateEmbedding(t *testing.T) {
	ctx := context.Background()

	t.Run("returns one vector per item in their order", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeEmbedder{res: embed.EmbedResult{Embeddings: [][]float32{{1, 0}, {0, 1}}, Dim: 2}}
		addFake(mr, "e", model.KIND_EMBEDDING, f)

		in := &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}, {Text: "b"}}}
		got, err := mr.CreateEmbedding(ctx, in)
		require.NoError(t, err)
		assert.Equal(t, []string{"a", "b"}, f.in.Texts)
		assert.Empty(t, f.in.Items)
		assert.Equal(t, 2, got.Dim)
		assert.Equal(t, []float32{1, 0}, got.Items[0].Vector)
		assert.Equal(t, []float32{0, 1}, got.Items[1].Vector)
		assert.Nil(t, in.Items[0].Vector, "the input is not changed")
	})

	t.Run("hands the Matryoshka dimension to the engine", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeEmbedder{res: embed.EmbedResult{Embeddings: [][]float32{{1}}, Dim: 1}}
		addFake(mr, "e", model.KIND_EMBEDDING, f)

		got, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}}, Dim: 1})
		require.NoError(t, err)
		assert.Equal(t, 1, f.in.Dim)
		assert.Equal(t, 1, got.Dim)
	})

	t.Run("an invalid set is refused", func(t *testing.T) {
		mr := testRunner(t)
		_, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e"})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}}, Dim: -1})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an empty item is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{})
		_, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}, {}}})
		assert.ErrorIs(t, err, model.ErrInvalid)
		assert.ErrorContains(t, err, "item 1")
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateEmbedding(ctx, &model.EmbeddingSet{Model: "nope", Items: []model.Embedding{{Text: "a"}}})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{})
		_, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "chat", Items: []model.Embedding{{Text: "a"}}})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{err: boom})
		_, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}}})
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a vector count that does not match the items is an error", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{res: embed.EmbedResult{Embeddings: [][]float32{{1}}}})
		_, err := mr.CreateEmbedding(ctx, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a"}, {Text: "b"}}})
		assert.ErrorContains(t, err, "1 vectors for 2 items")
	})
}

func Test_embedInput(t *testing.T) {
	dir := t.TempDir()
	png := filepath.Join(dir, "a.png")
	require.NoError(t, image.SavePNG(png, image.NewImageTensor(3, 4, 4)))
	wav := filepath.Join(dir, "a.wav")
	var buf bytes.Buffer
	require.NoError(t, audio.WriteWAV(&buf, make([]float32, 160), 16000, 1))
	require.NoError(t, os.WriteFile(wav, buf.Bytes(), 0o644))

	t.Run("texts alone go as texts", func(t *testing.T) {
		in, err := embedInput(&model.EmbeddingSet{Items: []model.Embedding{{Text: "a"}, {Text: "b"}}, Dim: 3})
		require.NoError(t, err)
		assert.Equal(t, embed.EmbedInput{Texts: []string{"a", "b"}, Dim: 3}, in)
	})

	t.Run("media makes every item an item with its files read", func(t *testing.T) {
		in, err := embedInput(&model.EmbeddingSet{Items: []model.Embedding{{Text: "a"}, {Image: png}, {Text: "c", Audio: wav}}})
		require.NoError(t, err)
		assert.Empty(t, in.Texts)
		require.Len(t, in.Items, 3)
		assert.Equal(t, "a", in.Items[0].Text)
		require.Len(t, in.Items[1].Images, 1)
		assert.Equal(t, 4, in.Items[1].Images[0].Width)
		assert.Equal(t, "c", in.Items[2].Text)
		require.Len(t, in.Items[2].Audio, 1)
		assert.Len(t, in.Items[2].Audio[0], 160)
		assert.Equal(t, 16000, in.Items[2].AudioSampleRate)
	})

	t.Run("an item without anything is invalid", func(t *testing.T) {
		_, err := embedInput(&model.EmbeddingSet{Items: []model.Embedding{{}}})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a missing image file fails", func(t *testing.T) {
		_, err := embedInput(&model.EmbeddingSet{Items: []model.Embedding{{Image: filepath.Join(dir, "nope.png")}}})
		assert.ErrorIs(t, err, fs.ErrNotExist)
		assert.ErrorContains(t, err, "item 0")
	})

	t.Run("a missing audio file fails", func(t *testing.T) {
		_, err := embedInput(&model.EmbeddingSet{Items: []model.Embedding{{Text: "a"}, {Audio: filepath.Join(dir, "nope.wav")}}})
		assert.ErrorIs(t, err, fs.ErrNotExist)
		assert.ErrorContains(t, err, "item 1")
	})
}
