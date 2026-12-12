package modelrunner

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreateModel(t *testing.T) {
	ctx := context.Background()

	t.Run("loads the model under the base name of its path", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		mr.loader = func(ctx context.Context, m *model.Model) (engine, error) {
			m.Architecture = "llama"
			return e, nil
		}

		got, err := mr.CreateModel(ctx, &model.Model{Kind: model.KIND_COMPLETION, Path: "/models/qwen3-0.6b.gguf"})
		require.NoError(t, err)
		assert.Equal(t, "qwen3-0.6b", got.ID)
		assert.Equal(t, "llama", got.Architecture)
		assert.True(t, got.Active)
		assert.False(t, got.Loading)
		assert.Same(t, e, mr.models["qwen3-0.6b"].e)
	})

	t.Run("keeps an id that is given", func(t *testing.T) {
		mr := testRunner(t)
		mr.loader = func(context.Context, *model.Model) (engine, error) { return &fakeEngine{}, nil }

		got, err := mr.CreateModel(ctx, &model.Model{ID: "chat", Kind: model.KIND_COMPLETION, Path: "/models/qwen.gguf"})
		require.NoError(t, err)
		assert.Equal(t, "chat", got.ID)
	})

	t.Run("an invalid model is refused before loading", func(t *testing.T) {
		mr := testRunner(t)
		mr.loader = func(context.Context, *model.Model) (engine, error) {
			t.Fatal("loaded an invalid model")
			return nil, nil
		}

		_, err := mr.CreateModel(ctx, &model.Model{Kind: "video", Path: "/models/x"})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.CreateModel(ctx, &model.Model{Kind: model.KIND_COMPLETION})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an id that is taken is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{})

		_, err := mr.CreateModel(ctx, &model.Model{ID: "chat", Kind: model.KIND_COMPLETION, Path: "/models/x.gguf"})
		assert.ErrorIs(t, err, model.ErrExists)
	})

	t.Run("a failed load frees the id", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		mr.loader = func(context.Context, *model.Model) (engine, error) { return nil, boom }

		_, err := mr.CreateModel(ctx, &model.Model{ID: "chat", Kind: model.KIND_COMPLETION, Path: "/models/x.gguf"})
		assert.ErrorIs(t, err, boom)
		assert.NotContains(t, mr.models, "chat")
	})

	t.Run("while loading the model is listed as loading", func(t *testing.T) {
		mr := testRunner(t)
		release := make(chan struct{})
		started := make(chan struct{})
		mr.loader = func(context.Context, *model.Model) (engine, error) {
			close(started)
			<-release
			return &fakeEngine{}, nil
		}

		created := make(chan error)
		go func() {
			_, err := mr.CreateModel(ctx, &model.Model{ID: "chat", Kind: model.KIND_COMPLETION, Path: "/models/x.gguf"})
			created <- err
		}()
		select {
		case <-started:
		case err := <-created:
			require.FailNow(t, "create returned before loading", "%v", err)
		}
		got, err := mr.GetModel(ctx, "chat")
		require.NoError(t, err)
		assert.True(t, got.Loading)
		_, err = mr.CreateModel(ctx, &model.Model{ID: "chat", Kind: model.KIND_COMPLETION, Path: "/models/x.gguf"})
		assert.ErrorIs(t, err, model.ErrExists)
		close(release)
		assert.NoError(t, <-created)
	})

	t.Run("a closed runner refuses", func(t *testing.T) {
		mr := testRunner(t)
		require.NoError(t, mr.Close(ctx))
		_, err := mr.CreateModel(ctx, &model.Model{Kind: model.KIND_COMPLETION, Path: "/models/x.gguf"})
		assert.ErrorContains(t, err, "closed")
	})
}

func TestModelRunner_load(t *testing.T) {
	t.Run("an unknown kind is invalid", func(t *testing.T) {
		_, err := testRunner(t).load(context.Background(), &model.Model{Kind: "video"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_UpdateModel(t *testing.T) {
	ctx := context.Background()

	t.Run("sets the adapter of the model", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		addFake(mr, "chat", model.KIND_COMPLETION, e)

		got, err := mr.UpdateModel(ctx, &model.Model{ID: "chat", Adapter: "/a.safetensors", AdapterScale: 0.5})
		require.NoError(t, err)
		assert.Equal(t, "/a.safetensors", got.Adapter)
		assert.Equal(t, "/a.safetensors", e.adapter)
		assert.Equal(t, float32(0.5), e.scale)
		assert.Equal(t, "/models/chat", got.Path)
	})

	t.Run("an empty adapter removes it", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{adapter: "/a.safetensors"}
		addFake(mr, "chat", model.KIND_COMPLETION, e)

		got, err := mr.UpdateModel(ctx, &model.Model{ID: "chat"})
		require.NoError(t, err)
		assert.Empty(t, got.Adapter)
		assert.Empty(t, e.adapter)
	})

	t.Run("an update without an id is invalid", func(t *testing.T) {
		_, err := testRunner(t).UpdateModel(ctx, &model.Model{Adapter: "/a.safetensors"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a model that takes no adapter is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "emb", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.UpdateModel(ctx, &model.Model{ID: "emb", Adapter: "/a.safetensors"})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("a failing engine leaves the model as it was", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{err: boom})

		_, err := mr.UpdateModel(ctx, &model.Model{ID: "chat", Adapter: "/a.safetensors"})
		assert.ErrorIs(t, err, boom)
		assert.Empty(t, mr.models["chat"].m.Adapter)
	})
}

func TestModelRunner_DeleteModel(t *testing.T) {
	ctx := context.Background()

	t.Run("unloads the model", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		addFake(mr, "chat", model.KIND_COMPLETION, e)

		require.NoError(t, mr.DeleteModel(ctx, "chat"))
		assert.True(t, e.isClosed())
		assert.NotContains(t, mr.models, "chat")
	})

	t.Run("an unknown id is not found", func(t *testing.T) {
		assert.ErrorIs(t, testRunner(t).DeleteModel(ctx, "nope"), model.ErrNotFound)
	})

	t.Run("a model that is still loading is not found", func(t *testing.T) {
		mr := testRunner(t)
		mr.models["chat"] = &loaded{m: model.Model{ID: "chat", Loading: true}}
		assert.ErrorIs(t, mr.DeleteModel(ctx, "chat"), model.ErrNotFound)
	})

	t.Run("the error of the close is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{err: boom})
		assert.ErrorIs(t, mr.DeleteModel(ctx, "chat"), boom)
	})
}

func TestModelRunner_GetModel(t *testing.T) {
	ctx := context.Background()

	t.Run("returns a copy of the model", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{})

		got, err := mr.GetModel(ctx, "chat")
		require.NoError(t, err)
		assert.Equal(t, "/models/chat", got.Path)
		got.Path = "changed"
		assert.Equal(t, "/models/chat", mr.models["chat"].m.Path)
	})

	t.Run("an unknown id is not found", func(t *testing.T) {
		_, err := testRunner(t).GetModel(ctx, "nope")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_ListModel(t *testing.T) {
	ctx := context.Background()
	mr := testRunner(t)
	addFake(mr, "b", model.KIND_EMBEDDING, &fakeEngine{})
	addFake(mr, "a", model.KIND_COMPLETION, &fakeEngine{})
	mr.models["c"] = &loaded{m: model.Model{ID: "c", Kind: model.KIND_COMPLETION, Loading: true}}

	t.Run("lists every model by id", func(t *testing.T) {
		got, err := mr.ListModel(ctx, model.ModelFilter{})
		require.NoError(t, err)
		require.Len(t, got, 3)
		assert.Equal(t, []string{"a", "b", "c"}, []string{got[0].ID, got[1].ID, got[2].ID})
	})

	t.Run("filters by kind", func(t *testing.T) {
		got, err := mr.ListModel(ctx, model.ModelFilter{Kind: model.KIND_EMBEDDING})
		require.NoError(t, err)
		require.Len(t, got, 1)
		assert.Equal(t, "b", got[0].ID)
	})

	t.Run("filters the active models", func(t *testing.T) {
		got, err := mr.ListModel(ctx, model.ModelFilter{Active: true})
		require.NoError(t, err)
		assert.Len(t, got, 2)
	})

	t.Run("an unknown kind is invalid", func(t *testing.T) {
		_, err := mr.ListModel(ctx, model.ModelFilter{Kind: "video"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestModelRunner_CountToken(t *testing.T) {
	ctx := context.Background()

	t.Run("counts the tokens of the text", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{})
		n, err := mr.CountToken(ctx, "chat", "hello")
		require.NoError(t, err)
		assert.Equal(t, 5, n)
	})

	t.Run("a model that counts no tokens is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "img", model.KIND_IMAGE, &plainEngine{})
		_, err := mr.CountToken(ctx, "img", "hello")
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "chat", model.KIND_COMPLETION, &fakeEngine{err: boom})
		_, err := mr.CountToken(ctx, "chat", "hello")
		assert.ErrorIs(t, err, boom)
	})
}
