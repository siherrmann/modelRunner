package modelrunner

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestOpen(t *testing.T) {
	t.Run("opens with no model loaded", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Verbose: true})
		require.NoError(t, err)
		assert.True(t, mr.o.Verbose)
		assert.Empty(t, mr.models)
	})

	t.Run("a cancelled context is refused", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := Open(ctx, Options{})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_Close(t *testing.T) {
	t.Run("closes every model and the memory", func(t *testing.T) {
		mr := testRunner(t)
		a, b := &fakeEngine{}, &fakeEngine{}
		addFake(mr, "a", model.KIND_COMPLETION, a)
		addFake(mr, "b", model.KIND_EMBEDDING, b)
		mem := &fakeEngine{}
		mr.mem = mem

		require.NoError(t, mr.Close(context.Background()))
		assert.True(t, a.isClosed())
		assert.True(t, b.isClosed())
		assert.True(t, mem.isClosed())
		assert.Empty(t, mr.models)
	})

	t.Run("a second close does nothing", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		addFake(mr, "a", model.KIND_COMPLETION, e)
		require.NoError(t, mr.Close(context.Background()))
		e.closed = false

		require.NoError(t, mr.Close(context.Background()))
		assert.False(t, e.isClosed())
	})

	t.Run("the errors of every close are joined", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "a", model.KIND_COMPLETION, &fakeEngine{err: boom})
		mr.mem = &fakeEngine{err: boom}

		err := mr.Close(context.Background())
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "close model a")
		assert.ErrorContains(t, err, "close memory")
	})

	t.Run("it waits for the calls running on a model", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		addFake(mr, "a", model.KIND_COMPLETION, e)
		_, done, err := engineOf[*fakeEngine](mr, "a")
		require.NoError(t, err)

		closed := make(chan struct{})
		go func() {
			defer close(closed)
			assert.NoError(t, mr.Close(context.Background()))
		}()
		assert.False(t, e.isClosed())
		done()
		<-closed
		assert.True(t, e.isClosed())
	})
}

func Test_engineOf(t *testing.T) {
	t.Run("returns the engine as the interface of its resource", func(t *testing.T) {
		mr := testRunner(t)
		e := &fakeEngine{}
		addFake(mr, "a", model.KIND_COMPLETION, e)

		got, done, err := engineOf[tokenCounter](mr, "a")
		require.NoError(t, err)
		defer done()
		assert.Same(t, e, got)
	})

	t.Run("an unknown id is not found", func(t *testing.T) {
		_, _, err := engineOf[tokenCounter](testRunner(t), "nope")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model that is still loading is not found", func(t *testing.T) {
		mr := testRunner(t)
		mr.models["a"] = &loaded{m: model.Model{ID: "a", Loading: true}}
		_, _, err := engineOf[tokenCounter](mr, "a")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "a", model.KIND_EMBEDDING, &plainEngine{})
		_, _, err := engineOf[tokenCounter](mr, "a")
		assert.ErrorIs(t, err, model.ErrKind)
		assert.ErrorContains(t, err, "embedding")
	})
}

// testRunner opens a ModelRunner and closes it at the end of the test.
func testRunner(t *testing.T) *ModelRunner {
	t.Helper()
	mr, err := Open(context.Background(), Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close(context.Background()) })
	return mr
}

// addFake registers e as the loaded model id of kind k.
func addFake(mr *ModelRunner, id string, k string, e engine) {
	mr.models[id] = &loaded{m: model.Model{ID: id, Kind: k, Path: "/models/" + id, Active: true}, e: e}
}

// plainEngine is a loaded model with no resource interface.
type plainEngine struct{}

// Close does nothing.
func (*plainEngine) Close() error { return nil }

// fakeEngine is a loaded model that counts tokens, takes adapters and
// records whether it was closed.
type fakeEngine struct {
	mu      sync.Mutex
	closed  bool
	err     error
	adapter string
	scale   float32
}

// Close records the close and returns err.
func (f *fakeEngine) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	return f.err
}

// isClosed reports whether Close ran.
func (f *fakeEngine) isClosed() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.closed
}

// CountToken counts one token per byte, or fails with err.
func (f *fakeEngine) CountToken(text string) (int, error) {
	return len(text), f.err
}

// SetAdapter records the adapter, or fails with err.
func (f *fakeEngine) SetAdapter(path string, scale float32) error {
	if f.err != nil {
		return f.err
	}
	f.adapter, f.scale = path, scale
	return nil
}
