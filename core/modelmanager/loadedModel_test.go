package modelmanager

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewLoadedModel(t *testing.T) {
	t.Run("takes the profile budget and a live context", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{ID: "a", KVBudgetBytes: 5}, nil, 3)
		assert.EqualValues(t, 5, lm.KVBudgetBytes)
		assert.Equal(t, 3, lm.MaxBatch)
		assert.NoError(t, lm.Context().Err())
	})
}

func TestLoadedModel_Close(t *testing.T) {
	t.Run("cancels the context and runs cleanups last registered first", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		var order []int
		lm.OnClose(func() { order = append(order, 1) })
		lm.OnClose(func() { order = append(order, 2) })
		lm.Close()
		assert.Error(t, lm.Context().Err())
		assert.Equal(t, []int{2, 1}, order)
		lm.Close() // repeatable: cleanups already ran
		assert.Equal(t, []int{2, 1}, order)
	})
	t.Run("releases the pipeline", func(t *testing.T) {
		lm := tinyModel(t, llm.NewSharedWeightArena())
		var live error
		lm.OnClose(func() { live = lm.Pipe.ClaimArena(context.Background()) })
		lm.Close()
		assert.NoError(t, live, "the cleanups run on a live pipeline")
		assert.ErrorIs(t, lm.Pipe.ClaimArena(context.Background()), llm.ErrRunnerClosed)
	})
}

func TestLoadedModel_OnClose(t *testing.T) {
	t.Run("registered function runs exactly once on Close and not before", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		calls := 0
		lm.OnClose(func() { calls++ })
		assert.Equal(t, 0, calls)
		lm.Close()
		assert.Equal(t, 1, calls)
		lm.Close()
		assert.Equal(t, 1, calls, "a repeated Close must not run it again")
	})
	t.Run("concurrent registration keeps every function", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		var n atomic.Int64
		var wg sync.WaitGroup
		for i := 0; i < 50; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				lm.OnClose(func() { n.Add(1) })
			}()
		}
		wg.Wait()
		lm.Close()
		assert.EqualValues(t, 50, n.Load())
	})
	t.Run("runs after the context is cancelled", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		var ctxErr error
		lm.OnClose(func() { ctxErr = lm.Context().Err() })
		lm.Close()
		assert.Error(t, ctxErr)
	})
}

func TestLoadedModel_stopPromote(t *testing.T) {
	t.Run("cancels the climb and waits for it", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		done := make(chan struct{})
		lm.promoting.Add(1)
		go func() {
			defer lm.promoting.Done()
			<-lm.promoteCtx.Done()
			close(done)
		}()
		lm.stopPromote()
		select {
		case <-done:
		default:
			assert.Fail(t, "stopPromote returned before the climb finished")
		}
		assert.Error(t, lm.promoteCtx.Err())
	})
}

// TestLoadModelAtFloor needs a GPU and a real checkpoint (the small SmolVLM
// GGUF of the repo cache), so it only runs with CODER_E2E=1. Note that even a
// failing load initialises the GPU backend, which can keep the test process
// alive, so it must not run in the default unit run.
func TestLoadModelAtFloor(t *testing.T) {
	t.Run("an unknown KV offload is refused before anything is loaded", func(t *testing.T) {
		lm, err := LoadModelAtFloor(context.Background(), model.Model{ID: "x", Path: "x.gguf", KVOffload: "tape"}, llm.NewSharedWeightArena(), nil, "")
		assert.ErrorContains(t, err, "failed to load x.gguf")
		assert.Nil(t, lm)
	})
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run hardware-bound model loads")
	}
	path := filepath.Join("..", "..", ".cache", "SmolVLM-256M-Instruct-Q8_0.gguf")
	if fi, err := os.Stat(path); err != nil || fi.Size() < 1<<20 {
		t.Skipf("%s not in .cache", path)
	}
	t.Run("a missing file is a wrapped load error", func(t *testing.T) {
		_, err := LoadModelAtFloor(context.Background(), model.Model{ID: "x", Path: "does-not-exist.gguf"}, llm.NewSharedWeightArena(), nil, "")
		assert.ErrorContains(t, err, "failed to load")
	})
	t.Run("loads a real model and defaults MaxBatch", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		lm, err := LoadModelAtFloor(ctx, model.Model{ID: "t", Path: path, KVQuant: "q8_0", KVBudgetBytes: 512 << 20}, llm.NewSharedWeightArena(), nil, "")
		require.NoError(t, err)
		defer lm.Close()
		assert.NotNil(t, lm.Pipe)
		assert.Equal(t, DEFAULT_MAX_BATCH, lm.MaxBatch)
	})
}

func TestLoadedModel_Context(t *testing.T) {
	t.Run("live until closed", func(t *testing.T) {
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		assert.NoError(t, lm.Context().Err())
		lm.Close()
		assert.ErrorIs(t, lm.Context().Err(), context.Canceled)
	})
	t.Run("cancelled with the parent context", func(t *testing.T) {
		parent, cancel := context.WithCancel(context.Background())
		lm := NewLoadedModel(parent, model.Model{}, nil, 1)
		cancel()
		assert.Error(t, lm.Context().Err())
	})
}
