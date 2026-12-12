package modelmanager

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeLoader simulates loads without a GPU: it returns a LoadedModel without a
// pipeline and records which ids were loaded.
type fakeLoader struct {
	mu     sync.Mutex
	loads  []string
	failID map[string]error
}

func (f *fakeLoader) load(ctx context.Context, p model.Model, _ *llm.SharedWeightArena, _ *llm.ParkedKV) (*LoadedModel, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.failID[p.ID]; err != nil {
		return nil, err
	}
	f.loads = append(f.loads, p.ID)
	return NewLoadedModel(ctx, p, nil, 1), nil
}

func testConfig() Config {
	return Config{Models: []ModelConfig{
		{ID: "a", Path: "a.gguf", DisplayName: "A", Quant: "q4"},
		{ID: "b", Path: "b.gguf", DisplayName: "B", Quant: "q8"},
	}}
}

func newTestManager(t *testing.T, opts Options) *Manager {
	t.Helper()
	m, err := NewManager(context.Background(), testConfig(), opts)
	require.NoError(t, err)
	t.Cleanup(m.Close)
	return m
}

func TestManager_Close(t *testing.T) {
	t.Run("with nothing loaded is a no-op and repeatable", func(t *testing.T) {
		m := newTestManager(t, Options{})
		m.Close()
		m.Close()
		assert.Nil(t, m.loaded)
	})
	t.Run("closes the loaded model", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		require.NoError(t, m.ActivateModel(context.Background(), "a"))
		lm := m.loaded["a"]
		m.Close()
		assert.Error(t, lm.Context().Err())
	})
}

func TestManager_ListModel(t *testing.T) {
	t.Run("lists every model in order, none active initially", func(t *testing.T) {
		m := newTestManager(t, Options{})
		infos := listModel(t, m)
		require.Len(t, infos, 2)
		assert.Equal(t, "a", infos[0].ID)
		assert.Equal(t, "B", infos[1].Name)
		assert.Equal(t, "q8", infos[1].Quant)
		assert.False(t, infos[0].Active)
		assert.False(t, infos[1].Active)
	})
	t.Run("marks the active, loading and failed model", func(t *testing.T) {
		m := newTestManager(t, Options{})
		m.mu.Lock()
		m.active = m.models["b"]
		m.switchingID = "a"
		m.mu.Unlock()
		infos := listModel(t, m)
		assert.False(t, infos[0].Active)
		assert.True(t, infos[0].Loading)
		assert.True(t, infos[1].Active)
		m.mu.Lock()
		m.switchingID = ""
		m.lastErr, m.lastErrID = assert.AnError, "a"
		m.mu.Unlock()
		infos = listModel(t, m)
		assert.Equal(t, assert.AnError.Error(), infos[0].Err)
		assert.Empty(t, infos[1].Err)
	})
	t.Run("filters the active model", func(t *testing.T) {
		m := newTestManager(t, Options{})
		m.mu.Lock()
		m.active = m.models["b"]
		m.mu.Unlock()
		got, err := m.ListModel(context.Background(), model.ModelFilter{Active: true})
		require.NoError(t, err)
		require.Len(t, got, 1)
		assert.Equal(t, "b", got[0].ID)
	})
	t.Run("an unknown kind is invalid", func(t *testing.T) {
		_, err := newTestManager(t, Options{}).ListModel(context.Background(), model.ModelFilter{Kind: "video"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

// listModel lists every model of m.
func listModel(t *testing.T, m *Manager) []model.Model {
	t.Helper()
	got, err := m.ListModel(context.Background(), model.ModelFilter{})
	require.NoError(t, err)
	return got
}

// switching is the id being loaded and the error the models report.
func switching(t *testing.T, m *Manager) (id, errText string) {
	t.Helper()
	for _, p := range listModel(t, m) {
		if p.Loading {
			id = p.ID
		}
		if p.Err != "" {
			errText = p.Err
		}
	}
	return id, errText
}

func TestManager_ActivateModel(t *testing.T) {
	ctx := context.Background()
	t.Run("unknown id errors and is recorded", func(t *testing.T) {
		m := newTestManager(t, Options{})
		err := m.ActivateModel(ctx, "nope")
		assert.ErrorContains(t, err, "unknown model")
		assert.ErrorIs(t, err, model.ErrNotFound)
		id, last := switching(t, m)
		assert.Equal(t, "", id)
		assert.Empty(t, last, "no model of the catalogue failed")
	})
	t.Run("a cancelled context skips the switch", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		c, cancel := context.WithCancel(ctx)
		cancel()
		assert.ErrorIs(t, m.ActivateModel(c, "a"), context.Canceled)
		assert.Empty(t, fl.loads)
	})
	t.Run("selecting the active model is a no-op", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		require.NoError(t, m.ActivateModel(ctx, "a"))
		assert.Equal(t, []string{"a"}, fl.loads)
		id, err := switching(t, m)
		assert.Equal(t, "", id)
		assert.Empty(t, err)
	})
	t.Run("refused while the gate is held", func(t *testing.T) {
		m := newTestManager(t, Options{Gate: func() (func(), bool) { return nil, false }})
		err := m.ActivateModel(ctx, "a")
		assert.ErrorContains(t, err, "already in progress")
		_, last := switching(t, m)
		assert.Equal(t, err.Error(), last)
	})
	t.Run("gate is held during the switch and released after", func(t *testing.T) {
		fl := &fakeLoader{}
		held := 0
		m := newTestManager(t, Options{
			Loader: fl.load,
			Gate: func() (func(), bool) {
				held++
				return func() { held-- }, true
			},
			Prepare: func(*LoadedModel) error { assert.Equal(t, 1, held); return nil },
		})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		assert.Equal(t, 0, held)
	})
	t.Run("prepare then activate with old and new, previous is unloaded first", func(t *testing.T) {
		fl := &fakeLoader{}
		var olds, news []string
		m := newTestManager(t, Options{
			Loader:  fl.load,
			Prepare: func(lm *LoadedModel) error { lm.Host = "host-" + lm.Model.ID; return nil },
			OnActivate: func(old, nw *LoadedModel) {
				if old == nil {
					olds = append(olds, "")
				} else {
					olds = append(olds, old.Model.ID)
				}
				news = append(news, nw.Host.(string))
			},
		})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		a := m.loaded["a"]
		require.NoError(t, m.ActivateModel(ctx, "b"))
		assert.Equal(t, []string{"", "a"}, olds)
		assert.Equal(t, []string{"host-a", "host-b"}, news)
		assert.Error(t, a.Context().Err(), "the previous model is closed")
		assert.NotContains(t, m.loaded, "a")
		assert.Equal(t, "b", m.ActiveID())
	})
	t.Run("a failing load restores the previous model", func(t *testing.T) {
		fl := &fakeLoader{}
		activations := 0
		m := newTestManager(t, Options{Loader: fl.load, OnActivate: func(_, _ *LoadedModel) { activations++ }})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		fl.failID = map[string]error{"b": fmt.Errorf("boom")}
		err := m.ActivateModel(ctx, "b")
		assert.ErrorContains(t, err, "boom")
		assert.Equal(t, "a", m.ActiveID())
		assert.Equal(t, 2, activations)
		assert.Equal(t, []string{"a", "a"}, fl.loads)
		infos := listModel(t, m)
		assert.Equal(t, err.Error(), infos[1].Err)
	})
	t.Run("a failing prepare fails the load and closes the model", func(t *testing.T) {
		fl := &fakeLoader{}
		var closed *LoadedModel
		m := newTestManager(t, Options{Loader: fl.load, Prepare: func(lm *LoadedModel) error { closed = lm; return fmt.Errorf("no template") }})
		err := m.ActivateModel(ctx, "a")
		assert.ErrorContains(t, err, "A: no template")
		assert.Equal(t, "", m.ActiveID())
		require.NotNil(t, closed)
		assert.Error(t, closed.Context().Err())
	})
	t.Run("switching id is the target while loading and the old error is cleared", func(t *testing.T) {
		var m *Manager
		var midID string
		var midErr string
		loader := func(c context.Context, p model.Model, _ *llm.SharedWeightArena, _ *llm.ParkedKV) (*LoadedModel, error) {
			midID, midErr = switching(t, m)
			return NewLoadedModel(c, p, nil, 1), nil
		}
		m = newTestManager(t, Options{Loader: loader})
		m.setLastErr("a", assert.AnError)
		require.NoError(t, m.ActivateModel(ctx, "b"))
		assert.Equal(t, "b", midID)
		assert.Empty(t, midErr)
		id, err := switching(t, m)
		assert.Equal(t, "", id)
		assert.Empty(t, err)
	})
	t.Run("failing load and failing restore leave no active model", func(t *testing.T) {
		loads := 0
		loader := func(c context.Context, p model.Model, _ *llm.SharedWeightArena, _ *llm.ParkedKV) (*LoadedModel, error) {
			loads++
			if loads > 1 {
				return nil, fmt.Errorf("boom %s", p.ID)
			}
			return NewLoadedModel(c, p, nil, 1), nil
		}
		m := newTestManager(t, Options{Loader: loader})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		err := m.ActivateModel(ctx, "b")
		assert.ErrorContains(t, err, "boom b")
		assert.Equal(t, "", m.ActiveID())
		assert.Empty(t, m.loaded)
		assert.Equal(t, 3, loads, "load of b, then the restore attempt of a")
		infos := listModel(t, m)
		assert.Equal(t, err.Error(), infos[1].Err)
		assert.Empty(t, infos[0].Err)
	})
	t.Run("failing prepare on the new model restores the previous one and activates it", func(t *testing.T) {
		fl := &fakeLoader{}
		var news []string
		m := newTestManager(t, Options{
			Loader: fl.load,
			Prepare: func(lm *LoadedModel) error {
				if lm.Model.ID == "b" {
					return fmt.Errorf("no template")
				}
				return nil
			},
			OnActivate: func(_, nw *LoadedModel) { news = append(news, nw.Model.ID) },
		})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		err := m.ActivateModel(ctx, "b")
		assert.ErrorContains(t, err, "B: no template")
		assert.Equal(t, "a", m.ActiveID())
		assert.Equal(t, []string{"a", "a"}, news)
		assert.NoError(t, m.loaded["a"].Context().Err(), "the restored model is live")
	})
	t.Run("gate is released on the error path", func(t *testing.T) {
		fl := &fakeLoader{failID: map[string]error{"a": fmt.Errorf("boom")}}
		held, released := 0, 0
		m := newTestManager(t, Options{
			Loader: fl.load,
			Gate: func() (func(), bool) {
				held++
				return func() { released++ }, true
			},
		})
		assert.Error(t, m.ActivateModel(ctx, "a"))
		assert.Equal(t, 1, held)
		assert.Equal(t, 1, released)
	})
	t.Run("switching away from a model without a pipeline still logs the unload", func(t *testing.T) {
		fl := &fakeLoader{}
		rec := &logRec{}
		m := newTestManager(t, Options{Loader: fl.load, Logf: rec.logf})
		require.NoError(t, m.ActivateModel(ctx, "a"))
		require.NoError(t, m.ActivateModel(ctx, "b"))
		assert.True(t, rec.has("[Switch] unloaded a in"))
		assert.True(t, rec.has("[Switch] loaded b at its floor"))
		assert.Empty(t, m.parked)
	})
	t.Run("the sequence counter increments once per real switch", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		assert.EqualValues(t, 0, m.seq.Load())
		require.NoError(t, m.ActivateModel(ctx, "a"))
		assert.EqualValues(t, 1, m.seq.Load())
		require.NoError(t, m.ActivateModel(ctx, "b"))
		assert.EqualValues(t, 2, m.seq.Load())
		require.NoError(t, m.ActivateModel(ctx, "b"))
		assert.EqualValues(t, 2, m.seq.Load(), "a no-op selection does not bump it")
	})
}

func TestManager_setLastErr(t *testing.T) {
	t.Run("stores and clears the error", func(t *testing.T) {
		m := newTestManager(t, Options{})
		m.setLastErr("a", assert.AnError)
		_, err := switching(t, m)
		assert.Equal(t, assert.AnError.Error(), err)
		m.setLastErr("", nil)
		_, err = switching(t, m)
		assert.Empty(t, err)
	})
}

func TestManager_status(t *testing.T) {
	t.Run("marks the in-flight model and the last error", func(t *testing.T) {
		m := newTestManager(t, Options{})
		m.mu.Lock()
		defer m.mu.Unlock()
		m.switchingID = "b"
		m.lastErr, m.lastErrID = assert.AnError, "b"
		got := m.status(m.models["b"])
		assert.True(t, got.Loading)
		assert.Equal(t, assert.AnError.Error(), got.Err)
		assert.False(t, m.status(m.models["a"]).Loading)
	})
}

func TestManager_takeParked(t *testing.T) {
	t.Run("unknown id gives nil", func(t *testing.T) {
		m := newTestManager(t, Options{})
		assert.Nil(t, m.takeParked("a"))
	})
	t.Run("hands over once and forgets", func(t *testing.T) {
		m := newTestManager(t, Options{})
		pk := &llm.ParkedKV{}
		m.parked["a"] = pk
		assert.Same(t, pk, m.takeParked("a"))
		assert.Nil(t, m.takeParked("a"))
	})
}

func TestManager_ActiveID(t *testing.T) {
	t.Run("empty before the first selection", func(t *testing.T) {
		m := newTestManager(t, Options{})
		assert.Equal(t, "", m.ActiveID())
	})
	t.Run("follows the selected model", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		require.NoError(t, m.ActivateModel(context.Background(), "b"))
		assert.Equal(t, "b", m.ActiveID())
		require.NoError(t, m.ActivateModel(context.Background(), "a"))
		assert.Equal(t, "a", m.ActiveID())
	})
	t.Run("is empty again after a failed first load", func(t *testing.T) {
		fl := &fakeLoader{failID: map[string]error{"a": fmt.Errorf("boom")}}
		m := newTestManager(t, Options{Loader: fl.load})
		assert.Error(t, m.ActivateModel(context.Background(), "a"))
		assert.Equal(t, "", m.ActiveID())
	})
}

func TestManager_DefaultModelID(t *testing.T) {
	t.Run("first model when none is configured", func(t *testing.T) {
		m := newTestManager(t, Options{})
		assert.Equal(t, "a", m.DefaultModelID())
	})
	t.Run("configured default", func(t *testing.T) {
		cfg := testConfig()
		cfg.DefaultModel = "b"
		m, err := NewManager(context.Background(), cfg, Options{})
		require.NoError(t, err)
		t.Cleanup(m.Close)
		assert.Equal(t, "b", m.DefaultModelID())
	})
	t.Run("unknown default falls back to the first model", func(t *testing.T) {
		cfg := testConfig()
		cfg.DefaultModel = "zz"
		m, err := NewManager(context.Background(), cfg, Options{})
		require.NoError(t, err)
		t.Cleanup(m.Close)
		assert.Equal(t, "a", m.DefaultModelID())
	})
}

func TestManager_load(t *testing.T) {
	t.Run("loader error is returned unchanged", func(t *testing.T) {
		fl := &fakeLoader{failID: map[string]error{"a": assert.AnError}}
		m := newTestManager(t, Options{Loader: fl.load})
		lm, err := m.load(m.models["a"])
		assert.Nil(t, lm)
		assert.ErrorIs(t, err, assert.AnError)
	})
	t.Run("prepare runs on the loaded model", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load, Prepare: func(lm *LoadedModel) error { lm.Host = "h"; return nil }})
		lm, err := m.load(m.models["a"])
		require.NoError(t, err)
		assert.Equal(t, "h", lm.Host)
		assert.NoError(t, lm.Context().Err())
	})
	t.Run("failing prepare closes the model and wraps the error", func(t *testing.T) {
		fl := &fakeLoader{}
		var seen *LoadedModel
		m := newTestManager(t, Options{Loader: fl.load, Prepare: func(lm *LoadedModel) error { seen = lm; return assert.AnError }})
		lm, err := m.load(m.models["b"])
		assert.Nil(t, lm)
		assert.ErrorIs(t, err, assert.AnError)
		assert.ErrorContains(t, err, "B:")
		require.NotNil(t, seen)
		assert.Error(t, seen.Context().Err())
	})
	t.Run("hands the parked cache to the loader once", func(t *testing.T) {
		var got *llm.ParkedKV
		loader := func(c context.Context, p model.Model, _ *llm.SharedWeightArena, pk *llm.ParkedKV) (*LoadedModel, error) {
			got = pk
			return NewLoadedModel(c, p, nil, 1), nil
		}
		m := newTestManager(t, Options{Loader: loader})
		pk := &llm.ParkedKV{}
		m.parked["a"] = pk
		_, err := m.load(m.models["a"])
		require.NoError(t, err)
		assert.Same(t, pk, got)
		_, err = m.load(m.models["a"])
		require.NoError(t, err)
		assert.Nil(t, got)
	})
}

func TestNewManager(t *testing.T) {
	t.Run("starts empty with an arena and the default id", func(t *testing.T) {
		m := newTestManager(t, Options{})
		assert.NotNil(t, m.arena)
		assert.Empty(t, m.loaded)
		assert.Empty(t, m.parked)
		assert.Equal(t, "", m.ActiveID())
		assert.Equal(t, "a", m.DefaultModelID())
		assert.NotNil(t, m.opts.Loader)
	})
	t.Run("invalid config is an error", func(t *testing.T) {
		m, err := NewManager(context.Background(), Config{}, Options{})
		assert.ErrorContains(t, err, "at least one model")
		assert.Nil(t, m)
	})
	t.Run("a custom Logf is kept", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		m.opts.Logf("hello %d", 1)
		assert.Equal(t, []string{"hello 1"}, rec.all())
	})
	t.Run("a default Logf is installed when nil", func(t *testing.T) {
		m := newTestManager(t, Options{})
		require.NotNil(t, m.opts.Logf)
		assert.NotPanics(t, func() { m.opts.Logf("") })
	})
	t.Run("a custom Loader is kept", func(t *testing.T) {
		fl := &fakeLoader{}
		m := newTestManager(t, Options{Loader: fl.load})
		require.NoError(t, m.ActivateModel(context.Background(), "a"))
		assert.Equal(t, []string{"a"}, fl.loads)
	})
	t.Run("the context is stored and bounds the loaded models", func(t *testing.T) {
		parent, cancel := context.WithCancel(context.Background())
		fl := &fakeLoader{}
		m, err := NewManager(parent, testConfig(), Options{Loader: fl.load})
		require.NoError(t, err)
		t.Cleanup(m.Close)
		assert.Equal(t, parent, m.ctx)
		require.NoError(t, m.ActivateModel(context.Background(), "a"))
		cancel()
		assert.Error(t, m.loaded["a"].Context().Err())
	})
	// SEAM: Options.PackedCacheDir reaching the default Loader (a closure
	// around LoadModelAtFloor) is not observable without loading a GPU model.
}

func TestManager_GetModel(t *testing.T) {
	ctx := context.Background()
	t.Run("known id returns the model with its status", func(t *testing.T) {
		m := newTestManager(t, Options{})
		p, err := m.GetModel(ctx, "b")
		require.NoError(t, err)
		assert.Equal(t, "b", p.ID)
		assert.Equal(t, model.KIND_COMPLETION, p.Kind)
		assert.Equal(t, "b.gguf", p.Path)
		assert.Equal(t, "B", p.Name)
		assert.Equal(t, "q8", p.Quant)
		assert.False(t, p.Active)
	})
	t.Run("unknown id is not found", func(t *testing.T) {
		_, err := newTestManager(t, Options{}).GetModel(ctx, "zz")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestManager_promote(t *testing.T) {
	t.Run("a superseded switch does nothing", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		m.seq.Store(5)
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		m.promote(4, lm)
		assert.Empty(t, rec.all())
		assert.NoError(t, lm.promoteCtx.Err())
	})
	t.Run("a nil model is skipped", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		assert.NotPanics(t, func() { m.promote(0, nil) })
		assert.Empty(t, rec.all())
	})
	t.Run("a model without a pipeline is skipped", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		assert.NotPanics(t, func() { m.promote(0, lm) })
		assert.Empty(t, rec.all())
		assert.NoError(t, lm.promoteCtx.Err())
	})
}

func TestManager_park(t *testing.T) {
	t.Run("a model without a pipeline parks nothing and logs nothing", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		m.park("a", NewLoadedModel(context.Background(), model.Model{}, nil, 1))
		assert.Empty(t, m.parked)
		assert.Empty(t, rec.all())
	})
	// SEAM: the eviction in park (parkedBudgetBytes, drop the entry with the
	// fewest tokens, never the just-parked id) needs lm.Pipe.ParkKV()
	// to return a ParkedKV, i.e. a real runner. It needs a seam (for example a
	// parkKV func field on Manager or LoadedModel) to be tested hermetically.
}

func TestManager_startPromote(t *testing.T) {
	wait := func(t *testing.T, lm *LoadedModel) {
		t.Helper()
		done := make(chan struct{})
		go func() { lm.promoting.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			assert.Fail(t, "promotion goroutine was not tracked to completion")
		}
	}
	t.Run("a superseded promotion finishes without effect", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		m.seq.Store(2)
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		m.startPromote(1, lm)
		wait(t, lm)
		assert.Empty(t, rec.all())
		assert.NoError(t, lm.promoteCtx.Err())
	})
	t.Run("a matching seq with a nil pipeline finishes without effect", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		m.seq.Store(2)
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		m.startPromote(2, lm)
		wait(t, lm)
		assert.Empty(t, rec.all())
		assert.NoError(t, lm.promoteCtx.Err())
	})
	t.Run("the goroutine is tracked so stopPromote waits for it", func(t *testing.T) {
		m := newTestManager(t, Options{})
		lm := NewLoadedModel(context.Background(), model.Model{}, nil, 1)
		m.startPromote(0, lm)
		lm.stopPromote()
		assert.Error(t, lm.promoteCtx.Err())
	})
}

func TestManager_sizeArenaFor(t *testing.T) {
	t.Run("a model without a pipeline leaves the arena and the log alone", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		before := m.arena.Size()
		arena := m.arena
		m.sizeArenaFor(NewLoadedModel(context.Background(), model.Model{}, nil, 1))
		assert.Same(t, arena, m.arena)
		assert.Equal(t, before, m.arena.Size())
		assert.Empty(t, rec.all())
	})
}

func TestManager_activate(t *testing.T) {
	t.Run("without a hook nothing else is touched", func(t *testing.T) {
		rec := &logRec{}
		m := newTestManager(t, Options{Logf: rec.logf})
		assert.NotPanics(t, func() { m.activate(nil, nil) })
		assert.Equal(t, "", m.ActiveID())
		assert.Empty(t, m.loaded)
		assert.Empty(t, rec.all())
	})
	t.Run("passes old and new to the hook", func(t *testing.T) {
		var gotOld, gotNew *LoadedModel
		m := newTestManager(t, Options{OnActivate: func(o, n *LoadedModel) { gotOld, gotNew = o, n }})
		o := NewLoadedModel(context.Background(), model.Model{ID: "a"}, nil, 1)
		n := NewLoadedModel(context.Background(), model.Model{ID: "b"}, nil, 1)
		m.activate(o, n)
		assert.Same(t, o, gotOld)
		assert.Same(t, n, gotNew)
	})
}

// logRec records Logf lines.
type logRec struct {
	mu    sync.Mutex
	lines []string
}

func (l *logRec) logf(format string, args ...any) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.lines = append(l.lines, fmt.Sprintf(format, args...))
}

func (l *logRec) all() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.lines...)
}

func (l *logRec) has(sub string) bool {
	for _, s := range l.all() {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
