package worker

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// learnEnv is a LearnWorker over a real outcome log with n verified tool outcomes; its clock is the field now.
func learnEnv(t *testing.T, n int, tr Trainer) (*LearnWorker, *store.OutcomeLog, *time.Time) {
	t.Helper()
	dir := t.TempDir()
	mem := &store.Memory{Kind: models.User, Dir: t.TempDir()}
	ol := mem.OutcomeLog()
	t.Cleanup(func() { _ = ol.Close() })
	for i := 0; i < n; i++ {
		_, err := ol.CreateOutcome("task", "run", models.ClassOK, []uint64{1}, 1)
		require.NoError(t, err)
	}
	now := time.Now()
	return &LearnWorker{User: "alice", Policy: SchedulePolicy{MinIdle: time.Minute, MinNew: 1, MinInterval: time.Hour, MaxPerDay: 1, NeedGPUFree: true, BackoffAfterFail: 12 * time.Hour},
		Pool:     func(string) *TracePool { return &TracePool{Dir: filepath.Join(dir, "monitor"), Log: ol} },
		StateDir: func(user string) string { return filepath.Join(dir, user) }, LastActive: func() time.Time { return now.Add(-time.Hour) },
		Trainer: tr, Now: func() time.Time { return now }}, ol, &now
}

func TestTrainerFunc_Train(t *testing.T) {
	t.Run("calls the function with context and user", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		err := TrainerFunc(func(c context.Context, user string) error { return errors.Join(c.Err(), errors.New(user)) }).Train(ctx, "alice")
		assert.ErrorIs(t, err, context.Canceled)
		assert.ErrorContains(t, err, "alice")
	})
}

func TestLearnWorker_load(t *testing.T) {
	w := &LearnWorker{User: "alice"}
	dir := t.TempDir()
	w.StateDir = func(string) string { return filepath.Join(dir, "state") }
	t.Run("no file is the zero state", func(t *testing.T) { assert.Equal(t, LearnState{}, w.load()) })
	t.Run("what was saved", func(t *testing.T) {
		s := LearnState{ScopeState: ScopeState{PendingNew: 3, JobsToday: 1, LastJob: time.Unix(5, 0).UTC()}, LastReason: "because"}
		w.save(s)
		assert.Equal(t, s, w.load())
	})
	t.Run("a damaged file is the zero state", func(t *testing.T) {
		require.NoError(t, os.WriteFile(w.statePath(), []byte("{"), 0o600))
		assert.Equal(t, LearnState{}, w.load())
	})
}

func TestLearnWorker_Tick(t *testing.T) {
	ctx := context.Background()
	t.Run("a failed job is reported, remembered and backed off from", func(t *testing.T) {
		calls := 0
		w, _, now := learnEnv(t, 2, TrainerFunc(func(context.Context, string) error { calls++; return errors.New("out of memory") }))
		rep, err := w.Tick(ctx)
		assert.ErrorContains(t, err, "out of memory")
		assert.Equal(t, err, rep.TrainError)
		assert.True(t, rep.Trained)
		st := w.load()
		assert.Equal(t, 2, st.PendingNew, "the outcomes are still untrained")
		assert.Contains(t, st.LastReason, "out of memory")
		*now = now.Add(2 * time.Hour)
		rep, err = w.Tick(ctx)
		require.NoError(t, err)
		assert.False(t, rep.Decision.Run)
		assert.Contains(t, rep.Decision.Reason, "backing off")
		assert.Equal(t, 1, calls)
	})
	t.Run("the daily limit is lifted after a day", func(t *testing.T) {
		tr := &countTrainer{}
		w, ol, now := learnEnv(t, 1, tr)
		_, err := w.Tick(ctx)
		require.NoError(t, err)
		_, err = ol.CreateOutcome("task 2", "run", models.ClassOK, nil, 1)
		require.NoError(t, err)
		start := *now
		*now = start.Add(23 * time.Hour)
		rep, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.Contains(t, rep.Decision.Reason, "daily")
		*now = start.Add(24 * time.Hour)
		rep, err = w.Tick(ctx)
		require.NoError(t, err)
		assert.True(t, rep.Trained, rep.Decision.Reason)
		assert.Equal(t, 2, tr.n)
	})
	t.Run("a busy device postpones the job", func(t *testing.T) {
		tr := &countTrainer{}
		w, _, _ := learnEnv(t, 1, tr)
		w.GPUBusy = func() bool { return true }
		rep, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.False(t, rep.Trained)
		assert.Zero(t, tr.n)
		assert.Equal(t, 1, w.load().PendingNew)
	})
	t.Run("an unknown last turn counts as active", func(t *testing.T) {
		w, _, _ := learnEnv(t, 1, &countTrainer{})
		w.LastActive = nil
		rep, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.False(t, rep.Decision.Run)
	})
	t.Run("a rewritten log restarts the count of pending outcomes", func(t *testing.T) {
		w, ol, _ := learnEnv(t, 3, &countTrainer{})
		w.GPUBusy = func() bool { return true }
		_, err := w.Tick(ctx)
		require.NoError(t, err)
		_, err = ol.CreateOutcome("kept", "run", models.ClassOK, []uint64{2}, 1)
		require.NoError(t, err)
		_, err = ol.Revert(&models.RollbackPlan{Refs: []uint64{1}})
		require.NoError(t, err)
		rep, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.Equal(t, 1, rep.NewTraces)
		assert.Equal(t, 1, w.load().PendingNew)
	})
	t.Run("without a trainer only the affinity is learned", func(t *testing.T) {
		_, g, refs := globalEnv(t, 4)
		_, err := g.OutcomeLog().Append(models.Outcome{Kind: models.OutcomeRecall, Refs: []uint64{uint64(refs[0]), uint64(refs[3])}, Ground: []uint64{uint64(refs[0])}})
		require.NoError(t, err)
		w, _, _ := learnEnv(t, 1, nil)
		w.Memories = func() []*store.Memory { return []*store.Memory{nil, g} }
		held := 0
		w.Guard = func() func() { held++; return func() { held-- } }
		rep, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Affinity[""].Events)
		assert.Zero(t, rep.NewTraces)
		assert.Zero(t, held, "the turn lock is given back")
		assert.NoFileExists(t, w.statePath())
	})
	t.Run("the training runs outside the turn lock", func(t *testing.T) {
		held, during := 0, -1
		w, _, _ := learnEnv(t, 1, TrainerFunc(func(context.Context, string) error { return nil }))
		w.Guard = func() func() { held++; return func() { held-- } }
		w.Trainer = TrainerFunc(func(context.Context, string) error { during = held; return nil })
		_, err := w.Tick(ctx)
		require.NoError(t, err)
		assert.Zero(t, during)
	})
	t.Run("a pool that cannot be refreshed is reported", func(t *testing.T) {
		w, _, _ := learnEnv(t, 1, &countTrainer{})
		fileAt(t, w.Pool("alice").Dir)
		rep, err := w.Tick(ctx)
		assert.Error(t, err)
		assert.False(t, rep.Trained)
	})
}

func TestLearnWorker_Start(t *testing.T) {
	t.Run("ticks until it is stopped", func(t *testing.T) {
		trained := make(chan string, 1)
		w, _, _ := learnEnv(t, 1, TrainerFunc(func(_ context.Context, user string) error { trained <- user; return nil }))
		stop := w.Start(context.Background(), time.Millisecond)
		defer stop()
		select {
		case user := <-trained:
			assert.Equal(t, "alice", user)
		case <-time.After(20 * time.Second):
			assert.Fail(t, "no tick")
		}
	})
}

func Test_loop(t *testing.T) {
	t.Run("no step runs after stop returned", func(t *testing.T) {
		var n atomic.Int64
		first := make(chan struct{}, 1)
		stop := loop(context.Background(), time.Millisecond, func(context.Context) {
			n.Add(1)
			select {
			case first <- struct{}{}:
			default:
			}
		})
		<-first
		stop()
		got := n.Load()
		time.Sleep(20 * time.Millisecond)
		assert.Equal(t, got, n.Load())
	})
	t.Run("stop cancels the context of a running step", func(t *testing.T) {
		running, seen := make(chan struct{}), make(chan error, 1)
		stop := loop(context.Background(), time.Millisecond, func(ctx context.Context) {
			close(running)
			<-ctx.Done()
			seen <- ctx.Err()
		})
		<-running
		stop()
		assert.ErrorIs(t, <-seen, context.Canceled)
	})
	t.Run("a cancelled parent ends it", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		ran := false
		stop := loop(ctx, time.Hour, func(context.Context) { ran = true })
		stop()
		assert.False(t, ran)
	})
}

func TestLearnWorker_guard(t *testing.T) {
	t.Run("without a guard unlocking is harmless", func(t *testing.T) { assert.NotPanics(t, (&LearnWorker{}).guard()) })
}
