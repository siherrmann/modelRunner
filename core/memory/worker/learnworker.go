package worker

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// learnworker.go (W6, P5b): the idle-time hook of learning. At every tick of the idle worker it
//
//  1. applies the new outcome records of every loaded memory to the affinity (affinity.go; cheap, O(new records), no model),
//  2. refreshes the principal's trace pool (traces.go; O(new records)) and counts the new verified tool outcomes,
//  3. asks the SchedulePolicy whether now is a good moment for a training cycle (idle long enough, enough new verified outcomes, spacing, daily limit,
//     back-off after a failure, GPU slot free) and then starts the job through the Trainer -- in production a separate process, so a crash or a kill never
//     takes the chat down and nothing is promoted before the gate passed.
//
// The bookkeeping is a small json file next to the user's data. Steps 1 and 2 are the "no full scan" part of the loop: their cost is measured per tick
// (TickReport.Took) and does not grow with the size of the log.

// Trainer runs one learning cycle for a user and returns when it finished (the model-bound side: a separate process in production).
type Trainer interface {
	Train(ctx context.Context, user string) error
}

// TrainerFunc is a Trainer as a function.
type TrainerFunc func(ctx context.Context, user string) error

// Train implements Trainer.
func (f TrainerFunc) Train(ctx context.Context, user string) error { return f(ctx, user) }

// LearnState is persisted between ticks.
type LearnState struct {
	ScopeState
	LastReason string `json:"lastReason,omitempty"`
}

// TickReport says what one tick did.
type TickReport struct {
	Affinity   map[string]AffinityReport // by principal ("" = global)
	NewTraces  int
	Decision   Decision
	Trained    bool
	Took       time.Duration
	TrainError error
}

// LearnWorker drives the learning of one user.
type LearnWorker struct {
	User   string
	Policy SchedulePolicy
	Opts   store.LearnOpts
	// Memories returns the memories whose outcome logs are applied (the user's, the global one, the loaded groups'). nil entries are skipped.
	Memories func() []*store.Memory
	// Pool returns the trace pool of the user (nil: no training).
	Pool func(user string) *TracePool
	// StateDir is the user's state directory (the bookkeeping file lives there).
	StateDir func(user string) string
	// LastActive is the time of the last turn.
	LastActive func() time.Time
	// GPUBusy reports whether another heavy process holds the device.
	GPUBusy func() bool
	// Trainer starts the cycle (it is called on the worker goroutine); nil: only the affinity is learned.
	Trainer Trainer
	// Guard (optional) is taken around the part of a tick that changes a structure (the brain hands it the turn lock); the training job runs outside it.
	Guard func() (unlock func())
	// Now is the clock (tests).
	Now func() time.Time

	mu sync.Mutex
}

func (w *LearnWorker) statePath() string {
	return filepath.Join(w.StateDir(w.User), "learn-state.json")
}

func (w *LearnWorker) load() LearnState {
	var s LearnState
	if b, err := os.ReadFile(w.statePath()); err == nil {
		_ = json.Unmarshal(b, &s)
	}
	return s
}

func (w *LearnWorker) save(s LearnState) {
	b, _ := json.Marshal(s)
	_ = os.MkdirAll(filepath.Dir(w.statePath()), 0o750)
	_ = os.WriteFile(w.statePath(), b, 0o600)
}

// Tick runs the three steps once.
func (w *LearnWorker) Tick(ctx context.Context) (TickReport, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	t0 := time.Now()
	now := t0
	if w.Now != nil {
		now = w.Now()
	}
	rep := TickReport{Affinity: map[string]AffinityReport{}}
	var first error
	var pool *TracePool
	unlock := w.guard() // the memories and the pool are the brain's state of the active user: read and changed under the turn lock
	if w.Memories != nil {
		for _, pm := range w.Memories() {
			if pm == nil {
				continue
			}
			r, err := ApplyOutcomes(pm, w.Opts)
			rep.Affinity[pm.PID] = r
			if err != nil && first == nil {
				first = err
			}
		}
	}
	if w.Pool != nil {
		pool = w.Pool(w.User)
	}
	var added int
	var rebuilt bool
	if w.Trainer != nil && pool != nil {
		var err error
		if added, rebuilt, err = pool.Refresh(); err != nil && first == nil {
			first = err
		}
	}
	unlock()
	if w.Trainer == nil || w.Pool == nil {
		rep.Took = time.Since(t0)
		return rep, first
	}
	st := w.load()
	rep.NewTraces = added
	if rebuilt {
		st.PendingNew = 0 // the pool restarted with the surviving log: what was pending was counted on records that are gone
	}
	st.PendingNew += added
	if st.DayStart.IsZero() || now.Sub(st.DayStart) >= 24*time.Hour {
		st.DayStart, st.JobsToday = now, 0
	}
	busy := w.GPUBusy != nil && w.GPUBusy()
	last := now
	if w.LastActive != nil {
		last = w.LastActive()
	}
	rep.Decision = w.Policy.Decide(st.ScopeState, last, now, busy)
	st.LastReason = rep.Decision.Reason
	if !rep.Decision.Run {
		w.save(st)
		rep.Took = time.Since(t0)
		return rep, first
	}
	st.LastJob = now
	st.JobsToday++
	w.save(st)
	rep.Trained = true
	if err := w.Trainer.Train(ctx, w.User); err != nil {
		st.LastFailure = now
		st.LastReason = "job failed: " + err.Error()
		w.save(st)
		rep.TrainError = err
		rep.Took = time.Since(t0)
		return rep, err
	}
	st.PendingNew = 0
	w.save(st)
	rep.Took = time.Since(t0)
	return rep, first
}

// Start runs Tick every interval until stop is called.
func (w *LearnWorker) Start(ctx context.Context, every time.Duration) (stop func()) {
	return loop(ctx, every, func(ctx context.Context) { _, _ = w.Tick(ctx) })
}

// loop calls step every interval until the returned stop function is called.
func loop(ctx context.Context, every time.Duration, step func(context.Context)) (stop func()) {
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				step(ctx)
			}
		}
	}()
	return func() { cancel(); <-done }
}

func (w *LearnWorker) guard() func() {
	if w.Guard == nil {
		return func() {}
	}
	return w.Guard()
}
