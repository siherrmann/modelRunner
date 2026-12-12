package brain

import (
	"context"
	"errors"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// brain_work.go: the wiring of the worker (core/memory/worker) to the Endless: idle-time summaries and compaction, the exchange log
// (golden entries, groundedness), the consolidation schedule, adapters and the rollback entry points. The logic lives in the worker; the brain
// hands it the memories, the generator and the active user.

// ---- idle ----

// idleWorker is the worker over the current memories and settings (the exported knobs of Endless may change between calls).
func (e *Endless) idleWorker() *worker.IdleWorker {
	user := e.user
	return &worker.IdleWorker{Gen: scratchGen{e}, Override: e.SummarizerOverride, FactLines: e.IdleFactLines, User: e.upm, Global: e.mem.Global(),
		Reactivate: func() {
			if user != "" {
				e.turnMu.Lock()
				_ = e.Activate(user)
				e.turnMu.Unlock()
			}
		}}
}

// Idle spends idle time on summaries: up to max new summaries of the global scope (global=true) or of the user's scope, written as
// units of the structure memory and appended to the scope's summary file. It returns how many were written. The active user is
// re-activated afterwards.
func (e *Endless) Idle(ctx context.Context, global bool, max, maxNew int) (int, error) {
	return e.idleWorker().Summarize(ctx, global, max, maxNew)
}

// IdleSummariesPending reports whether the active user's structure or the global one has groups waiting for a summary.
func (e *Endless) IdleSummariesPending() (user, global int) { return e.idleWorker().Pending() }

// StartIdleWorker works in the background whenever nothing has happened for `after`: the outcome log is applied to the affinity and, when a Trainer
// is set, a training cycle is scheduled (learnTick); then three summaries per batch (a turn that arrives waits for the batch being written), the
// active user's groups first, then the global ones; when no summary is pending the runs of the stores are compacted. It returns the stop function.
func (e *Endless) StartIdleWorker(ctx context.Context, after time.Duration) (stop func()) {
	e.lastActive.Store(time.Now().UnixNano())
	var lastLearn time.Time
	return worker.RunWhenIdle(ctx, after, func() time.Time { return time.Unix(0, e.lastActive.Load()) }, func(ctx context.Context) {
		if time.Since(lastLearn) >= learnEvery {
			lastLearn = time.Now()
			_, _ = e.LearnTick(ctx)
		}
		w := e.idleWorker()
		switch u, g := w.Pending(); {
		case u > 0 && e.upm != nil:
			_, _ = w.Summarize(ctx, false, 3, 350)
		case g > 0:
			_, _ = w.Summarize(ctx, true, 3, 350)
		default:
			e.turnMu.Lock()
			_, _ = e.compactor.Tick(e.upm, e.mem.Global())
			e.turnMu.Unlock()
		}
	})
}

// ---- learning from use (P5b) ----

// learnEvery is how often the idle worker looks at the outcome logs.
const learnEvery = 10 * time.Second

// learnMemories are the memories whose outcome logs the learning applies: the active user's, the global one and the groups the request acts as that are
// loaded.
func (e *Endless) learnMemories() []*store.Memory {
	var out []*store.Memory
	if e.upm != nil {
		out = append(out, e.upm)
	}
	out = append(out, e.mem.Global())
	for _, pid := range e.acting {
		if g := e.mem.CachedGroup(pid); g != nil {
			out = append(out, g)
		}
	}
	return out
}

// learnWorker is the worker of the active user (the Trainer and the policy are the exported fields of the Endless).
func (e *Endless) learnWorker() *worker.LearnWorker {
	e.mu.Lock()
	user := e.user
	e.mu.Unlock()
	w := &worker.LearnWorker{User: user, Policy: e.LearnPolicy, Trainer: e.LearnTrainer,
		Memories: e.learnMemories,
		StateDir: e.userDirOf, LastActive: func() time.Time { return time.Unix(0, e.lastActive.Load()) },
		Guard: func() func() { e.turnMu.Lock(); return e.turnMu.Unlock }}
	if w.Policy == (worker.SchedulePolicy{}) {
		w.Policy = worker.DefaultSchedule()
	}
	w.Pool = func(string) *worker.TracePool {
		if e.upm == nil {
			return nil
		}
		dir, err := worker.MonitorDir(e.mgr, store.PersonID(user))
		if err != nil {
			return nil
		}
		return &worker.TracePool{Dir: dir, Log: e.upm.OutcomeLog()}
	}
	return w
}

// LearnTick is one tick of the learning worker for the active user: the new outcome records are applied to the affinity and, when a Trainer is set and
// the schedule says so, a training cycle is started. A no-op while NoLearn is set (the "learning off" control arm) or no user is active.
func (e *Endless) LearnTick(ctx context.Context) (worker.TickReport, error) {
	e.mu.Lock()
	active := e.user != ""
	e.mu.Unlock()
	if e.NoLearn || !active {
		return worker.TickReport{}, nil
	}
	return e.learnWorker().Tick(ctx)
}

// ApplyLearning applies the outcome records written since the last time to the affinity of the loaded memories now (the idle worker does the same on its
// own; evaluations call it between the usage phase and the questions). It never starts a training cycle. Skipped while NoLearn is set.
func (e *Endless) ApplyLearning() (map[string]worker.AffinityReport, error) {
	out := map[string]worker.AffinityReport{}
	if e.NoLearn {
		return out, nil
	}
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	var first error
	for _, pm := range e.learnMemories() {
		r, err := worker.ApplyOutcomes(pm, store.DefaultLearnOpts())
		out[pm.PID] = r
		if err != nil && first == nil {
			first = err
		}
	}
	return out, first
}

// NoteOutcome records a verified tool result of the active user in the outcome log: the task as the user worded it, the call, the verified class
// (models.ClassifyResult derives it from an exit code and the output) and the stored blocks the call was based on. The coder (or any host) calls this
// after it ran and checked the call.
func (e *Endless) NoteOutcome(task, call string, class models.OutcomeClass, refs []uint64) (uint64, error) {
	if e.upm == nil {
		return 0, errors.New("endless memory: no active user")
	}
	return e.view().NoteTool(task, call, class, refs, e.member())
}

// ---- exchange log, adapters ----

// MonitorDir is the directory of a principal's monitor data (golden log, metrics, frozen sets, score cache, anchor).
func (e *Endless) MonitorDir(pid string) (string, error) { return worker.MonitorDir(e.mgr, pid) }

// stackName is the adapter stack the next answer is produced with.
func (e *Endless) stackName() string {
	if e.adSlots == nil {
		return ""
	}
	return e.adSlots.Signature()
}

// member is the writer id of the active request context (0 = none).
func (e *Endless) member() uint32 {
	if c := e.Context(); c != nil {
		return c.Member()
	}
	return 0
}

// MarkLast records an explicit verdict (`/good`, `/bad`) about the last exchange of the active user: in the golden log (replayed by the gate) and as
// a judgement in the outcome log (the newest record before it).
func (e *Endless) MarkLast(v worker.Verdict) error {
	if err := e.exch.Mark(e.ActingUser(), v, e.member()); err != nil {
		return err
	}
	if e.upm != nil {
		switch v {
		case worker.VerdictGood:
			_, _ = e.upm.OutcomeLog().JudgeOutcome(0, 1, e.member())
		case worker.VerdictBad:
			_, _ = e.upm.OutcomeLog().JudgeOutcome(0, -1, e.member())
		}
	}
	return nil
}

// AttachAdapters gives the Brain its adapter slots and registry. The slots were created on a runner loaded with an adapter branch.
func (e *Endless) AttachAdapters(slots *llm.AdapterSlots, reg *worker.AdapterRegistry) {
	e.adSlots, e.adReg = slots, reg
	if reg != nil && reg.PrincipalRoot == nil {
		reg.PrincipalRoot = worker.PrincipalAdapterRegistry(reg.Root, e.mgr).PrincipalRoot
	}
}

// actingPrincipals returns the principals the active request acts as that the user may read right now, most general first
// (groups in the given order, the personal principal last).
func (e *Endless) actingPrincipals() []string {
	e.mu.Lock()
	user, c := e.user, e.uctx
	acting := append([]string(nil), e.acting...)
	e.mu.Unlock()
	if c == nil || user == "" {
		return nil
	}
	var out []string
	for _, pid := range acting {
		if _, err := c.ScopeOf(pid); err == nil {
			out = append(out, pid)
		}
	}
	return append(out, store.PersonID(user))
}

// applyPrincipalAdapters makes the device hold exactly the adapters of the acting principals (plus the global roles as configured).
func (e *Endless) applyPrincipalAdapters() error {
	if e.adSlots == nil || e.adReg == nil {
		return nil
	}
	return worker.PrincipalAdapters{Slots: poolSlots{e.adSlots}, Reg: e.adReg}.Apply(e.actingPrincipals())
}

// ---- rollback ----

// initRollback registers the rollback stages and finishes rollbacks a crash interrupted.
func (e *Endless) initRollback() error {
	worker.InstallRollbackStages(e.Cfg.Dir, e.mgr, e.adReg, e.invalidatePrincipal)
	_, err := e.mgr.ResumeRollback()
	return err
}

// invalidatePrincipal drops the in-memory state derived from a principal's store (called after a rollback): structure side, draft tenant,
// and -- for the active user -- the loaded stream, which is read again from the (truncated) files at the next activation.
func (e *Endless) invalidatePrincipal(pid string) {
	e.mem.DropGroup(pid)
	if k, name, err := store.SplitPrincipal(pid); err == nil && k == models.KindPerson {
		e.mu.Lock()
		e.mem.DropPerson(name)
		if e.user == name {
			e.user, e.uctx, e.acting = "", nil, nil
			e.stm.Reset()
		}
		e.mu.Unlock()
		e.dr.Forget(name)
	}
	e.exch.Reset()
}

// CreateRollback rolls a principal back. See models.RollbackSpec for the selectors.
func (e *Endless) CreateRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	if err := e.initRollback(); err != nil {
		return nil, err
	}
	return e.mgr.CreateRollback(actor, spec)
}

// PlanRollback is the dry run.
func (e *Endless) PlanRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	return e.mgr.PlanRollback(actor, spec)
}

// CreateRollback on the offline admin (no model needed).
func (a *EndlessAdmin) CreateRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	worker.InstallRollbackStages(a.dir, a.mgr, nil, nil)
	return a.mgr.CreateRollback(actor, spec)
}

// PlanRollback on the offline admin.
func (a *EndlessAdmin) PlanRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	return a.mgr.PlanRollback(actor, spec)
}

// ResumeRollback finishes interrupted rollbacks of the directory.
func (a *EndlessAdmin) ResumeRollback() ([]string, error) {
	worker.InstallRollbackStages(a.dir, a.mgr, nil, nil)
	return a.mgr.ResumeRollback()
}
