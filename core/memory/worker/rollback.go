package worker

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// rollback.go: the orchestration of a principal rollback above the store. The content stage, the plan and the write-ahead record live in
// store (store/rollback.go); the stages below are installed on the manager (InstallRollbackStages) and live above it.
// They are idempotent and need no model.
//
//	derived   (since W2.6 store Maintenance.Revert, memory_revert.go) stream log / turns / block refs / outcomes of a personal stream, summaries and
//	          learned edges of the principal and of the retracted promoted copies, titles of a group; the onDone hook drops the draft index and
//	          structure caches of a running Brain
//	adapters  adapter versions trained from removed data are invalidated, the active version returns to the newest valid one
//	logs      golden log and feedback entries, metric records, frozen reference sets and score caches built from removed data

var adaptersListAll = adapter.ListOptions{}

// stageRunner carries what the stages need.
type stageRunner struct {
	dir    string // memory graph directory
	mgr    *store.Manager
	ms     *store.Memories // registry-level handle of the store: the derived stage is Maintenance.Revert
	reg    *AdapterRegistry
	onDone func(pid string) // called by a running Brain to drop its caches of the principal (optional)
}

// RollbackStages returns the Brain's rollback stages for a memory graph directory. reg may be nil (no adapters to restore).
func RollbackStages(dir string, mgr *store.Manager, reg *AdapterRegistry, onDone func(pid string)) []models.RollbackStage {
	b := &stageRunner{dir: dir, mgr: mgr, ms: store.NewMemories(mgr, dir, nil), reg: reg, onDone: onDone}
	return []models.RollbackStage{
		{Name: "derived", Run: b.derived},
		{Name: "adapters", Run: b.adapters},
		{Name: "logs", Run: b.logs},
	}
}

// InstallRollbackStages registers the stages on the manager of dir. reg nil = the principal adapter registry under dir/adapters (the principals'
// adapters live in their state directories and are restored by the adapters stage). Rollbacks a crash interrupted are finished by
// mgr.ResumeRollback (the caller decides when).
func InstallRollbackStages(dir string, mgr *store.Manager, reg *AdapterRegistry, onDone func(pid string)) {
	if reg == nil {
		reg = PrincipalAdapterRegistry(filepath.Join(dir, "adapters"), mgr)
	}
	mgr.SetRollbackStages(RollbackStages(dir, mgr, reg, onDone)...)
}

func (b *stageRunner) derived(p *models.RollbackPlan) error {
	return b.ms.Maintenance().Revert(p, b.onDone)
}

// ---- adapters ----

// adapterValid reports whether an adapter version survives the plan: it was trained from data at or before the cut epoch, and (contributor
// mode) not from the contributor's data after the since time.
func adapterValid(m adapter.Manifest, p *models.RollbackPlan) bool {
	if p.HasCut {
		return m.Epoch <= p.CutSeq
	}
	if p.Member != 0 {
		for _, c := range m.Contributors {
			if c == p.Member && (p.SinceMs == 0 || m.Created.UnixMilli() >= p.SinceMs) {
				return false
			}
		}
	}
	return true
}

func (b *stageRunner) adapters(p *models.RollbackPlan) error {
	if b.reg == nil {
		return nil
	}
	role := adapter.PrincipalRole(p.PID)
	st, err := b.reg.Store(role)
	if err != nil {
		return nil
	}
	all, err := st.List(adaptersListAll)
	if err != nil || len(all) == 0 {
		return nil
	}
	invalid := map[string]bool{}
	for _, c := range all {
		m, err := b.reg.Manifest(role, c.ID)
		if err != nil { // nothing says what it was trained from, so it must not stay active
			invalid[c.ID] = true
			continue
		}
		if !adapterValid(m, p) {
			invalid[c.ID] = true
			if m.Status != adapter.StatusRejected {
				_ = b.reg.SetStatus(role, c.ID, adapter.StatusRolledBack, fmt.Sprintf("invalidated by rollback %s: trained from removed data (%s)", p.ID, p.Spec.Reason), nil)
			}
		}
	}
	act, ok := st.Active()
	if ok && invalid[act.ID] {
		// the newest valid, non-rejected ancestor becomes active again; none -> the principal runs without an adapter
		anc, _ := st.Ancestors(act.ID)
		restored := ""
		for _, a := range anc {
			if invalid[a.ID] {
				continue
			}
			if m, e := b.reg.Manifest(role, a.ID); e == nil && m.Status != adapter.StatusRejected {
				restored = a.ID
				break
			}
		}
		reason := fmt.Sprintf("rollback %s: %s", p.ID, p.Spec.Reason)
		if restored != "" {
			if err := st.Activate(restored, reason); err != nil {
				return err
			}
			_ = b.reg.SetStatus(role, restored, adapter.StatusPromoted, reason, nil)
		} else if err := st.Deactivate(reason); err != nil {
			return err
		}
	}
	// the monitor anchor (first approved version) must be a surviving version
	if ms, err := OpenMonitorStore(b.monitorDir(p.PID)); err == nil {
		if a := ms.GetAnchor(); a != nil && invalid[a.Version] {
			_ = ms.ClearAnchor()
			if cur, ok := st.Active(); ok {
				_ = ms.SetAnchor(Anchor{Version: cur.ID})
			}
		}
	}
	return nil
}

// ---- logs ----

func (b *stageRunner) monitorDir(pid string) string {
	d, _ := b.mgr.PrincipalDir(pid)
	return filepath.Join(d, "monitor")
}

func (b *stageRunner) logs(p *models.RollbackPlan) error {
	dir := b.monitorDir(p.PID)
	if _, err := os.Stat(dir); err != nil {
		return nil
	}
	l, err := OpenGoldenLog(dir)
	if err != nil {
		return err
	}
	if _, err := l.Remove(func(e GoldenEntry) bool {
		if p.HasCut {
			return e.Epoch > p.CutSeq
		}
		return e.Member == p.Member && e.T >= p.SinceMs
	}); err != nil {
		return err
	}
	ms, err := OpenMonitorStore(dir)
	if err != nil {
		return err
	}
	if _, err := DropTaskSetsWith(dir, p.RemovedSet()); err != nil { // a task set built on a removed block must not outlive it
		return err
	}
	if p.HasCut {
		if _, err := ms.DropRecordsAfter(p.CutSeq); err != nil {
			return err
		}
		if _, err := DropTaskSetsAfter(dir, p.CutSeq); err != nil {
			return err
		}
		if _, err := DropFrozenAfter(dir, p.CutSeq); err != nil {
			return err
		}
	} else {
		// a frozen reference set that contains a removed unit must not outlive it
		removed := p.RemovedSet()
		for _, id := range FrozenIDs(dir) {
			f, err := LoadFrozen(dir, id)
			if err != nil {
				continue
			}
			for u := range f.UnitSet() {
				if removed[models.Ref(u)] {
					_, _ = DropFrozenWith(dir, id)
					break
				}
			}
		}
	}
	_ = os.Remove(lastTrainPath(dir)) // the replay examples may contain removed units: the next cycle starts its replay fresh
	keep := map[string]bool{}
	for _, id := range FrozenIDs(dir) {
		keep[id] = true
	}
	ms.DropScoresExcept(keep)
	return nil
}
