package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// rollback.go: reliable, crash-safe rollback of a principal ("if a user gets hacked we can roll the state back").
//
// What is removed is decided from the provenance log (provenance.go): every unit has a creating write (member, write epoch, time) and
// dedup re-writes. A rollback selects writes by an epoch/time cut ("everything after N") or by a contributor ("everything member X wrote
// since T"). A unit goes iff EVERY write of its current lifetime is selected: content that another member wrote again afterwards stays
// (and is then attributed to that member's write), exactly as in a store that never received the selected writes.
//
// Crash safety: the plan (the exact list of units) is written to a write-ahead record (pstate/<tag>/rollback.wal.json) before anything
// changes. Execution is a fixed sequence of idempotent stages -- "content" (exact deletion, compaction, null-sample rebuild) and the
// stages registered by the layers above (derived indexes, adapters, logs) -- each marked done in the record. An interrupted rollback is
// finished by ResumeRollback; an audit entry (who, when, why, what) is kept in the audit log and in rollbacks.jsonl.

type life struct {
	events []models.ProvRec
	live   bool
}

// LiveUnits returns the provenance of every live unit by epoch (units written before provenance existed have epoch 0 and no member).
func (sc *Scope) LiveUnits() ([]models.UnitProv, error) {
	lives, _, err := sc.replayProv()
	if err != nil {
		return nil, err
	}
	live := map[models.Ref]bool{}
	for _, r := range sc.allRefs() {
		live[r] = true
	}
	var out []models.UnitProv
	for ref := range live {
		l := lives[ref]
		if l == nil || !l.live || len(l.events) == 0 { // written before provenance existed: epoch 0, no member
			out = append(out, models.UnitProv{Ref: ref})
			continue
		}
		c := l.events[0]
		out = append(out, models.UnitProv{Ref: ref, Seq: c.Seq, Member: c.Member, TimeMs: c.TimeMs, Writes: len(l.events)})
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Seq < out[j].Seq || out[i].Seq == out[j].Seq && out[i].Ref < out[j].Ref
	})
	return out, nil
}

type markRec struct {
	seq uint64
	pos uint64
	t   int64
}

func (sc *Scope) replayProv() (map[models.Ref]*life, []markRec, error) {
	lives := map[models.Ref]*life{}
	var marks []markRec
	err := sc.Provenance(func(p models.ProvRec) bool {
		switch p.Kind {
		case models.ProvNew:
			lives[p.Ref] = &life{events: []models.ProvRec{p}, live: true}
		case models.ProvDup:
			if l := lives[p.Ref]; l != nil && l.live {
				l.events = append(l.events, p)
			}
		case models.ProvDel:
			if l := lives[p.Ref]; l != nil {
				l.live = false
			}
		case models.ProvMark:
			marks = append(marks, markRec{p.Seq, uint64(p.Ref), p.TimeMs})
		}
		return true
	})
	return lives, marks, err
}

func newRollbackID(pid string) string {
	h := sha256.Sum256([]byte(fmt.Sprintf("%s:%d", pid, time.Now().UnixNano())))
	return hex.EncodeToString(h[:6])
}

// PlanRollback resolves a spec into the exact list of units to remove (the dry run). The actor must administer the principal.
func (m *Manager) PlanRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	pid := NormPrincipal(spec.Principal)
	if _, _, err := SplitPrincipal(pid); err != nil {
		return nil, err
	}
	if !m.mayManage(actor, pid) {
		return nil, models.ErrDenied
	}
	sc, err := m.principalScope(pid, false)
	if err != nil {
		return nil, err
	}
	spec.Principal = pid
	n := 0
	if spec.HasEpoch {
		n++
	}
	if !spec.ToTime.IsZero() {
		n++
	}
	if spec.Contributor != "" {
		n++
	}
	if n != 1 {
		return nil, fmt.Errorf("scope: rollback needs exactly one of --to-epoch, --to-time, --contributor")
	}
	p := &models.RollbackPlan{ID: newRollbackID(pid), Spec: spec, Actor: actor.ActorName(), Created: time.Now().UnixMilli(), PID: pid, ByMember: map[string]int{}}
	_, marks, err := sc.replayProv()
	if err != nil {
		return nil, err
	}
	lives, _, _ := sc.replayProv()
	switch {
	case spec.HasEpoch:
		p.HasCut, p.CutSeq = true, spec.ToEpoch
	case !spec.ToTime.IsZero():
		cut, err := sc.WriteEpochAt(spec.ToTime)
		if err != nil {
			return nil, err
		}
		p.HasCut, p.CutSeq = true, cut
	default:
		id := m.MemberID(spec.Contributor)
		if id == 0 {
			return nil, fmt.Errorf("scope: unknown contributor %q", spec.Contributor)
		}
		if k, name, _ := SplitPrincipal(pid); k == models.KindPerson { // a person's own stream is linear: "everything the person wrote since T" is a time cut
			if name != spec.Contributor {
				return nil, fmt.Errorf("scope: only %s writes into %s", name, pid)
			}
			cut := uint64(0)
			if !spec.Since.IsZero() {
				cut, err = sc.WriteEpochAt(spec.Since.Add(-time.Millisecond))
				if err != nil {
					return nil, err
				}
			}
			p.HasCut, p.CutSeq = true, cut
		} else {
			p.Member, p.SinceMs = id, 0
			if !spec.Since.IsZero() {
				p.SinceMs = spec.Since.UnixMilli()
			}
		}
	}
	if p.HasCut {
		for _, mk := range marks {
			if mk.seq <= p.CutSeq {
				p.CutPos = mk.pos
			}
		}
		_ = sc.Provenance(func(r models.ProvRec) bool {
			if r.Seq <= p.CutSeq && r.TimeMs > p.CutTimeMs {
				p.CutTimeMs = r.TimeMs
			}
			return true
		})
	}
	selected := func(ev models.ProvRec) bool {
		if p.HasCut {
			return ev.Seq > p.CutSeq
		}
		return ev.Member == p.Member && ev.TimeMs >= p.SinceMs
	}
	live := map[models.Ref]bool{}
	for _, r := range sc.allRefs() {
		live[r] = true
	}
	var refs []models.Ref
	for ref, l := range lives {
		if !l.live || !live[ref] || len(l.events) == 0 {
			continue
		}
		all := true
		var kept []models.ProvRec
		for _, ev := range l.events {
			if !selected(ev) {
				all = false
				kept = append(kept, ev)
			}
		}
		if !all && len(kept) < len(l.events) { // some writes go, the unit stays: its history must start with a kept write
			ru := models.ReattrUnit{Ref: uint64(ref)}
			for i, ev := range kept {
				k := uint8(models.ProvDup)
				if i == 0 {
					k = uint8(models.ProvNew)
				}
				ru.Events = append(ru.Events, models.ReattrEvent{Kind: k, Member: ev.Member, Seq: ev.Seq, TimeMs: ev.TimeMs})
			}
			p.Reattr = append(p.Reattr, ru)
		}
		if all {
			refs = append(refs, ref)
			name := m.MemberName(l.events[0].Member)
			if name == "" {
				name = "(system)"
			}
			p.ByMember[name]++
		}
	}
	sort.Slice(refs, func(i, j int) bool { return refs[i] < refs[j] })
	for _, r := range refs {
		p.Refs = append(p.Refs, uint64(r))
	}
	p.Blocks = len(refs)
	p.Tokens = sc.tokensOf(refs)
	return p, nil
}

// tokensOf sums the token counts of the given live refs.
func (sc *Scope) tokensOf(refs []models.Ref) int64 {
	var total int64
	for _, n := range sc.tokenCounts(refs) {
		total += n
	}
	return total
}

// removeRefs is the content stage: exact deletion (idempotent: a tombstone batch), then the merge of the runs so the bytes leave the disk.
func (sc *Scope) removeRefs(refs []models.Ref) (int, error) {
	ids := make([]models.BlockID, 0, len(refs))
	for _, r := range refs {
		if r.Scope() != sc.num {
			return 0, models.ErrDenied
		}
		ids = append(ids, r.Block())
	}
	n, err := sc.forget(ids)
	if err != nil {
		return n, err
	}
	if _, err := sc.cs.compact(); err != nil {
		return n, err
	}
	return n, nil
}

// ---- execution, journal ----

var rbMu sync.Mutex

func (m *Manager) walPath(pid string) (string, error) {
	d, err := m.PrincipalDir(pid)
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "rollback.wal.json"), nil
}

func (m *Manager) saveWAL(p *models.RollbackPlan) error {
	path, err := m.walPath(p.PID)
	if err != nil {
		return err
	}
	b, err := json.Marshal(p)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	if err == nil {
		err = f.Sync()
	}
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// SetRollbackStages registers the stages of the layers above the store, run in order after the content stage. Register them before
// CreateRollback / ResumeRollback.
func (m *Manager) SetRollbackStages(stages ...models.RollbackStage) {
	m.mu.Lock()
	m.rbStages = append([]models.RollbackStage(nil), stages...)
	m.mu.Unlock()
}

// RollbackHook is the fault injection of the crash tests (nil in production): called after each stage is recorded as done; returning an error aborts the rollback exactly like
// a crash would (the write-ahead record stays on disk).
var RollbackHook func(stage string) error

// CreateRollback plans and executes a rollback. The system admin, the group admin (or the person, for a personal principal) may call it.
func (m *Manager) CreateRollback(actor models.Principal, spec models.RollbackSpec) (*models.RollbackPlan, error) {
	p, err := m.PlanRollback(actor, spec)
	if err != nil {
		return nil, err
	}
	return p, m.ExecuteRollback(p)
}

// ExecuteRollback runs (or continues) the plan.
func (m *Manager) ExecuteRollback(p *models.RollbackPlan) error {
	rbMu.Lock()
	defer rbMu.Unlock()
	sc, err := m.principalScope(p.PID, false)
	if err != nil {
		return err
	}
	sc.rb.Lock() // writers wait; readers continue
	defer sc.rb.Unlock()
	if p.Stage == "" {
		for _, r := range p.Refs {
			if b, err := sc.ReadBlock(models.Ref(r)); err == nil {
				p.TokenHashes = append(p.TokenHashes, tokenHash(b.Tokens))
			}
		}
		p.Stage = "planned"
		if err := m.saveWAL(p); err != nil {
			return err
		}
		m.Audit(p.Actor, "rollback-begin", p.PID, fmt.Sprintf("id %s: %d units (%d tokens) by %v, reason %q", p.ID, p.Blocks, p.Tokens, p.ByMember, p.Spec.Reason))
	}
	if RollbackHook != nil {
		if err := RollbackHook("planned"); err != nil {
			return err
		}
	}
	step := func(name string, run func() error) error {
		if p.Done(name) {
			return nil
		}
		if err := run(); err != nil {
			return fmt.Errorf("rollback %s stage %s: %w", p.ID, name, err)
		}
		p.StageDone = append(p.StageDone, name)
		p.Stage = name
		if err := m.saveWAL(p); err != nil {
			return err
		}
		if RollbackHook != nil {
			if err := RollbackHook(name); err != nil {
				return err
			}
		}
		return nil
	}
	refs := make([]models.Ref, len(p.Refs))
	for i, r := range p.Refs {
		refs[i] = models.Ref(r)
	}
	if err := step("content", func() error { _, err := sc.removeRefs(refs); return err }); err != nil {
		return err
	}
	if err := step("attribution", func() error {
		return sc.reattribute(p.Reattr)
	}); err != nil {
		return err
	}
	if err := step("promoted", func() error { return m.retractPromotedFrom(sc, p) }); err != nil {
		return err
	}
	m.mu.Lock()
	stages := append([]models.RollbackStage(nil), m.rbStages...)
	m.mu.Unlock()
	for _, st := range stages {
		st := st
		if err := step(st.Name, func() error { return st.Run(p) }); err != nil {
			return err
		}
	}
	p.Finished = time.Now().UnixMilli()
	p.Stage = "done"
	if err := m.saveWAL(p); err != nil {
		return err
	}
	m.Audit(p.Actor, "rollback", p.PID, fmt.Sprintf("id %s: removed %d units (%d tokens), cut epoch %d, resumed %d times, reason %q", p.ID, p.Blocks, p.Tokens, p.CutSeq, p.Resumed, p.Spec.Reason))
	return m.finishWAL(p)
}

// finishWAL appends the finished plan to rollbacks.jsonl and removes the write-ahead record.
func (m *Manager) finishWAL(p *models.RollbackPlan) error {
	d, err := m.PrincipalDir(p.PID)
	if err != nil {
		return err
	}
	cp := *p
	cp.Refs = nil // the history keeps the counts, not the unit list
	b, _ := json.Marshal(cp)
	f, err := os.OpenFile(filepath.Join(d, "rollbacks.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	path, _ := m.walPath(p.PID)
	return os.Remove(path)
}

// ListRollback returns the finished rollbacks of a principal (oldest first).
func (m *Manager) ListRollback(pid string) ([]models.RollbackPlan, error) {
	d, err := m.PrincipalDir(pid)
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(filepath.Join(d, "rollbacks.jsonl")) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []models.RollbackPlan
	for _, ln := range splitLines(b) {
		var p models.RollbackPlan
		if json.Unmarshal(ln, &p) == nil {
			out = append(out, p)
		}
	}
	return out, nil
}

func splitLines(b []byte) [][]byte {
	var out [][]byte
	start := 0
	for i, c := range b {
		if c == '\n' {
			if i > start {
				out = append(out, b[start:i])
			}
			start = i + 1
		}
	}
	if start < len(b) {
		out = append(out, b[start:])
	}
	return out
}

// PendingRollbacks lists the principals with an unfinished rollback (a crash interrupted it).
func (m *Manager) PendingRollbacks() []string {
	m.mu.Lock()
	var pids []string
	for id := range m.pf.Principals {
		pids = append(pids, id)
	}
	m.mu.Unlock()
	sort.Strings(pids)
	var out []string
	for _, pid := range pids {
		d := filepath.Join(m.root, "pstate", principalTag(pid), "rollback.wal.json")
		if _, err := os.Stat(d); err == nil {
			out = append(out, pid)
		}
	}
	return out
}

// ResumeRollback finishes every interrupted rollback (register the stages first). It returns the principals it completed.
func (m *Manager) ResumeRollback() ([]string, error) {
	var done []string
	for _, pid := range m.PendingRollbacks() {
		path, _ := m.walPath(pid)
		b, err := os.ReadFile(path) // #nosec G304 -- a file of the memory directory the caller opened
		if err != nil {
			continue
		}
		var p models.RollbackPlan
		if err := json.Unmarshal(b, &p); err != nil {
			return done, fmt.Errorf("scope: rollback journal of %s: %w", pid, err)
		}
		p.Resumed++
		if err := m.ExecuteRollback(&p); err != nil {
			return done, err
		}
		done = append(done, pid)
	}
	return done, nil
}

// retractPromotedFrom removes copies that were promoted (global scope or other groups) from units the rollback removed: same tokens,
// source "promoted/<tag of the rolled-back principal>". The removed units' tokens are read from the plan's record (the units are
// gone from the store by now, so the plan keeps their token hashes).
func (m *Manager) retractPromotedFrom(sc *Scope, p *models.RollbackPlan) error {
	if len(p.TokenHashes) == 0 {
		return nil
	}
	want := map[string]bool{}
	for _, h := range p.TokenHashes {
		want[h] = true
	}
	src := "promoted/" + principalTag(p.PID)
	var targets []*Scope
	targets = append(targets, m.global)
	m.mu.Lock()
	var groups []string
	for id, pi := range m.pf.Principals {
		if pi.Kind == models.KindGroup && id != p.PID {
			groups = append(groups, id)
		}
	}
	m.mu.Unlock()
	sort.Strings(groups)
	for _, g := range groups {
		if gs, err := m.principalScope(g, false); err == nil {
			targets = append(targets, gs)
		}
	}
	total := 0
	for _, t := range targets {
		ids, err := t.sourceIDs(src, -1)
		if err != nil {
			return err
		}
		var kill []models.Ref
		for _, id := range ids {
			ref := t.cs.ref(id)
			b, err := t.ReadBlock(ref)
			if err != nil {
				continue
			}
			if want[tokenHash(b.Tokens)] {
				kill = append(kill, ref)
			}
		}
		if len(kill) > 0 {
			if _, err := t.ForgetRefs(kill); err != nil {
				return err
			}
			total += len(kill)
			for _, k := range kill {
				p.PromotedRefs = append(p.PromotedRefs, uint64(k))
			}
		}
	}
	p.Promoted += total
	return nil
}

func tokenHash(t []int32) string {
	h := sha256.New()
	var b [4]byte
	for _, x := range t {
		b[0], b[1], b[2], b[3] = intconv.Wrap[byte](x), intconv.Wrap[byte](x>>8), intconv.Wrap[byte](x>>16), intconv.Wrap[byte](x>>24)
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil)[:12])
}

// reattribute records the kept writes of units whose creating write a rollback removed: the records keep their ORIGINAL epoch and time (the epoch
// counter is not advanced for them; they sit behind the newest records of the history).
func (sc *Scope) reattribute(units []models.ReattrUnit) error {
	var recs []models.ProvRec
	for _, ru := range units {
		for _, ev := range ru.Events {
			recs = append(recs, models.ProvRec{Kind: models.ProvKind(ev.Kind), Member: ev.Member, Seq: ev.Seq, Ref: models.Ref(ru.Ref), TimeMs: ev.TimeMs})
		}
	}
	if len(recs) == 0 {
		return nil
	}
	cb, err := sc.cs.begin(streamSource, 0)
	if err != nil {
		return err
	}
	cb.raws = recs
	_, err = cb.commit()
	return err
}
