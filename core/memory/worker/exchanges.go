package worker

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// exchanges.go: the real-data bookkeeping of the Brain: what it presented with every question, the golden log of exchanges the user accepted
// or rejected (`/good`, `/bad`, implicit signals), the groundedness of answers, and the replay of the golden log with another adapter stack.
// Everything is stored per principal in its state directory (PrincipalDir/monitor).
//
// Privacy rule: an exchange is logged for the PERSONAL principal of the user always (it is the user's own conversation), and for a group
// only when it was shared into that group (ShareTo / Share). The excerpts logged for a group are restricted to what the group's readers
// may read: global content and the group's own units, never the user's personal or another group's excerpts.

// exchange is the last non-ephemeral turn, waiting for a verdict.
type exchange struct {
	Q, A    string
	Notes   []models.Note
	Stack   string
	User    string
	ShareTo []string
	Marked  bool
	T       time.Time
}

// ExchangeLog remembers the last exchange of the running Brain and writes the golden entries and groundedness records of the principals.
type ExchangeLog struct {
	Mgr *store.Manager

	mu   sync.Mutex
	last *exchange
}

// MonitorDir is the directory of a principal's monitor data (golden log, metrics, frozen sets, score cache, anchor).
func MonitorDir(mgr *store.Manager, pid string) (string, error) {
	d, err := mgr.PrincipalDir(store.NormPrincipal(pid))
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "monitor"), nil
}

// Remember stores the finished turn of user for a later verdict (stack = the adapter stack the answer was produced with).
func (l *ExchangeLog) Remember(user, q, a, stack string, notes []models.Note, shareTo []string) {
	l.mu.Lock()
	l.last = &exchange{Q: q, A: a, Notes: append([]models.Note(nil), notes...), Stack: stack, User: user, ShareTo: shareTo, T: time.Now()}
	l.mu.Unlock()
}

// Reset forgets the remembered exchange (after a rollback).
func (l *ExchangeLog) Reset() {
	l.mu.Lock()
	l.last = nil
	l.mu.Unlock()
}

// ResolveImplicit turns the next message of user into a weak verdict about the previous exchange (no explicit verdict was given); member is
// the writer id of the user's request context.
func (l *ExchangeLog) ResolveImplicit(user, next string, member uint32) {
	l.mu.Lock()
	ex := l.last
	l.last = nil
	l.mu.Unlock()
	if ex == nil || ex.Marked || ex.User != user {
		return
	}
	if v, ok := ImplicitVerdict(ex.Q, next); ok {
		_ = l.log(ex, v, member)
	}
}

// Mark records an explicit verdict (`/good`, `/bad`) about the last exchange of user.
func (l *ExchangeLog) Mark(user string, v Verdict, member uint32) error {
	l.mu.Lock()
	ex := l.last
	own := ex != nil && ex.User == user
	if own {
		ex.Marked = true
	}
	l.mu.Unlock()
	if !own {
		return fmt.Errorf("endless memory: no exchange to rate")
	}
	return l.log(ex, v, member)
}

// log writes the golden entry of the personal principal and of every group the exchange was shared into.
func (l *ExchangeLog) log(ex *exchange, v Verdict, member uint32) error {
	targets := append([]string{store.PersonID(ex.User)}, ex.ShareTo...)
	var first error
	for _, t := range targets {
		pid := store.NormPrincipal(t)
		sc, err := l.Mgr.PrincipalScope(pid)
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		var notes, roles []string
		var vals []float64
		for _, n := range ex.Notes {
			if pid == store.PersonID(ex.User) || n.Principal == "" || n.Principal == pid {
				notes, roles, vals = append(notes, n.Text), append(roles, n.Role), append(vals, n.Value)
			}
		}
		dir, err := MonitorDir(l.Mgr, pid)
		if err != nil {
			return err
		}
		gl, err := OpenGoldenLog(dir)
		if err != nil {
			return err
		}
		if _, err := gl.Append(GoldenEntry{Member: member, Epoch: sc.WriteEpoch(), Q: ex.Q, A: ex.A, Excerpts: notes, ExRole: roles, ExValue: vals, Verdict: v, Stack: ex.Stack}); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// RecordGroundedness logs the groundedness of an answer against the excerpts that were presented with it (personal principal only).
func (l *ExchangeLog) RecordGroundedness(user, answer, stack string, notes []models.Note) {
	if len(notes) == 0 || user == "" {
		return
	}
	var texts []string
	for _, n := range notes {
		texts = append(texts, n.Text)
	}
	g := CheckAnswer(answer, texts, nil)
	dir, err := MonitorDir(l.Mgr, store.PersonID(user))
	if err != nil {
		return
	}
	ms, err := OpenMonitorStore(dir)
	if err != nil {
		return
	}
	ep := uint64(0)
	if sc, err := l.Mgr.PrincipalScope(store.PersonID(user)); err == nil {
		ep = sc.WriteEpoch()
	}
	_ = ms.Append(MetricRecord{Kind: "ground", Epoch: ep, Version: stack,
		Metrics: map[string]float64{"claims": float64(g.N), "supported": float64(g.Supported)}})
}

// PrincipalUnits returns the live units of a principal as monitor units (decoded text, writer, epoch, the writer's training flag).
// Units written before provenance existed count as epoch 0, trainable.
func PrincipalUnits(mgr *store.Manager, pid string, decode func([]int32) (string, error)) ([]PrincipalUnit, error) {
	pid = store.NormPrincipal(pid)
	sc, err := mgr.PrincipalScope(pid)
	if err != nil {
		return nil, err
	}
	us, err := sc.LiveUnits()
	if err != nil {
		return nil, err
	}
	train := map[uint32]bool{}
	var out []PrincipalUnit
	for _, u := range us {
		b, err := sc.ReadBlock(u.Ref)
		if err != nil {
			continue
		}
		txt, err := decode(b.Tokens)
		if err != nil {
			continue
		}
		tr, ok := train[u.Member]
		if !ok {
			if u.Member == 0 {
				tr = true
			} else {
				tr = mgr.MayTrain(mgr.MemberName(u.Member), pid)
			}
			train[u.Member] = tr
		}
		out = append(out, PrincipalUnit{Ref: uint64(u.Ref), Epoch: u.Seq, Member: u.Member, Text: txt, Train: tr})
	}
	return out, nil
}

// Replayer answers a question under given presented excerpts with whatever adapter stack the runner currently holds: no history, no
// retrieval, greedy. The model-bound side (implemented by the brain).
type Replayer interface {
	Replay(ctx context.Context, excerpts []string, question string) (string, error)
}
