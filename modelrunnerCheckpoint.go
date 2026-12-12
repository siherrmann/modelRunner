package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/model"
)

// The parameters of a learning cycle the checkpoint does not carry.
const (
	// cycleMaxUnits is how many real units of the principal one training run
	// takes at most, newest first.
	cycleMaxUnits = 400
	// cycleMinN is how many items a task term needs before it can show
	// anything; with fewer the current version stays.
	cycleMinN = 100
)

// CreateCheckpoint runs one learning cycle of c.Principal on the checkpoint
// of the loaded completion model c.Model. It learns only from the
// principal's real data (verified tool traces of the outcome log, accepted
// exchanges, the principal's own units), trains a candidate adapter version
// (continuing from the active one) and measures it with the real-data
// monitors; the candidate is promoted only when every guard holds and a task
// got significantly better. Status says what became of it: promoted,
// rejected, or kept (too little data: the current version stays). c.Tools
// are coder .tool files whose grammar the tool tasks are checked against.
func (mr *ModelRunner) CreateCheckpoint(ctx context.Context, c *model.Checkpoint) (*model.Checkpoint, error) {
	if err := model.Validate(c, model.TAG_CREATE); err != nil {
		return nil, err
	}
	toolPrompt, valid, err := toolGrammar(c.Tools)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", model.ErrInvalid, err)
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	runner, path, done, err := mr.languageModel(ctx, c.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	mgr, release, err := m.hold()
	if err != nil {
		return nil, err
	}
	defer release()
	p, err := m.monitor(mgr, c.Principal)
	if err != nil {
		return nil, memoryError(fmt.Errorf("create checkpoint of %q: %w", c.Principal, err))
	}
	mi, err := brain.OpenModelInfo(path)
	if err != nil {
		return nil, fmt.Errorf("create checkpoint of %q: %w", c.Principal, err)
	}
	meas, err := mr.measurer(p, path)
	if err != nil {
		return nil, fmt.Errorf("create checkpoint of %q: %w", c.Principal, err)
	}
	defer meas.Close()
	cy := &worker.Cycle{PID: p.pid, Mgr: mgr, Mem: p.pm, Reg: p.reg, Dir: p.mdir, Decode: runner.Tokenizer.Decode, Meas: meas,
		Fit: &brain.Fitter{Info: mi, Platform: mr.o.Platform, Reg: p.reg, PID: p.pid, Work: filepath.Join(p.mdir, "work", "train"),
			Rank: c.Rank, Epochs: c.Epochs, Continue: true},
		Cfg: worker.CycleConfig{Gate: gate.GateConfig{Conf: monitorConfidence}, MinN: cycleMinN, FreezeCloze: monitorItems, FreezeTools: monitorItems,
			MaxReplay: monitorMaxReplay, Valid: valid,
			Build: worker.BuildOpts{ToolPrompt: toolPrompt, Present: caller.PresentNotes, MaxUnits: cycleMaxUnits}}}
	rep, err := cy.Run(ctx)
	if err != nil {
		return nil, memoryError(fmt.Errorf("create checkpoint of %q: %w", c.Principal, err))
	}
	out := *c
	out.Principal, out.ID = p.pid, rep.Candidate
	switch rep.Verdict {
	case "promote":
		out.Status = adapter.StatusPromoted
	case "reject":
		out.Status = adapter.StatusRejected
	default:
		out.Status = "kept"
	}
	out.Gate = rep.Verdict + ": " + strings.Join(rep.Reasons, "; ")
	if rep.Candidate != "" {
		if man, err := p.reg.Manifest(p.role, rep.Candidate); err == nil {
			out.Created = man.Created.UnixMilli()
		}
		active, _, ok := p.reg.Active(p.role)
		out.Active = ok && active.ID == rep.Candidate
	}
	return &out, nil
}

// GetCheckpoint returns the adapter version id of principal.
func (mr *ModelRunner) GetCheckpoint(ctx context.Context, principal, id string) (*model.Checkpoint, error) {
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var out model.Checkpoint
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, principal)
		if err != nil {
			return err
		}
		out, err = p.checkpoint(id)
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("get checkpoint %q of %q: %w", id, principal, err))
	}
	return &out, nil
}

// ListCheckpoint returns the adapter versions of filter.Principal, newest
// first.
func (mr *ModelRunner) ListCheckpoint(ctx context.Context, filter model.CheckpointFilter) ([]model.Checkpoint, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	out := []model.Checkpoint{}
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, filter.Principal)
		if err != nil {
			return err
		}
		man, active, err := p.reg.ListCheckpoint(p.role)
		if err != nil {
			return err
		}
		for _, mf := range man {
			out = append(out, checkpointFrom(p.pid, mf, active))
		}
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("list checkpoint of %q: %w", filter.Principal, err))
	}
	return out, nil
}

// ActivateCheckpoint makes the adapter version id the active one of
// principal, without a gate: a manual override.
func (mr *ModelRunner) ActivateCheckpoint(ctx context.Context, principal, id string) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, principal)
		if err != nil {
			return err
		}
		if _, err := p.checkpoint(id); err != nil {
			return err
		}
		return p.reg.ActivateCheckpoint(p.role, id, "manual activation")
	})
	if err != nil {
		return memoryError(fmt.Errorf("activate checkpoint %q of %q: %w", id, principal, err))
	}
	return nil
}

// RollbackCheckpoint re-activates the version of principal before the active
// one and returns it; with none left the principal runs on the base model
// and the returned checkpoint has no ID.
func (mr *ModelRunner) RollbackCheckpoint(ctx context.Context, principal string) (*model.Checkpoint, error) {
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var out model.Checkpoint
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, principal)
		if err != nil {
			return err
		}
		if _, _, ok := p.reg.Active(p.role); !ok {
			return fmt.Errorf("%s has no active adapter version: %w", p.pid, model.ErrNotFound)
		}
		id, err := p.reg.RollbackCheckpoint(p.role, "manual rollback")
		if err != nil {
			return err
		}
		if id == "" {
			out = model.Checkpoint{Principal: p.pid}
			return nil
		}
		out, err = p.checkpoint(id)
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("rollback checkpoint of %q: %w", principal, err))
	}
	return &out, nil
}

// checkpointID is what an adapter version id is made of: it names a file of
// the registry, so it never leaves its directory.
var checkpointID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// checkpoint is the adapter version id of the principal.
func (p *principalMonitor) checkpoint(id string) (model.Checkpoint, error) {
	if !checkpointID.MatchString(id) {
		return model.Checkpoint{}, fmt.Errorf("%w: adapter version id %q", model.ErrInvalid, id)
	}
	man, err := p.reg.Manifest(p.role, id)
	if errors.Is(err, os.ErrNotExist) {
		return model.Checkpoint{}, fmt.Errorf("adapter version %s of %s: %w", id, p.pid, model.ErrNotFound)
	}
	if err != nil {
		return model.Checkpoint{}, err
	}
	active, _, _ := p.reg.Active(p.role)
	man.ID = id
	return checkpointFrom(p.pid, man, active.ID), nil
}

// checkpointFrom is the adapter version of the manifest m of pid as the API
// returns it; active is the id of the active version.
func checkpointFrom(pid string, m adapter.Manifest, active string) model.Checkpoint {
	return model.Checkpoint{
		ID: m.ID, Principal: pid, Rank: m.Rank, Epochs: m.Train.Epochs, Status: m.Status,
		Active: m.ID == active, Created: m.Created.UnixMilli(), Gate: m.Reason,
	}
}

// toolGrammar is the user message of a tool task and the validity of a call
// in the grammar of the coder .tool files: without files the task is the
// message and every non-empty call is valid.
func toolGrammar(files []string) (prompt func(string) string, valid func(string) bool, err error) {
	if len(files) == 0 {
		return func(t string) string { return t }, nil, nil
	}
	var cmds []*eval.ToolCmd
	for _, f := range files {
		cs, err := eval.ParseTool(f)
		if err != nil {
			return nil, nil, err
		}
		cmds = append(cmds, cs...)
	}
	sys := eval.ToolSystem(cmds)
	return func(t string) string { return sys + "\n\nTask: " + t },
		func(call string) bool { _, ok, _ := eval.ParseCall(cmds, call); return ok }, nil
}
