package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// CreateOutcome appends a verified tool result to the outcome log of
// o.Principal, the input of learning from use. Without o.Class the class is
// derived from o.Exit and o.Output.
func (mr *ModelRunner) CreateOutcome(ctx context.Context, o *model.Outcome) (*model.Outcome, error) {
	if err := model.Validate(o, model.TAG_CREATE); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	class := models.OutcomeClass(o.Class)
	if class == "" {
		exit := 0
		if o.Exit != nil {
			exit = *o.Exit
		}
		class = models.ClassifyResult(exit, o.Output)
	}
	out := *o
	err = m.do(func(mgr *store.Manager) error {
		pm, err := m.principalMemory(mgr, o.Principal)
		if err != nil {
			return err
		}
		seq, err := pm.OutcomeLog().CreateOutcome(o.Task, o.Call, class, o.Refs, 0)
		if err != nil {
			return err
		}
		for _, r := range pm.OutcomeLog().All() {
			if r.Seq == seq {
				out = outcomeFrom(pm.PID, r)
			}
		}
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("create outcome of %q: %w", o.Principal, err))
	}
	return &out, nil
}

// ListOutcome returns the records of the outcome log of filter.Principal,
// oldest first, the newest filter.Limit ones (0: all). A judgement is not a
// record of its own: it is the Judgement of the record it judges.
func (mr *ModelRunner) ListOutcome(ctx context.Context, filter model.OutcomeFilter) ([]model.Outcome, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	out := []model.Outcome{}
	err = m.do(func(mgr *store.Manager) error {
		pm, err := m.principalMemory(mgr, filter.Principal)
		if err != nil {
			return err
		}
		out = outcomesFrom(pm.PID, pm.OutcomeLog().All())
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("list outcome of %q: %w", filter.Principal, err))
	}
	if filter.Limit > 0 && len(out) > filter.Limit {
		out = out[len(out)-filter.Limit:]
	}
	return out, nil
}

// JudgeOutcome records the user's verdict on the record seq of the outcome
// log of principal (0: the newest record).
func (mr *ModelRunner) JudgeOutcome(ctx context.Context, principal string, seq uint64, good bool) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	verdict := int8(-1)
	if good {
		verdict = 1
	}
	err = m.do(func(mgr *store.Manager) error {
		pm, err := m.principalMemory(mgr, principal)
		if err != nil {
			return err
		}
		if seq != 0 && !hasOutcome(pm.OutcomeLog().All(), seq) {
			return fmt.Errorf("record %d: %w", seq, model.ErrNotFound)
		}
		_, err = pm.OutcomeLog().JudgeOutcome(seq, verdict, 0)
		return err
	})
	if err != nil {
		return memoryError(fmt.Errorf("judge outcome of %q: %w", principal, err))
	}
	return nil
}

// hasOutcome reports whether the log rs holds a tool or recall record seq.
func hasOutcome(rs []models.Outcome, seq uint64) bool {
	for _, r := range rs {
		if r.Seq == seq && r.Kind != models.OutcomeJudge {
			return true
		}
	}
	return false
}

// outcomesFrom are the tool and recall records of the log rs of pid in their
// order, each with the last judgement of it (a judgement of 0 judges the
// newest record before it).
func outcomesFrom(pid string, rs []models.Outcome) []model.Outcome {
	out := []model.Outcome{}
	at := map[uint64]int{}
	for _, r := range rs {
		if r.Kind != models.OutcomeJudge {
			at[r.Seq] = len(out)
			out = append(out, outcomeFrom(pid, r))
			continue
		}
		i, ok := at[r.Of]
		if r.Of == 0 {
			i, ok = len(out)-1, len(out) > 0
		}
		if !ok {
			continue
		}
		out[i].Judgement = "bad"
		if r.Judge > 0 {
			out[i].Judgement = "good"
		}
	}
	return out
}

// outcomeFrom is the tool or recall record r of pid as the API returns it.
func outcomeFrom(pid string, r models.Outcome) model.Outcome {
	o := model.Outcome{Principal: pid, Seq: r.Seq, Time: r.T, Refs: r.Refs}
	switch r.Kind {
	case models.OutcomeTool:
		o.Kind, o.Task, o.Call, o.Class = model.OUTCOME_TOOL, r.Task, r.Call, string(r.Class)
	case models.OutcomeRecall:
		o.Kind, o.Task = model.OUTCOME_RECALL, r.Q
	}
	return o
}
