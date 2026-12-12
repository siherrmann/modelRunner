package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// CreateRollback rolls the principal r.Principal back, exactly and
// crash-safe: to an epoch (r.ToEpoch) or a time (r.ToTime), or by removing
// what the member r.Contributor wrote (since r.Since), with everything derived
// from it and the adapter versions trained on it. r.DryRun only reports what
// would be removed. It acts as r.User ("": the system administrator).
func (mr *ModelRunner) CreateRollback(ctx context.Context, r *model.Rollback) (*model.Rollback, error) {
	if err := model.Validate(r, model.TAG_CREATE); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	spec := models.RollbackSpec{Principal: r.Principal, ToTime: r.ToTime, Contributor: r.Contributor, Since: r.Since, Reason: r.Reason}
	if r.ToEpoch != nil {
		spec.ToEpoch, spec.HasEpoch = *r.ToEpoch, true
	}
	actor := sysAdmin
	if r.User != "" {
		actor = models.Principal{User: r.User}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	mgr, err := m.manager()
	if err != nil {
		return nil, err
	}
	var p *models.RollbackPlan
	switch {
	case r.DryRun:
		p, err = mgr.PlanRollback(actor, spec)
	case m.end != nil:
		p, err = m.end.CreateRollback(actor, spec)
	default:
		p, err = m.admin.CreateRollback(actor, spec)
	}
	if err != nil {
		return nil, memoryError(fmt.Errorf("create rollback of %q: %w", r.Principal, err))
	}
	out := *r
	out.Removed, out.Tokens = p.Blocks, p.Tokens
	if !r.DryRun {
		out.ID, out.Created = p.ID, p.Created
	}
	return &out, nil
}

// ListRollback returns the finished rollbacks of the principal
// filter.Principal, oldest first.
func (mr *ModelRunner) ListRollback(ctx context.Context, filter model.RollbackFilter) ([]model.Rollback, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	out := []model.Rollback{}
	err = m.do(func(mgr *store.Manager) error {
		pid := store.NormPrincipal(filter.Principal)
		if _, err := mgr.GetPrincipal(pid); err != nil {
			return err
		}
		ps, err := mgr.ListRollback(pid)
		for _, p := range ps {
			r := model.Rollback{
				ID: p.ID, Principal: p.PID, Contributor: p.Spec.Contributor, Since: p.Spec.Since, ToTime: p.Spec.ToTime,
				User: p.Actor, Reason: p.Spec.Reason, Removed: p.Blocks, Tokens: p.Tokens, Created: p.Created,
			}
			if p.Spec.HasEpoch {
				epoch := p.Spec.ToEpoch
				r.ToEpoch = &epoch
			}
			out = append(out, r)
		}
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("list rollback of %q: %w", filter.Principal, err))
	}
	return out, nil
}

// ResumeRollback finishes the rollbacks a crash interrupted. The memory also
// does so whenever a completion opens it.
func (mr *ModelRunner) ResumeRollback(ctx context.Context) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	mgr, err := m.manager()
	if err != nil {
		return err
	}
	if m.end != nil {
		// The Endless installed its rollback stages when it opened.
		_, err = mgr.ResumeRollback()
	} else {
		_, err = m.admin.ResumeRollback()
	}
	if err != nil {
		return memoryError(fmt.Errorf("resume rollback: %w", err))
	}
	return nil
}
