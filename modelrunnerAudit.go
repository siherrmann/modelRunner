package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// ListAudit returns the audit log of the memory, oldest first: membership
// changes, rollbacks, deletions; all of them or those of filter.Principal.
func (mr *ModelRunner) ListAudit(ctx context.Context, filter model.AuditFilter) ([]model.Audit, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	pid := ""
	if filter.Principal != "" {
		pid = store.NormPrincipal(filter.Principal)
	}
	out := []model.Audit{}
	err = m.do(func(mgr *store.Manager) error {
		es, err := mgr.ListAudit(pid)
		for _, e := range es {
			out = append(out, model.Audit{Time: e.Time, Actor: e.Actor, Action: e.Action, Principal: e.Principal, Detail: e.Detail})
		}
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("list audit: %w", err))
	}
	return out, nil
}
