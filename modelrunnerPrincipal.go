package modelrunner

import (
	"context"
	"fmt"
	"io"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// CreatePrincipal creates the group p.ID ("team" or "group:team") with p.Admin
// as its first admin and returns it.
func (mr *ModelRunner) CreatePrincipal(ctx context.Context, p *model.Principal) (*model.Principal, error) {
	if err := model.Validate(p, model.TAG_CREATE); err != nil {
		return nil, err
	}
	pid := store.NormPrincipal(p.ID)
	kind, name, err := store.SplitPrincipal(pid)
	if err != nil {
		return nil, memoryError(fmt.Errorf("create principal %q: %w", p.ID, err))
	}
	if kind != models.KindGroup {
		return nil, fmt.Errorf("%w: create principal %q: only a group is created, a person's principal is there once the person writes", model.ErrInvalid, p.ID)
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var out model.Principal
	err = m.do(func(mgr *store.Manager) error {
		if err := mgr.CreatePrincipal(sysAdmin, name, p.Admin); err != nil {
			return err
		}
		out, err = principalOf(mgr, pid)
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("create principal %q: %w", p.ID, err))
	}
	return &out, nil
}

// DeletePrincipal deletes the group id exactly: its store, its state with
// the adapters, and the copies it promoted to the global scope. A person's
// stream is deleted with DeleteConversation.
func (mr *ModelRunner) DeletePrincipal(ctx context.Context, id string) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	err = m.do(func(mgr *store.Manager) error {
		_, err := mgr.DeletePrincipal(sysAdmin, id)
		return err
	})
	if err != nil {
		return memoryError(fmt.Errorf("delete principal %q: %w", id, err))
	}
	return nil
}

// GetPrincipal returns the principal id with its members and its size.
func (mr *ModelRunner) GetPrincipal(ctx context.Context, id string) (*model.Principal, error) {
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var out model.Principal
	err = m.do(func(mgr *store.Manager) error {
		out, err = principalOf(mgr, store.NormPrincipal(id))
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("get principal %q: %w", id, err))
	}
	return &out, nil
}

// ListPrincipal returns the principals, sorted by id: all of them, or those
// filter.User belongs to.
func (mr *ModelRunner) ListPrincipal(ctx context.Context, filter model.PrincipalFilter) ([]model.Principal, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	actor := sysAdmin
	if filter.User != "" {
		actor = models.Principal{User: filter.User}
	}
	out := []model.Principal{}
	err = m.do(func(mgr *store.Manager) error {
		for _, pi := range mgr.ListPrincipal(actor) {
			out = append(out, principalFrom(mgr, pi))
		}
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("list principal: %w", err))
	}
	return out, nil
}

// ExportPrincipal writes the store of the principal id (a person or a group)
// to w as a tar stream.
func (mr *ModelRunner) ExportPrincipal(ctx context.Context, id string, w io.Writer) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	err = m.do(func(mgr *store.Manager) error { return mgr.ExportPrincipal(sysAdmin, id, w) })
	if err != nil {
		return memoryError(fmt.Errorf("export principal %q: %w", id, err))
	}
	return nil
}

// principalOf is the principal pid of mgr as the API returns it.
func principalOf(mgr *store.Manager, pid string) (model.Principal, error) {
	pi, err := mgr.GetPrincipal(pid)
	if err != nil {
		return model.Principal{}, err
	}
	return principalFrom(mgr, pi), nil
}

// principalFrom is pi with its members and the size of its store. A principal
// whose store was never written has size 0.
func principalFrom(mgr *store.Manager, pi models.PrincipalInfo) model.Principal {
	p := model.Principal{ID: pi.ID, Kind: string(pi.Kind)}
	for _, mb := range pi.Members {
		p.Members = append(p.Members, memberFrom(pi.ID, mb))
		if mb.Role == models.MemberAdmin && p.Admin == "" {
			p.Admin = mb.User
		}
	}
	for _, mb := range pi.Former {
		p.Former = append(p.Former, memberFrom(pi.ID, mb))
	}
	if sc, err := mgr.PrincipalScope(pi.ID); err == nil {
		st := sc.Stats()
		p.Blocks, p.Tokens = st.Blocks, st.Tokens
	}
	return p
}

// memberFrom is the member mb of the principal pid as the API returns it.
func memberFrom(pid string, mb models.Member) model.Member {
	train := mb.Train
	return model.Member{
		Principal: pid, User: mb.User, Role: string(mb.Role), Train: &train,
		ID: mb.ID, Added: mb.Added, Gone: mb.Gone,
	}
}
