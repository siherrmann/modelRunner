package modelrunner

import (
	"context"
	"fmt"
	"slices"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// CreateMember adds m.User to the group m.Principal with m.Role; its
// contributions may train the group adapter unless m.Train is false. A user
// who is a member already is ErrExists: UpdateMember changes a member.
func (mr *ModelRunner) CreateMember(ctx context.Context, m *model.Member) (*model.Member, error) {
	if err := model.Validate(m, model.TAG_CREATE); err != nil {
		return nil, err
	}
	mem, err := mr.memory()
	if err != nil {
		return nil, err
	}
	pid := store.NormPrincipal(m.Principal)
	train := m.Train == nil || *m.Train
	var out model.Member
	err = mem.do(func(mgr *store.Manager) error {
		if _, ok := mgr.Role(m.User, pid); ok {
			return fmt.Errorf("%s is a member already: %w", m.User, model.ErrExists)
		}
		if err := mgr.CreateMember(sysAdmin, pid, m.User, models.MemberRole(m.Role), train); err != nil {
			return err
		}
		out, err = memberOf(mgr, pid, m.User)
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("create member %q of %q: %w", m.User, m.Principal, err))
	}
	return &out, nil
}

// UpdateMember changes the role of the member m.User of the group
// m.Principal (when m.Role is set) and whether its contributions may train
// the group adapter (when m.Train is set).
func (mr *ModelRunner) UpdateMember(ctx context.Context, m *model.Member) (*model.Member, error) {
	if err := model.Validate(m, model.TAG_UPDATE); err != nil {
		return nil, err
	}
	mem, err := mr.memory()
	if err != nil {
		return nil, err
	}
	pid := store.NormPrincipal(m.Principal)
	var out model.Member
	err = mem.do(func(mgr *store.Manager) error {
		if _, err := memberOf(mgr, pid, m.User); err != nil {
			return err
		}
		if m.Role != "" {
			if err := mgr.SetRole(sysAdmin, pid, m.User, models.MemberRole(m.Role)); err != nil {
				return err
			}
		}
		if m.Train != nil {
			if err := mgr.SetTrain(sysAdmin, pid, m.User, *m.Train); err != nil {
				return err
			}
		}
		out, err = memberOf(mgr, pid, m.User)
		return err
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("update member %q of %q: %w", m.User, m.Principal, err))
	}
	return &out, nil
}

// DeleteMember removes user from the group principal: the user's read access
// ends at once, the contributions stay, attributed to the former member.
func (mr *ModelRunner) DeleteMember(ctx context.Context, principal, user string) error {
	mem, err := mr.memory()
	if err != nil {
		return err
	}
	err = mem.do(func(mgr *store.Manager) error { return mgr.DeleteMember(sysAdmin, principal, user) })
	if err != nil {
		return memoryError(fmt.Errorf("delete member %q of %q: %w", user, principal, err))
	}
	return nil
}

// ListMember returns the members of the group filter.Principal, then the
// former ones (Gone set).
func (mr *ModelRunner) ListMember(ctx context.Context, filter model.MemberFilter) ([]model.Member, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	p, err := mr.GetPrincipal(ctx, filter.Principal)
	if err != nil {
		return nil, err
	}
	return append(append([]model.Member{}, p.Members...), p.Former...), nil
}

// memberOf is the current member user of the principal pid.
func memberOf(mgr *store.Manager, pid, user string) (model.Member, error) {
	pi, err := mgr.GetPrincipal(pid)
	if err != nil {
		return model.Member{}, err
	}
	i := slices.IndexFunc(pi.Members, func(mb models.Member) bool { return mb.User == user })
	if i < 0 {
		return model.Member{}, fmt.Errorf("%s is no member of %s: %w", user, pid, model.ErrNotFound)
	}
	return memberFrom(pi.ID, pi.Members[i]), nil
}
