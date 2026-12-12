package store

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// principal_ops.go: creating groups and managing members.

// GetPrincipal returns a copy of the principal's description.
func (m *Manager) GetPrincipal(pid string) (models.PrincipalInfo, error) {
	pid = NormPrincipal(pid)
	m.mu.Lock()
	defer m.mu.Unlock()
	pi := m.pf.Principals[pid]
	if pi == nil {
		return models.PrincipalInfo{}, models.ErrNoPrincipal
	}
	cp := *pi
	cp.Members = append([]models.Member(nil), pi.Members...)
	cp.Former = append([]models.Member(nil), pi.Former...)
	return cp, nil
}

// ListPrincipal lists the principals the actor belongs to (a system admin sees every principal), sorted by id.
func (m *Manager) ListPrincipal(actor models.Principal) []models.PrincipalInfo {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []models.PrincipalInfo
	for _, pi := range m.pf.Principals {
		if _, ok := m.memberLocked(pi.ID, actor.User); !ok && !actor.Has(models.RoleAdmin) {
			continue
		}
		cp := *pi
		cp.Members = append([]models.Member(nil), pi.Members...)
		cp.Former = append([]models.Member(nil), pi.Former...)
		out = append(out, cp)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// CreatePrincipal creates a group. The first admin is firstAdmin (default: the acting user; naming another user needs the system admin
// role). Group ids are validated like user ids.
func (m *Manager) CreatePrincipal(actor models.Principal, group, firstAdmin string) error {
	pid := GroupID(group)
	if _, _, err := SplitPrincipal(pid); err != nil {
		return err
	}
	if firstAdmin == "" {
		firstAdmin = actor.User
	}
	if firstAdmin == "" || !ValidUser(firstAdmin) {
		return models.ErrDenied
	}
	if firstAdmin != actor.User && !actor.Has(models.RoleAdmin) {
		return models.ErrDenied
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return models.ErrClosed
	}
	if m.pf.Principals[pid] != nil {
		return models.ErrExists
	}
	id, err := m.ensurePersonLocked(firstAdmin)
	if err != nil {
		return err
	}
	now := time.Now().UnixMilli()
	m.pf.Principals[pid] = &models.PrincipalInfo{ID: pid, Kind: models.KindGroup, Created: now,
		Members: []models.Member{{User: firstAdmin, Role: models.MemberAdmin, Train: true, ID: id, Added: now}}}
	if err := m.savePrincipals(); err != nil {
		return err
	}
	m.Audit(actor.ActorName(), "create-group", pid, "admin "+firstAdmin)
	return nil
}

func (m *Manager) group(pid string) (*models.PrincipalInfo, error) {
	pi := m.pf.Principals[pid]
	if pi == nil {
		return nil, models.ErrNoPrincipal
	}
	if pi.Kind != models.KindGroup {
		return nil, fmt.Errorf("scope: %s is a personal principal (members are fixed)", pid)
	}
	return pi, nil
}

// CreateMember adds user to the group with a role and the training flag (an existing member's role/flag are updated). Needs the group
// admin role (or the system admin role). The user's personal principal is created if it does not exist.
func (m *Manager) CreateMember(actor models.Principal, group, user string, role models.MemberRole, train bool) error {
	pid := NormPrincipal(group)
	if !role.Valid() || !ValidUser(user) {
		return models.ErrBadID
	}
	if !m.mayManage(actor, pid) {
		return models.ErrDenied
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	pi, err := m.group(pid)
	if err != nil {
		return err
	}
	id, err := m.ensurePersonLocked(user)
	if err != nil {
		return err
	}
	for i := range pi.Members {
		if pi.Members[i].User == user {
			if pi.Members[i].Role == models.MemberAdmin && role != models.MemberAdmin && m.adminsLocked(pi) < 2 {
				return models.ErrLastAdmin
			}
			pi.Members[i].Role, pi.Members[i].Train = role, train
			m.Audit(actor.ActorName(), "set-member", pid, fmt.Sprintf("%s role=%s train=%v", user, role, train))
			return m.savePrincipals()
		}
	}
	pi.Members = append(pi.Members, models.Member{User: user, Role: role, Train: train, ID: id, Added: time.Now().UnixMilli()})
	m.Audit(actor.ActorName(), "add-member", pid, fmt.Sprintf("%s role=%s train=%v", user, role, train))
	return m.savePrincipals()
}

func (m *Manager) adminsLocked(pi *models.PrincipalInfo) int {
	n := 0
	for _, mb := range pi.Members {
		if mb.Role == models.MemberAdmin {
			n++
		}
	}
	return n
}

// SetRole changes a member's role.
func (m *Manager) SetRole(actor models.Principal, group, user string, role models.MemberRole) error {
	pid := NormPrincipal(group)
	mb, ok := m.Role(user, pid)
	if !ok {
		return models.ErrNoPrincipal
	}
	_ = mb
	m.mu.Lock()
	cur, _ := m.memberLocked(pid, user)
	m.mu.Unlock()
	return m.CreateMember(actor, group, user, role, cur.Train)
}

// SetTrain sets whether the member's contributions may be used for training the group adapter.
func (m *Manager) SetTrain(actor models.Principal, group, user string, train bool) error {
	pid := NormPrincipal(group)
	m.mu.Lock()
	cur, ok := m.memberLocked(pid, user)
	m.mu.Unlock()
	if !ok {
		return models.ErrNoPrincipal
	}
	return m.CreateMember(actor, group, user, cur.Role, train)
}

// DeleteMember removes user from the group. Read access ends at once (open Contexts re-check on every call); the member's earlier
// contributions stay in the group, attributed to the member's id (Former keeps the entry). The last admin cannot be removed.
func (m *Manager) DeleteMember(actor models.Principal, group, user string) error {
	pid := NormPrincipal(group)
	if !m.mayManage(actor, pid) && !(actor.User == user && actor.User != "") { // a member may always leave
		return models.ErrDenied
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	pi, err := m.group(pid)
	if err != nil {
		return err
	}
	for i, mb := range pi.Members {
		if mb.User != user {
			continue
		}
		if mb.Role == models.MemberAdmin && m.adminsLocked(pi) < 2 {
			return models.ErrLastAdmin
		}
		mb.Gone = time.Now().UnixMilli()
		pi.Former = append(pi.Former, mb)
		pi.Members = append(pi.Members[:i], pi.Members[i+1:]...)
		m.Audit(actor.ActorName(), "remove-member", pid, user)
		return m.savePrincipals()
	}
	return models.ErrNoPrincipal
}

// PrincipalDir is the state directory of a principal for the layers above the store (adapters, monitors, rollback journal). It is
// removed with the principal. The directory is created on demand.
func (m *Manager) PrincipalDir(pid string) (string, error) {
	pid = NormPrincipal(pid)
	if _, _, err := SplitPrincipal(pid); err != nil {
		return "", err
	}
	d := PrincipalDirOf(m.root, pid)
	return d, os.MkdirAll(d, 0o755)
}

// Scope returns a principal's scope for administrative use inside the process (rollback, stats, offline tools); request paths go
// through Context, which enforces membership. The scope is created if the principal exists but has none yet.
func (m *Manager) PrincipalScope(pid string) (*Scope, error) {
	pid = NormPrincipal(pid)
	m.mu.Lock()
	ok := m.pf.Principals[pid] != nil
	m.mu.Unlock()
	if !ok {
		return nil, models.ErrNoPrincipal
	}
	return m.principalScope(pid, true)
}

// PrincipalDirOf is the state directory of a principal under a memory graph root (no manager needed: offline tools and the adapter
// registry compute it from the root).
func PrincipalDirOf(root, pid string) string {
	return filepath.Join(root, "pstate", principalTag(NormPrincipal(pid)))
}
