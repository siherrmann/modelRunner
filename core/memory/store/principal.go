package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// principal.go: principals. The scope model is exactly one GLOBAL scope plus PRINCIPALS (no tree). A principal is a person (every
// user automatically has a personal principal "user:<id>") or a group (an organisation, a team: "group:<id>") that a small number of
// real users co-use and co-train. A principal owns one scope (its store), a state directory for the layers above (adapters,
// monitors, rollback journal) and a member table with roles (admin, writer, reader) and a per-member "may contribute to training"
// flag. The table is persisted (principals.json, written atomically) and every change is appended to audit.jsonl.
//
// A request reads global + the principals it acts as and writes to ONE explicit target principal. Access is enforced here, on every
// call of a Context, not by the caller: removing a member revokes read access at once, also for Contexts that are already open.

type principalFile struct {
	NextMember uint32                           `json:"nextMember"`
	Persons    map[string]uint32                `json:"persons"` // user -> compact id
	Principals map[string]*models.PrincipalInfo `json:"principals"`
}

// PersonID is the principal id of a user's personal principal.
func PersonID(user string) string { return "user:" + user }

// GroupID is the principal id of a group.
func GroupID(group string) string { return "group:" + group }

// NormPrincipal keeps ids that carry their prefix; a bare name is taken as a group id.
func NormPrincipal(id string) string {
	if strings.HasPrefix(id, "user:") || strings.HasPrefix(id, "group:") {
		return id
	}
	return GroupID(id)
}

// SplitPrincipal returns the kind and the bare name of a principal id.
func SplitPrincipal(id string) (models.PrincipalKind, string, error) {
	switch {
	case strings.HasPrefix(id, "user:"):
		if n := id[5:]; ValidUser(n) {
			return models.KindPerson, n, nil
		}
	case strings.HasPrefix(id, "group:"):
		if n := id[6:]; ValidUser(n) {
			return models.KindGroup, n, nil
		}
	}
	return "", "", models.ErrBadID
}

func principalTag(id string) string {
	if strings.HasPrefix(id, "user:") {
		return userTag(id[5:])
	}
	h := sha256.Sum256([]byte(id))
	return hex.EncodeToString(h[:16])
}

func (m *Manager) principalsPath() string { return filepath.Join(m.root, "principals.json") }
func (m *Manager) auditPath() string      { return filepath.Join(m.root, "audit.jsonl") }

func (m *Manager) loadPrincipals() error {
	m.pf = principalFile{NextMember: 1, Persons: map[string]uint32{}, Principals: map[string]*models.PrincipalInfo{}}
	b, err := os.ReadFile(m.principalsPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if err := json.Unmarshal(b, &m.pf); err != nil {
		return fmt.Errorf("scope: principals: %w", err)
	}
	if m.pf.Persons == nil {
		m.pf.Persons = map[string]uint32{}
	}
	if m.pf.Principals == nil {
		m.pf.Principals = map[string]*models.PrincipalInfo{}
	}
	if m.pf.NextMember == 0 {
		m.pf.NextMember = 1
	}
	return nil
}

func (m *Manager) savePrincipals() error { return writeJSON(m.principalsPath(), m.pf) }

// Audit appends an entry to the manager's audit log (membership changes, rollbacks, deletions; layers above add their own).
func (m *Manager) Audit(actor, action, principal, detail string) {
	b, _ := json.Marshal(models.AuditEntry{Time: time.Now().UnixMilli(), Actor: actor, Action: action, Principal: principal, Detail: detail})
	f, err := os.OpenFile(m.auditPath(), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(b, '\n'))
}

// ListAudit returns the audit entries (oldest first), optionally of one principal.
func (m *Manager) ListAudit(principal string) ([]models.AuditEntry, error) {
	b, err := os.ReadFile(m.auditPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []models.AuditEntry
	for _, ln := range strings.Split(string(b), "\n") {
		var a models.AuditEntry
		if ln != "" && json.Unmarshal([]byte(ln), &a) == nil && (principal == "" || a.Principal == principal) {
			out = append(out, a)
		}
	}
	return out, nil
}

// ensurePersonLocked registers a user (compact id) and its personal principal. m.mu held.
func (m *Manager) ensurePersonLocked(user string) (uint32, error) {
	if !ValidUser(user) {
		return 0, models.ErrDenied
	}
	id, ok := m.pf.Persons[user]
	pid := PersonID(user)
	if ok && m.pf.Principals[pid] != nil {
		return id, nil
	}
	if !ok {
		id = m.pf.NextMember
		m.pf.NextMember++
		m.pf.Persons[user] = id
	}
	now := time.Now().UnixMilli()
	m.pf.Principals[pid] = &models.PrincipalInfo{ID: pid, Kind: models.KindPerson, Created: now,
		Members: []models.Member{{User: user, Role: models.MemberAdmin, Train: true, ID: id, Added: now}}}
	return id, m.savePrincipals()
}

// EnsurePerson makes sure the user and its personal principal exist and returns the compact member id.
func (m *Manager) EnsurePerson(user string) (uint32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.ensurePersonLocked(user)
}

// MemberID returns the compact id of a user (0 if unknown), also for removed members.
func (m *Manager) MemberID(user string) uint32 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.pf.Persons[user]
}

// MemberName is the inverse of MemberID ("" for 0 / unknown).
func (m *Manager) MemberName(id uint32) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	for u, i := range m.pf.Persons {
		if i == id {
			return u
		}
	}
	return ""
}

// memberLocked finds the current membership of user in pid.
func (m *Manager) memberLocked(pid, user string) (models.Member, bool) {
	pi := m.pf.Principals[pid]
	if pi == nil {
		return models.Member{}, false
	}
	for _, mb := range pi.Members {
		if mb.User == user {
			return mb, true
		}
	}
	return models.Member{}, false
}

// Role returns the current role of user in the principal (false when not a member; removed members are not members).
func (m *Manager) Role(user, pid string) (models.MemberRole, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	mb, ok := m.memberLocked(NormPrincipal(pid), user)
	return mb.Role, ok
}

// MayTrain reports whether the member's contributions to pid may be used for training pid's adapter.
func (m *Manager) MayTrain(user, pid string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	mb, ok := m.memberLocked(NormPrincipal(pid), user)
	return ok && mb.Train
}

// CanRead reports whether user is a member (any role) of the principal.
func (m *Manager) CanRead(user, pid string) bool {
	r, ok := m.Role(user, pid)
	return ok && r.Rank() >= 1
}

// CanWrite reports the writer role (or admin).
func (m *Manager) CanWrite(user, pid string) bool {
	r, ok := m.Role(user, pid)
	return ok && r.Rank() >= 2
}

// CanAdmin reports the admin role.
func (m *Manager) CanAdmin(user, pid string) bool {
	r, ok := m.Role(user, pid)
	return ok && r.Rank() >= 3
}

func (m *Manager) mayManage(actor models.Principal, pid string) bool {
	return actor.Has(models.RoleAdmin) || (actor.User != "" && m.CanAdmin(actor.User, pid))
}
