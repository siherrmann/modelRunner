package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

type registry struct {
	NextNum  uint64
	Users    map[string]uint64 // directory tag -> scope number (personal and group principals share the number space)
	GlobalAC []string          // groups allowed to read the global scope (empty = public)
}

// Manager owns the global scope and the scopes of all principals (persons and groups) under one root directory.
type Manager struct {
	cfg  *Config
	root string

	mu       sync.Mutex
	reg      registry
	pf       principalFile
	global   *Scope
	users    map[string]*Scope // open principal scopes by directory tag
	closed   bool
	rbStages []models.RollbackStage // rollback stages of the layers above (rollback.go)
}

// OpenManager opens (creating) the manager rooted at root.
func OpenManager(root string, cfg Config) (*Manager, error) {
	cfg.fill()
	fsys := cfg.FS
	if fsys == nil {
		fsys = lsm.OSFS{}
	}
	m := &Manager{cfg: &cfg, root: root, users: map[string]*Scope{}}
	if err := EnsureFormat(fsys, root, m.format()); err != nil {
		return nil, err
	}
	m.reg = registry{NextNum: 1, Users: map[string]uint64{}}
	if b, err := os.ReadFile(filepath.Join(root, "registry.json")); err == nil { // #nosec G304 -- a file of the memory directory the caller opened
		if err := json.Unmarshal(b, &m.reg); err != nil {
			return nil, fmt.Errorf("scope: registry: %w", err)
		}
	}
	if err := m.loadPrincipals(); err != nil {
		return nil, err
	}
	var err error
	if m.global, err = openScope(m, models.Global, 0, filepath.Join(root, "global"), "global"); err != nil {
		return nil, err
	}
	return m, nil
}

// format is the FORMAT every directory of this manager carries.
func (m *Manager) format() models.FormatInfo {
	return models.FormatInfo{ID: models.FormatStore2, Tokenizer: m.cfg.Tokenizer, Dim: m.cfg.Dim}
}

func (m *Manager) saveReg() error { return writeJSON(filepath.Join(m.root, "registry.json"), m.reg) }

func userTag(user string) string {
	h := sha256.Sum256([]byte("user:" + user))
	return hex.EncodeToString(h[:16])
}

// Root is the manager's directory.
func (m *Manager) Root() string { return m.root }

// Global returns the global scope for administrative use inside the process
// (ingest pipelines). Request paths must go through Context, which enforces
// the ACL.
func (m *Manager) Global() *Scope { return m.global }

// SetGlobalACL restricts who may read the global scope (groups; empty = public).
func (m *Manager) SetGlobalACL(groups []string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.reg.GlobalAC = append([]string(nil), groups...)
	return m.saveReg()
}

// principalDirOf is where a principal's scope lives: users/<tag> (personal, the pre-principal layout) or groups/<tag>.
func (m *Manager) principalDirOf(pid string) string {
	if k, _, err := SplitPrincipal(pid); err == nil && k == models.KindGroup {
		return filepath.Join(m.root, "groups", principalTag(pid))
	}
	return filepath.Join(m.root, "users", principalTag(pid))
}

func (m *Manager) userScope(user string, create bool) (*Scope, error) {
	if !ValidUser(user) {
		return nil, models.ErrDenied
	}
	return m.principalScope(PersonID(user), create)
}

// principalScope opens (creating when create) the scope of a principal. A personal principal is registered on first use.
func (m *Manager) principalScope(pid string, create bool) (*Scope, error) {
	kind, _, err := SplitPrincipal(pid)
	if err != nil {
		return nil, models.ErrDenied
	}
	tag := principalTag(pid)
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, models.ErrClosed
	}
	if sc, ok := m.users[tag]; ok {
		sc.last.Store(time.Now().UnixNano())
		return sc, nil
	}
	if kind == models.KindPerson && create {
		if _, err := m.ensurePersonLocked(pid[5:]); err != nil {
			return nil, err
		}
	}
	num, known := m.reg.Users[tag]
	if !known {
		if !create {
			return nil, models.ErrNoScope
		}
		num = m.reg.NextNum
		m.reg.NextNum++
		m.reg.Users[tag] = num
		if err := m.saveReg(); err != nil {
			return nil, err
		}
	}
	if len(m.users) >= m.cfg.MaxOpenUser { // close the least recently used idle principal scope
		var oldest string
		var ot int64 = math.MaxInt64
		for t, s := range m.users {
			if l := s.last.Load(); l < ot {
				oldest, ot = t, l
			}
		}
		if oldest != "" {
			_ = m.users[oldest].Close()
			delete(m.users, oldest)
		}
	}
	k := models.User
	if kind == models.KindGroup {
		k = models.Group
	}
	sc, err := openScope(m, k, num, m.principalDirOf(pid), tag)
	if err != nil {
		return nil, err
	}
	sc.pid = pid
	sc.last.Store(time.Now().UnixNano())
	m.users[tag] = sc
	return sc, nil
}

// Abandon closes every scope of the manager WITHOUT sealing the tails and without a clean shutdown: what a killed process leaves on the disk (the
// runs of earlier seals, the manifest and the WAL). It is the in-process stand-in of kill -9 for the crash tests and the scale evaluation; the
// directory locks are released (a dead process's locks are taken over by the next open anyway).
func (m *Manager) Abandon() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closed = true
	for _, sc := range m.users {
		sc.closed.Store(true)
		sc.cs.abandon()
	}
	m.global.closed.Store(true)
	m.global.cs.abandon()
}

// Close closes every scope.
func (m *Manager) Close() error {
	defer CloseOutcomeLogs(m.root)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closed = true
	var err error
	for _, sc := range m.users {
		if e := sc.Close(); e != nil {
			err = e
		}
	}
	if e := m.global.Close(); e != nil {
		err = e
	}
	return err
}
