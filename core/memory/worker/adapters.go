package worker

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"time"

	"github.com/siherrmann/gpuer/core/learn/adapter"
)

// adapters.go: the Brain's adapter store. One adapter.Store (history, activation log, rollback, SHA verification) per
// role, plus a manifest next to every checkpoint (adapter.Manifest: model fingerprint, data hash, eval results, status).
//
//	<PrincipalRoot(pid)>/adapters/principal   the adapters of one principal -- by default INSIDE the principal's own state directory, so that
//	                                          deleting the principal deletes its adapters
type AdapterRegistry struct {
	Root string
	// PrincipalRoot returns the directory that holds a principal's adapters (default <Root>/principals/<hash>). The Brain points it into the
	// principal's state directory (scope.Manager.PrincipalDir) so that deleting the principal deletes its adapters. "" refuses the principal.
	PrincipalRoot func(pid string) string
}

// NewAdapterRegistry opens (does not create) a registry at root.
func NewAdapterRegistry(root string) *AdapterRegistry { return &AdapterRegistry{Root: root} }

var unsafeName = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// RoleDir is the directory of a role's store.
func (r *AdapterRegistry) RoleDir(role string) (string, error) {
	if !adapter.ValidRole(role) {
		return "", fmt.Errorf("adapters: invalid role %q (principal:<id>)", role)
	}
	if pid, ok := adapter.RolePrincipal(role); ok {
		if r.PrincipalRoot != nil {
			root := r.PrincipalRoot(pid)
			if root == "" {
				return "", fmt.Errorf("adapters: principal %q has no state directory", pid)
			}
			return filepath.Join(root, "adapters", "principal"), nil
		}
		return filepath.Join(r.Root, "principals", unsafeName.ReplaceAllString(Hash16(pid), "_"), "adapters", "principal"), nil
	}
	return "", fmt.Errorf("adapters: invalid role %q", role)
}

// Store opens the role's adapter.Store, creating it.
func (r *AdapterRegistry) Store(role string) (*adapter.Store, error) {
	d, err := r.RoleDir(role)
	if err != nil {
		return nil, err
	}
	return adapter.Open(d)
}

func (r *AdapterRegistry) manifestPath(role, id string) (string, error) {
	d, err := r.RoleDir(role)
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "manifests", id+".json"), nil
}

// Manifest reads the manifest of a checkpoint.
func (r *AdapterRegistry) Manifest(role, id string) (adapter.Manifest, error) {
	p, err := r.manifestPath(role, id)
	if err != nil {
		return adapter.Manifest{}, err
	}
	b, err := os.ReadFile(p) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return adapter.Manifest{}, err
	}
	var m adapter.Manifest
	return m, json.Unmarshal(b, &m)
}

func (r *AdapterRegistry) writeManifest(m adapter.Manifest) error {
	p, err := r.manifestPath(m.Role, m.ID)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o750); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(m, "", " ")
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// Commit stores the adapter file as a candidate of the role (not active) with its manifest.
func (r *AdapterRegistry) Commit(role, file string, m adapter.Manifest, base, note string) (adapter.Checkpoint, error) {
	st, err := r.Store(role)
	if err != nil {
		return adapter.Checkpoint{}, err
	}
	af, err := adapter.Read(file)
	if err != nil {
		return adapter.Checkpoint{}, err
	}
	ck, err := st.Commit(file, adapter.Checkpoint{Base: base, Source: "brain-" + role, Note: note})
	if err != nil {
		return ck, err
	}
	m.ID, m.Role, m.Status, m.Parent, m.Created = ck.ID, role, adapter.StatusCandidate, ck.Parent, time.Now().UTC()
	m.Rank, m.Alpha = af.Rank(), af.Alpha()
	return ck, r.writeManifest(m)
}

// SetStatus updates the status (and reason / eval) of a checkpoint's manifest.
func (r *AdapterRegistry) SetStatus(role, id, status, reason string, eval map[string]any) error {
	m, err := r.Manifest(role, id)
	if err != nil {
		return err
	}
	m.Status, m.Reason = status, reason
	if eval != nil {
		m.Eval = eval
	}
	return r.writeManifest(m)
}

// ActivateCheckpoint makes the checkpoint the role's active one (after the gate passed).
func (r *AdapterRegistry) ActivateCheckpoint(role, id, reason string) error {
	st, err := r.Store(role)
	if err != nil {
		return err
	}
	if cur, ok := st.Active(); ok && cur.ID != id {
		_ = r.SetStatus(role, cur.ID, adapter.StatusRolledBack, "replaced by "+id, nil)
	}
	if err := st.Activate(id, reason); err != nil {
		return err
	}
	return r.SetStatus(role, id, adapter.StatusPromoted, reason, nil)
}

// Reject records a failed gate; the checkpoint stays on disk for the record but is never active.
func (r *AdapterRegistry) Reject(role, id, reason string, eval map[string]any) error {
	return r.SetStatus(role, id, adapter.StatusRejected, reason, eval)
}

// RollbackCheckpoint re-activates the parent of the active checkpoint (or clears the role). It returns the id now active ("" when cleared).
func (r *AdapterRegistry) RollbackCheckpoint(role, reason string) (string, error) {
	st, err := r.Store(role)
	if err != nil {
		return "", err
	}
	cur, ok := st.Active()
	if !ok {
		return "", fmt.Errorf("adapters: role %s has no active checkpoint", role)
	}
	_ = r.SetStatus(role, cur.ID, adapter.StatusRolledBack, reason, nil)
	// walk back to the nearest ancestor that was promoted before
	anc, err := st.Ancestors(cur.ID)
	if err != nil {
		return "", err
	}
	for _, a := range anc {
		if m, e := r.Manifest(role, a.ID); e == nil && m.Status != adapter.StatusRejected {
			if err := st.Activate(a.ID, reason); err != nil {
				return "", err
			}
			_ = r.SetStatus(role, a.ID, adapter.StatusPromoted, "re-activated by rollback: "+reason, nil)
			return a.ID, nil
		}
	}
	return "", st.Deactivate(reason)
}

// Active returns the active checkpoint of the role with its manifest.
func (r *AdapterRegistry) Active(role string) (adapter.Checkpoint, adapter.Manifest, bool) {
	st, err := r.Store(role)
	if err != nil {
		return adapter.Checkpoint{}, adapter.Manifest{}, false
	}
	ck, ok := st.Active()
	if !ok {
		return ck, adapter.Manifest{}, false
	}
	m, _ := r.Manifest(role, ck.ID)
	return ck, m, true
}

// Load opens the active adapter file of a role after checking its manifest against the model.
func (r *AdapterRegistry) Load(role, modelFP string) (*adapter.File, adapter.Manifest, error) {
	st, err := r.Store(role)
	if err != nil {
		return nil, adapter.Manifest{}, err
	}
	ck, ok := st.Active()
	if !ok {
		return nil, adapter.Manifest{}, os.ErrNotExist
	}
	m, _ := r.Manifest(role, ck.ID)
	m.ID, m.Role = ck.ID, role
	if err := m.Validate(modelFP); err != nil {
		return nil, m, err
	}
	f, _, err := st.Open(ck.ID)
	return f, m, err
}

// Delete removes a role's whole store (the user-scope deletion semantics: the adapter file goes with the user's data).
func (r *AdapterRegistry) Delete(role string) error {
	d, err := r.RoleDir(role)
	if err != nil {
		return err
	}
	return os.RemoveAll(d)
}

// UpdateManifest rewrites a checkpoint's manifest through f (gate reports, statuses with reasons).
func (r *AdapterRegistry) UpdateManifest(role, id string, f func(*adapter.Manifest)) error {
	m, err := r.Manifest(role, id)
	if err != nil {
		return err
	}
	f(&m)
	return r.writeManifest(m)
}

// ListCheckpoint lists the checkpoints of a role, newest first, with their manifests.
func (r *AdapterRegistry) ListCheckpoint(role string) ([]adapter.Manifest, string, error) {
	st, err := r.Store(role)
	if err != nil {
		return nil, "", err
	}
	cks, err := st.List(adaptersListAll)
	if err != nil {
		return nil, "", err
	}
	act, _ := st.Active()
	var out []adapter.Manifest
	for _, c := range cks {
		m, err := r.Manifest(role, c.ID)
		if err != nil {
			m = adapter.Manifest{ID: c.ID, Role: role}
		}
		m.ID = c.ID
		out = append(out, m)
	}
	return out, act.ID, nil
}
