package store

import (
	"archive/tar"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// principal_delete.go: promotion, exact deletion and export per principal.

// Approve decides whether blocks may move to a broader scope. There is no automatic promotion path.
type Approve func(models.PromotionRequest) bool

// PromoteToGlobal copies blocks of the principal's own store into the global scope after an explicit approval.
func (c *Context) PromoteToGlobal(refs []models.Ref, approve Approve) (int, error) {
	return c.Promote(refs, "global", approve)
}

// Promote copies blocks of one acting principal (not global) upward after an explicit approval: personal -> group (writer role in
// the group) or personal/group -> global. A group may only be a source for an admin of that group. The copies carry the source tag
// "promoted/<tag of the source principal>" so deleting the source principal retracts them, and the acting member as author.
func (c *Context) Promote(refs []models.Ref, to string, approve Approve) (int, error) {
	if c.p.User == "" || approve == nil || len(refs) == 0 {
		return 0, models.ErrDenied
	}
	var dst *Scope
	if to == "global" {
		dst = c.m.global
	} else {
		d, err := c.WriteScope(to)
		if err != nil {
			return 0, err
		}
		dst = d
	}
	var from *Scope
	req := models.PromotionRequest{User: c.p.User, To: to}
	var blocks []*models.Block
	for _, r := range refs {
		sc, err := c.scopeOf(r)
		if err != nil || sc.kind == models.Global {
			return 0, models.ErrDenied
		}
		if from == nil {
			from = sc
			if sc.kind == models.Group && !c.m.CanAdmin(c.p.User, sc.pid) {
				return 0, models.ErrDenied
			}
		} else if sc != from {
			return 0, models.ErrDenied // one source principal per promotion
		}
		if sc == dst {
			return 0, models.ErrDenied
		}
		b, err := sc.ReadBlock(r)
		if err != nil {
			return 0, err
		}
		blocks = append(blocks, b)
		req.Blocks = append(req.Blocks, models.PromotionBlock{Ref: r, Tokens: b.Tokens})
	}
	req.From = from.pid
	if !approve(req) {
		return 0, models.ErrNotAppro
	}
	src := "promoted/" + principalTag(from.pid)
	n := 0
	for _, b := range blocks {
		_, isNew, err := dst.Add(b, models.SourceMeta{Source: src, Writer: c.member})
		if err != nil {
			return n, err
		}
		if isNew {
			n++
		}
	}
	return n, nil
}

// retractPromoted removes the copies a principal promoted into the global scope and into every group scope.
func (m *Manager) retractPromoted(tag string) error {
	src := "promoted/" + tag
	if _, err := m.global.ForgetSource(src); err != nil {
		return err
	}
	m.mu.Lock()
	var groups []string
	for id, pi := range m.pf.Principals {
		if pi.Kind == models.KindGroup {
			groups = append(groups, id)
		}
	}
	m.mu.Unlock()
	sort.Strings(groups)
	for _, g := range groups {
		sc, err := m.principalScope(g, false)
		if err != nil {
			continue
		}
		if _, err := sc.ForgetSource(src); err != nil {
			return err
		}
	}
	return nil
}

// dropPrincipal erases one principal completely: store directory, state directory, registry entries, pointers (through the sink).
func (m *Manager) dropPrincipal(pid string) (int, error) {
	sc, err := m.principalScope(pid, false)
	if err != nil && err != models.ErrNoScope {
		return 0, err
	}
	n := 0
	tag := principalTag(pid)
	if sc != nil {
		refs := sc.allRefs()
		n = len(refs)
		if err := sc.Close(); err != nil {
			return 0, err
		}
		m.mu.Lock()
		delete(m.users, tag)
		delete(m.reg.Users, tag)
		err := m.saveReg()
		m.mu.Unlock()
		if err != nil {
			return 0, err
		}
		sc.notifyGone(refs)
		if err := os.RemoveAll(sc.dir); err != nil {
			return 0, err
		}
	}
	if err := os.RemoveAll(filepath.Join(m.root, "pstate", tag)); err != nil {
		return n, err
	}
	return n, m.retractPromoted(tag)
}

// DeleteUser erases a user completely (GDPR): the personal store directory and state directory are removed, every block pointer is
// retracted through the sink, blocks the user promoted are removed from the global scope and from every group, and the user leaves
// every group (a user who is the last admin of a group must hand it over first). Contributions the user wrote INTO groups stay
// (attributed to the user's id); remove them with a contributor rollback. It returns the number of the user's own blocks.
func (m *Manager) DeleteUser(p models.Principal, user string) (int, error) {
	if !p.Has(models.RoleAdmin) && p.User != user {
		return 0, models.ErrDenied
	}
	pid := PersonID(user)
	m.mu.Lock()
	pi := m.pf.Principals[pid]
	for _, g := range m.pf.Principals {
		if g.Kind != models.KindGroup {
			continue
		}
		for _, mb := range g.Members {
			if mb.User == user && mb.Role == models.MemberAdmin && m.adminsLocked(g) < 2 {
				m.mu.Unlock()
				return 0, fmt.Errorf("%w: %s is the last admin of %s", models.ErrLastAdmin, user, g.ID)
			}
		}
	}
	m.mu.Unlock()
	if _, err := m.principalScope(pid, false); err == models.ErrNoScope && pi == nil {
		return 0, models.ErrNoScope
	}
	n, err := m.dropPrincipal(pid)
	if err != nil {
		return n, err
	}
	m.mu.Lock()
	for _, g := range m.pf.Principals {
		if g.Kind != models.KindGroup {
			continue
		}
		for i, mb := range g.Members {
			if mb.User == user {
				g.Former = append(g.Former, mb)
				g.Members = append(g.Members[:i], g.Members[i+1:]...)
				break
			}
		}
	}
	delete(m.pf.Principals, pid)
	err = m.savePrincipals()
	m.mu.Unlock()
	m.Audit(p.ActorName(), "delete-user", pid, fmt.Sprintf("%d blocks", n))
	return n, err
}

// DeletePrincipal erases a group exactly: its store and state directories, its pointers, the copies it promoted to the global scope.
// Needs the group admin role (or the system admin role). Rollback journals and adapters live in the state directory and go with it.
func (m *Manager) DeletePrincipal(actor models.Principal, group string) (int, error) {
	pid := NormPrincipal(group)
	if !m.mayManage(actor, pid) {
		return 0, models.ErrDenied
	}
	if _, err := m.group(pid); err != nil {
		return 0, err
	}
	n, err := m.dropPrincipal(pid)
	if err != nil {
		return n, err
	}
	m.mu.Lock()
	delete(m.pf.Principals, pid)
	err = m.savePrincipals()
	m.mu.Unlock()
	m.Audit(actor.ActorName(), "delete-group", pid, fmt.Sprintf("%d blocks", n))
	return n, err
}

// ExportUser writes the user's whole personal store as a tar stream (data portability).
func (m *Manager) ExportUser(p models.Principal, user string, w io.Writer) error {
	if !p.Has(models.RoleAdmin) && p.User != user {
		return models.ErrDenied
	}
	return m.exportPrincipal(PersonID(user), w)
}

// ExportGroup writes a group's store and member table as a tar stream (group admin or system admin).
func (m *Manager) ExportGroup(actor models.Principal, group string, w io.Writer) error {
	pid := NormPrincipal(group)
	if !m.mayManage(actor, pid) {
		return models.ErrDenied
	}
	return m.exportPrincipal(pid, w)
}

// ExportPrincipal writes the store of the principal pid ("user:<id>" or "group:<id>"; a bare name is a group) as a tar stream: ExportUser for a
// person, ExportGroup for a group.
func (m *Manager) ExportPrincipal(actor models.Principal, pid string, w io.Writer) error {
	kind, name, err := SplitPrincipal(NormPrincipal(pid))
	if err != nil {
		return err
	}
	if kind == models.KindPerson {
		return m.ExportUser(actor, name, w)
	}
	return m.ExportGroup(actor, name, w)
}

func (m *Manager) exportPrincipal(pid string, w io.Writer) error {
	sc, err := m.principalScope(pid, false)
	if err != nil {
		return err
	}
	if err := sc.cs.seal(); err != nil { // the export is a consistent set of files: everything committed is in the runs
		return err
	}
	tw := tar.NewWriter(w)
	if info, err := m.GetPrincipal(pid); err == nil {
		b, _ := json.MarshalIndent(info, "", " ")
		_ = tw.WriteHeader(&tar.Header{Name: "principal.json", Mode: 0o644, Size: int64(len(b))})
		_, _ = tw.Write(b)
	}
	root, err := os.OpenRoot(sc.dir)
	if err != nil {
		return err
	}
	defer func() { _ = root.Close() }()
	err = filepath.WalkDir(sc.dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(sc.dir, path)
		if rel == lockFile { // the process lock is not data
			return nil
		}
		f, err := root.Open(rel)
		if err != nil {
			return err
		}
		defer f.Close()
		info, err := f.Stat() // not d.Info(): on Windows the directory entry of a file that is open for append lags behind
		if err != nil {
			return err
		}
		h, _ := tar.FileInfoHeader(info, "")
		h.Name = filepath.ToSlash(rel)
		h.Size = info.Size()
		if err := tw.WriteHeader(h); err != nil {
			return err
		}
		_, err = io.Copy(tw, f)
		return err
	})
	if err != nil {
		return err
	}
	return tw.Close()
}
