package store

import (
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// context.go: the request Context. A request reads the global scope (if its ACL admits the caller) and the principals it acts as --
// its personal principal and any group it names in Principal.Acting -- ordered by specificity (global, groups in the order given,
// personal last). Writes name ONE target principal. Every call re-checks membership in the manager's principal table, so a member
// who is removed loses read access immediately, also through a Context that was opened before.

type ctxScope struct {
	sc    *Scope
	pid   string // "" = global
	level int
}

// Context is what one request sees.
type Context struct {
	m          *Manager
	p          models.Principal
	member     uint32 // compact id of the acting user (provenance), 0 = anonymous
	global     *Scope
	user       *Scope // the personal scope (nil for anonymous)
	parts      []ctxScope
	canWriteGl bool
}

// Context opens the request context of p. A principal with an empty user sees only the global scope. It fails with ErrDenied when
// p.User is not a member of a group named in p.Acting.
func (m *Manager) Context(p models.Principal) (*Context, error) {
	c := &Context{m: m, p: p}
	m.mu.Lock()
	ac := append([]string(nil), m.reg.GlobalAC...)
	m.mu.Unlock()
	if len(ac) == 0 || p.Has(models.RoleAdmin) {
		c.global = m.global
	} else {
	outer:
		for _, g := range p.Groups {
			for _, a := range ac {
				if g == a {
					c.global = m.global
					break outer
				}
			}
		}
	}
	c.canWriteGl = p.Has(models.RoleGlobalWriter)
	if c.global != nil {
		c.parts = append(c.parts, ctxScope{sc: c.global, level: 0})
	}
	if p.User != "" {
		id, err := m.EnsurePerson(p.User)
		if err != nil {
			return nil, err
		}
		c.member = id
		seen := map[string]bool{}
		for _, g := range p.Acting {
			pid := NormPrincipal(g)
			if seen[pid] {
				continue
			}
			seen[pid] = true
			if k, _, err := SplitPrincipal(pid); err != nil || k != models.KindGroup || !m.CanRead(p.User, pid) {
				return nil, models.ErrDenied
			}
			sc, err := m.principalScope(pid, true)
			if err != nil {
				return nil, err
			}
			c.parts = append(c.parts, ctxScope{sc: sc, pid: pid, level: len(c.parts)})
		}
		sc, err := m.userScope(p.User, true)
		if err != nil {
			return nil, err
		}
		c.user = sc
		c.parts = append(c.parts, ctxScope{sc: sc, pid: PersonID(p.User), level: len(c.parts)})
	}
	return c, nil
}

// User is the acting user ("" = anonymous); Member its compact provenance id.
func (c *Context) User() string { return c.p.User }

// Member is the compact id the provenance log records for this request's writes.
func (c *Context) Member() uint32 { return c.member }

// UserScope returns the principal's own store (nil for anonymous).
func (c *Context) UserScope() *Scope { return c.user }

// Principals lists the acting principal ids in specificity order (groups, then the personal one); global is not listed.
func (c *Context) Principals() []string {
	var out []string
	for _, p := range c.parts {
		if p.pid != "" {
			out = append(out, p.pid)
		}
	}
	return out
}

// Groups returns the group scopes of the context in order.
func (c *Context) Groups() []*Scope {
	var out []*Scope
	for _, p := range c.parts {
		if p.sc.kind == models.Group {
			out = append(out, p.sc)
		}
	}
	return out
}

// ScopeOf returns the scope of an acting principal ("" or "global" = global).
func (c *Context) ScopeOf(pid string) (*Scope, error) {
	if pid == "" || pid == "global" {
		if c.global == nil {
			return nil, models.ErrDenied
		}
		return c.global, nil
	}
	pid = NormPrincipal(pid)
	for _, p := range c.parts {
		if p.pid == pid {
			if !c.allowed(p) {
				return nil, models.ErrDenied
			}
			return p.sc, nil
		}
	}
	return nil, models.ErrDenied
}

// allowed re-checks membership for one part (global was admitted at creation).
func (c *Context) allowed(p ctxScope) bool {
	if p.pid == "" {
		return true
	}
	return c.p.User != "" && c.m.CanRead(c.p.User, p.pid)
}

func (c *Context) scopeOf(ref models.Ref) (*Scope, error) {
	num, _, _ := ref.Parts()
	for _, p := range c.parts {
		if p.sc.num == num && (p.pid != "" || num == 0) {
			if !c.allowed(p) {
				return nil, models.ErrDenied
			}
			return p.sc, nil
		}
	}
	return nil, models.ErrDenied
}

// ScopeOfRef returns the scope a ref belongs to if the context may read it.
func (c *Context) ScopeOfRef(ref models.Ref) (*Scope, error) { return c.scopeOf(ref) }

// ReadBlock loads a block the principal may see.
func (c *Context) ReadBlock(ref models.Ref) (*models.Block, error) {
	sc, err := c.scopeOf(ref)
	if err != nil {
		return nil, err
	}
	return sc.ReadBlock(ref)
}

// WriteScope resolves the target of a write. "" = the personal principal; "global" needs the global-writer role; any other target
// needs the writer (or admin) role in that principal.
func (c *Context) WriteScope(target string) (*Scope, error) {
	switch target {
	case "global":
		if !c.canWriteGl {
			return nil, models.ErrDenied
		}
		return c.m.global, nil
	case "":
		if c.user == nil {
			return nil, models.ErrDenied
		}
		return c.user, nil
	}
	pid := NormPrincipal(target)
	if c.p.User == "" || !c.m.CanWrite(c.p.User, pid) {
		return nil, models.ErrDenied
	}
	return c.m.principalScope(pid, true)
}

// Writer returns the member id recorded as author of blocks written into target (0 for the global scope).
func (c *Context) Writer(target string) uint32 {
	if target == "global" {
		return 0
	}
	return c.member
}

// AppendStream appends to the principal's own stream.
func (c *Context) AppendStream(blocks []*models.Block) ([]models.Ref, error) {
	return c.AppendStreamTo("", blocks)
}

// AppendStreamTo appends blocks to the stream of the target principal (writer role required), attributed to the acting member.
func (c *Context) AppendStreamTo(target string, blocks []*models.Block) ([]models.Ref, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return nil, err
	}
	return sc.AppendStreamBy(c.Writer(target), blocks)
}

// AddTo stores one block in the target principal's store with the given source (writer role required).
func (c *Context) AddTo(target string, b *models.Block, sm models.SourceMeta) (models.Ref, bool, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return 0, false, err
	}
	sm.Writer = c.Writer(target)
	return sc.Add(b, sm)
}

// ForgetUserSource deletes a source from the principal's own store.
func (c *Context) ForgetUserSource(source string) (int, error) { return c.ForgetSourceIn("", source) }

// ForgetSourceIn deletes every block of a source from the target principal's store (writer role required).
func (c *Context) ForgetSourceIn(target, source string) (int, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return 0, err
	}
	return sc.ForgetSource(source)
}

// ForgetRefsIn deletes blocks exactly from the target principal's store (writer role required).
func (c *Context) ForgetRefsIn(target string, refs []models.Ref) (int, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return 0, err
	}
	return sc.ForgetRefs(refs)
}

// GlobalWriter returns the global scope for ingest if the principal holds the global-writer role.
func (c *Context) GlobalWriter() (*Scope, error) {
	if !c.canWriteGl {
		return nil, models.ErrDenied
	}
	return c.m.global, nil
}

// LexSearchAll searches the lexicon of every readable scope of the context (global first, groups, personal last).
func (c *Context) LexSearchAll(q []int32, k int) []models.LexHits {
	var out []models.LexHits
	for _, p := range c.parts {
		if !c.allowed(p) {
			continue
		}
		out = append(out, models.LexHits{Principal: p.pid, Kind: p.sc.kind, Level: p.level, Hits: p.sc.LexSearch(q, k)})
	}
	return out
}
