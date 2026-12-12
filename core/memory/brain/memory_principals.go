package brain

import (
	"context"
	"errors"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// memory_principals.go: principals in the Brain (see core/memory/store/principal.go). A request acts as a user (the personal
// principal, whose endless conversation stream is the hot context) and optionally as groups: their stores join the retrieval next to
// the global scope, ordered by specificity; writes go to ONE explicit target (the user's own stream by default; `Share` /
// `IngestPrincipal` write units into a group the user has the writer role in). The text reader supports groups; the experimental KV
// reader (OpenEndless) acts as user + global only.

func normGroups(g []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, x := range g {
		x = strings.TrimSpace(x)
		if x == "" {
			continue
		}
		p := store.NormPrincipal(x)
		if !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	return out
}

func sameStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ActivateAs makes user the active stream acting as the given group principals (ids "group:x" or bare names; the user must be a member
// of each). Switching only the acting set of the active user keeps the stream and prefix cache.
func (e *Endless) ActivateAs(user string, groups []string) error {
	return e.activateTextAs(user, groups, true)
}

// Acting returns the group principals the active context acts as.
func (e *Endless) Acting() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]string(nil), e.acting...)
}

// ActingUser is the active user.
func (e *Endless) ActingUser() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.user
}

// Context returns the request context of the active user (nil when none is active).
func (e *Endless) Context() *store.Context {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.uctx
}

// setupGroupSides builds the structure sides of the acting groups (once per process and group).
func (e *Endless) setupGroupSides() error {
	if !e.Struct {
		return nil
	}
	for _, pid := range e.acting {
		if _, err := e.mem.Group(e.uctx, pid); err != nil {
			return err
		}
	}
	return nil
}

// PrincipalStats summarises the store of a principal.
func (e *Endless) PrincipalStats(pid string) (models.Stats, error) { return principalStats(e.mgr, pid) }

// Share writes one exchange as units into the target principal (a group the active user has the writer role in), attributed to the
// active user. The structure side of the target is updated.
func (e *Endless) Share(target, u, a string) error {
	return e.session().Share(target, u, a, e.Struct)
}

// IngestPrincipal weaves documents into a principal's store (tokens only, no model involved) as the given user (writer role). target
// "global" needs the global-writer role and is what IngestGlobal does.
func (e *Endless) IngestPrincipal(ctx context.Context, actor, target string, docs []models.Document) (models.IngestStats, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	pid := store.NormPrincipal(target)
	c, err := e.mgr.Context(models.Principal{User: actor, Roles: e.Cfg.Roles, Acting: []string{pid}})
	if err != nil {
		return models.IngestStats{}, err
	}
	if _, err := c.ScopeOf(pid); err != nil {
		return models.IngestStats{}, err
	}
	// make sure the structure side exists and hooks the ingest
	if e.Struct {
		if _, err := e.mem.Group(c, pid); err != nil {
			return models.IngestStats{}, err
		}
	}
	return e.fill.IngestInto(c, pid, docs)
}

// IngestOwn weaves documents into the personal store of the active user (tokens only): content the user owns, which the learning cycle cuts its own
// units (next text, cloze) from.
func (e *Endless) IngestOwn(ctx context.Context, docs []models.Document) (models.IngestStats, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	c := e.Context()
	if c == nil {
		return models.IngestStats{}, errors.New("endless memory: no active user")
	}
	return e.fill.IngestInto(c, "", docs)
}
