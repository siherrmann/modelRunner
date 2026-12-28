package brain

import (
	"context"
	"fmt"
	"os"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// EndlessAdmin manages a memory graph directory without a model: statistics, exact deletion of a user, export.
type EndlessAdmin struct {
	dir string
	mgr *store.Manager
}

// OpenEndlessAdmin opens an existing memory graph directory. The tokenizer and dimension it was written for come from its FORMAT file; a directory of
// an older format is refused with a *models.FormatError (there is no converter).
func OpenEndlessAdmin(dir string) (*EndlessAdmin, error) {
	f, err := store.ReadFormat(dir)
	if err != nil {
		return nil, err
	}
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: f.Tokenizer, Dim: f.Dim})
	if err != nil {
		return nil, err
	}
	return &EndlessAdmin{dir: dir, mgr: mgr}, nil
}

// Close closes the manager.
func (a *EndlessAdmin) Close() error { return a.mgr.Close() }

// DeleteConversation deletes a user's stream exactly (blocks, indexes, promoted global blocks, token log, snapshot).
func (a *EndlessAdmin) DeleteConversation(user string) (int, error) {
	n, err := a.mgr.DeleteUser(models.Principal{Roles: []string{models.RoleAdmin}}, user)
	if err != nil {
		return n, err
	}
	return n, os.RemoveAll(store.UserStateDir(a.dir, user))
}

// GlobalStats and UserStats summarise a scope.
func (a *EndlessAdmin) GlobalStats() models.Stats                   { return a.mgr.Global().Stats() }
func (a *EndlessAdmin) UserStats(user string) (models.Stats, error) { return userStats(a.mgr, user) }

// Append feeds already tokenized text to the user's stream without generating anything (history import, synthetic
// conversations): the tokens are stored, no model pass is involved.
func (e *Endless) Append(ctx context.Context, user string, toks []int32) error {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	if len(toks) == 0 {
		return nil
	}
	if err := e.Activate(user); err != nil {
		return err
	}
	return e.session().AppendRaw(toks)
}

// OpenEndlessStatsOf returns the scope statistics of a user's stream.
func OpenEndlessStatsOf(e *Endless, user string) (models.Stats, error) { return userStats(e.mgr, user) }

// userStats summarises the scope of a user's stream.
func userStats(mgr *store.Manager, user string) (models.Stats, error) {
	if user == "" {
		return models.Stats{}, fmt.Errorf("stats: no user: %w", models.ErrDenied)
	}
	c, err := mgr.Context(models.Principal{User: user})
	if err != nil {
		return models.Stats{}, err
	}
	return c.UserScope().Stats(), nil
}

// principalStats summarises the store of a principal ("user:<id>", "group:<id>").
func principalStats(mgr *store.Manager, pid string) (models.Stats, error) {
	sc, err := mgr.PrincipalScope(pid)
	if err != nil {
		return models.Stats{}, err
	}
	return sc.Stats(), nil
}

// Manager exposes the scope manager of the opened directory (principal management without a model).
func (a *EndlessAdmin) Manager() *store.Manager { return a.mgr }

// PrincipalStats summarises the store of a principal ("user:<id>", "group:<id>").
func (a *EndlessAdmin) PrincipalStats(pid string) (models.Stats, error) {
	return principalStats(a.mgr, pid)
}
