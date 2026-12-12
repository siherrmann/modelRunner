package brain

import (
	"context"

	"github.com/siherrmann/modelrunner/core/memory/filler"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// The ONE way text enters the text store: SyncAtoms(want) like headstore.Sync(want) (logic: filler/atoms.go; feeder: the miner, `kb memory sync`).

// SyncAtoms makes the given scopes hold exactly the atoms of want (idempotent; what was synced before into these scopes and is missing now is taken back; other scopes are not touched).
func (e *Endless) SyncAtoms(ctx context.Context, actor string, scopes []string, want []models.SourceAtom) (models.AtomSyncReport, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	prep := func(c *store.Context, pid string) error {
		if !e.Struct {
			return nil
		}
		_, err := e.mem.Group(c, pid)
		return err
	}
	return e.fill.SyncAtoms(ctx, filler.AtomTarget{Dir: e.Cfg.Dir, Actor: actor, Roles: e.Cfg.Roles, Scopes: scopes, Prepare: prep}, want)
}
