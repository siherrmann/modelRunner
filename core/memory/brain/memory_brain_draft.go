package brain

import (
	"github.com/siherrmann/gpuer/core/spec/tree"
)

// memory_brain_draft.go: the Brain as a draft source (the index and its tenants live in memory/caller: caller.Drafter). The Endless hands it the active
// user, the user's stream log and the global memory, and registers itself as the runner's brain drafter.

// EnableDrafting creates the draft index (the tenants are built lazily by the first draft request) and registers the memory as the runner's brain drafter.
func (e *Endless) EnableDrafting() error {
	created, err := e.dr.Enable()
	if err != nil || !created {
		return err
	}
	e.MR.AttachBrain(e)
	return nil
}

// DraftMatch implements BrainDrafter: the continuation tree of the context in the active user's stream and the global scope; the scope with the
// longer matched suffix wins, equal matches are merged.
func (e *Endless) DraftMatch(ctx []int32, budget int) (*tree.Tree, int) {
	return e.dr.DraftMatch(e.user, e.view().StreamLog(), e.mem.Global(), ctx, budget)
}

// Draft returns the draft tree for what follows the context (at most budget nodes): the Brain's speculation source.
func (e *Endless) Draft(ctx []int32, budget int) *tree.Tree {
	return e.dr.Draft(e.user, e.view().StreamLog(), e.mem.Global(), ctx, budget)
}
