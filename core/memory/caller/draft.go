package caller

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"sync"

	"github.com/siherrmann/gpuer/core/spec/draftindex"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// draft.go: the Brain as a draft source (ex brain/memory_brain_draft.go). The token streams the memory stores (the user's stream, the global corpus blocks)
// ARE the data of a draft index (gpuer/core/spec/draftindex: suffix automaton hot tier, one tenant per scope). Nothing is persisted twice: the index lives in
// RAM and is built LAZILY from the stored token logs by the first draft request of a tenant (store/2: opening a memory or activating a user costs no
// O(tokens) pass; "time to first draft" is where the cost shows). Until a tenant is built, Observe skips it - the build reads the log, which already
// contains what Observe would have added; from then on Observe feeds it incrementally (chat turns, history import, global ingest).

// GlobalTenant is the draft-index tenant of the global corpus.
const GlobalTenant = "brain-global"

// UserTenant is the draft-index tenant of a user's stream.
func UserTenant(user string) string {
	h := sha256.Sum256([]byte(user))
	return "brain-u-" + hex.EncodeToString(h[:6])
}

// Drafter is the draft index of the Brain.
type Drafter struct {
	mu     sync.Mutex
	ix     *draftindex.Index
	loaded map[string]bool // user tenants built from the stored logs
	global bool            // the global tenant is built
}

// newDraftIndex opens an empty draft index that lives in memory.
func newDraftIndex() (*draftindex.Index, error) {
	return draftindex.Open(draftindex.Options{MemoryCold: true, HotCap: 1 << 22, Synchronous: true})
}

// Enable creates the draft index; created is false when it already existed.
func (d *Drafter) Enable() (created bool, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ix != nil {
		return false, nil
	}
	ix, err := newDraftIndex()
	if err != nil {
		return false, err
	}
	d.ix, d.loaded, d.global = ix, map[string]bool{}, false
	return true, nil
}

// ObserveUser feeds tokens of the active user's stream to the draft index.
func (d *Drafter) ObserveUser(user string, tokens []int32) {
	d.mu.Lock()
	ix, built := d.ix, d.loaded[user]
	d.mu.Unlock()
	if ix != nil && user != "" && built {
		ix.Ingest(UserTenant(user), tokens)
	}
}

// ObserveGlobal feeds a global document to the draft index.
func (d *Drafter) ObserveGlobal(tokens []int32) {
	d.mu.Lock()
	ix, built := d.ix, d.global
	d.mu.Unlock()
	if ix != nil && built {
		ix.Ingest(GlobalTenant, tokens)
	}
}

// Forget drops everything drafted from user (after a rollback of that user's store). The index cannot remove tokens, so an empty one takes its place; the
// next draft request rebuilds the tenants it needs from the stored logs. Without a new index nothing is drafted.
func (d *Drafter) Forget(user string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.loaded[user] {
		return
	}
	d.ix, _ = newDraftIndex()
	d.loaded, d.global = map[string]bool{}, false
}

// ensure builds the tenants the first draft request needs: the active user's from its stored stream log and the global one from the blocks of the
// global scope (once per process and tenant).
func (d *Drafter) ensure(user string, userLog []int32, global *store.Memory) {
	d.mu.Lock()
	ix := d.ix
	needUser := ix != nil && user != "" && !d.loaded[user]
	needGlobal := ix != nil && !d.global
	if needUser {
		d.loaded[user] = true
	}
	if needGlobal {
		d.global = true
	}
	d.mu.Unlock()
	if needUser && len(userLog) > 0 {
		ix.Ingest(UserTenant(user), userLog)
	}
	if needGlobal {
		sn := global.LexView()
		_ = sn.EachLexBlock(func(_ models.Ref, toks []int32) { ix.Ingest(GlobalTenant, toks) })
		sn.Close()
	}
}

// DraftMatch is the continuation tree of the context in the user's stream (userLog, tenant of user) and the global scope; the scope with the longer matched
// suffix wins, equal matches are merged. The second result is the length of the matched suffix.
func (d *Drafter) DraftMatch(user string, userLog []int32, global *store.Memory, ctx []int32, budget int) (*tree.Tree, int) {
	d.ensure(user, userLog, global)
	d.mu.Lock()
	ix := d.ix
	d.mu.Unlock()
	if ix == nil {
		return nil, 0
	}
	var tu, tg *tree.Tree
	var mu, mg int
	if user != "" {
		tu, mu, _ = ix.ProposeWithMatch(context.Background(), draftindex.SessionID{Tenant: UserTenant(user), ID: "q"}, ctx, budget)
	}
	tg, mg, _ = ix.ProposeWithMatch(context.Background(), draftindex.SessionID{Tenant: GlobalTenant, ID: "q"}, ctx, budget)
	switch {
	case tu.Len() == 0 && tg.Len() == 0:
		return nil, 0
	case tg.Len() == 0 || mu > mg && tu.Len() > 0:
		return tu, mu
	case tu.Len() == 0 || mg > mu:
		return tg, mg
	}
	return tree.Merge(budget, tu, tg), mu
}

// Draft returns the draft tree for what follows the context (at most budget nodes): the Brain's speculation source.
func (d *Drafter) Draft(user string, userLog []int32, global *store.Memory, ctx []int32, budget int) *tree.Tree {
	t, _ := d.DraftMatch(user, userLog, global, ctx, budget)
	return t
}
