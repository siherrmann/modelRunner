package caller

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// seq is n tokens from first on.
func seq(first, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(first + i)
	}
	return out
}

func enabled(t *testing.T) *Drafter {
	t.Helper()
	d := &Drafter{}
	_, err := d.Enable()
	require.NoError(t, err)
	return d
}

func TestUserTenant(t *testing.T) {
	t.Run("stable, distinct and without the name", func(t *testing.T) {
		assert.Equal(t, UserTenant("alice"), UserTenant("alice"))
		assert.NotEqual(t, UserTenant("alice"), UserTenant("bob"))
		assert.NotContains(t, UserTenant("alice"), "alice")
	})
}

func TestDrafter_ObserveUser(t *testing.T) {
	v, _, _ := toyView(t, nil)
	t.Run("tokens said after the tenant was built are drafted, for this user only", func(t *testing.T) {
		d := enabled(t)
		tr, _ := d.DraftMatch("alice", nil, v.Mem.Global(), seq(100, 8), 4)
		require.Zero(t, tr.Len())
		d.ObserveUser("alice", seq(100, 40))
		tr, _ = d.DraftMatch("alice", nil, v.Mem.Global(), seq(100, 8), 4)
		assert.Equal(t, seq(108, 4), tr.Linear(4))
		tr, _ = d.DraftMatch("bob", nil, v.Mem.Global(), seq(100, 8), 4)
		assert.Zero(t, tr.Len())
	})
	t.Run("a disabled drafter ignores it", func(t *testing.T) {
		assert.NotPanics(t, func() { new(Drafter).ObserveUser("alice", seq(1, 4)) })
	})
}

func TestDrafter_ObserveGlobal(t *testing.T) {
	v, _, _ := toyView(t, nil)
	d := enabled(t)
	t.Run("before the first request it is left to the build", func(t *testing.T) {
		d.ObserveGlobal(seq(100, 40))
		tr, _ := d.DraftMatch("", nil, v.Mem.Global(), seq(100, 8), 4)
		assert.Zero(t, tr.Len(), "the build reads the store, which does not hold the document")
	})
	t.Run("afterwards everybody drafts from it", func(t *testing.T) {
		d.ObserveGlobal(seq(100, 40))
		for _, user := range []string{"", "bob"} {
			tr, m := d.DraftMatch(user, nil, v.Mem.Global(), seq(100, 8), 4)
			assert.Equal(t, seq(108, 4), tr.Linear(4))
			assert.Equal(t, 8, m)
		}
	})
}

func TestDrafter_Forget(t *testing.T) {
	v, _, _ := toyView(t, nil)
	t.Run("tokens a rollback removed are not drafted any more", func(t *testing.T) {
		d, log := enabled(t), seq(100, 120)
		tr, _ := d.DraftMatch("alice", log, v.Mem.Global(), log[80:90], 4)
		require.Equal(t, log[90:94], tr.Linear(4))
		d.Forget("alice")
		tr, _ = d.DraftMatch("alice", log[:60], v.Mem.Global(), log[80:90], 4)
		assert.Zero(t, tr.Len())
		tr, _ = d.DraftMatch("alice", log[:60], v.Mem.Global(), log[20:30], 4)
		assert.Equal(t, log[30:34], tr.Linear(4), "what is left is still drafted")
	})
	t.Run("other users are drafted from their log again", func(t *testing.T) {
		d, bob := enabled(t), seq(500, 40)
		d.DraftMatch("alice", seq(100, 40), v.Mem.Global(), seq(100, 8), 4)
		d.DraftMatch("bob", bob, v.Mem.Global(), bob[:8], 4)
		d.Forget("alice")
		tr, _ := d.DraftMatch("bob", bob, v.Mem.Global(), bob[:8], 4)
		assert.Equal(t, bob[8:12], tr.Linear(4))
	})
	t.Run("a user that was never drafted costs nothing", func(t *testing.T) {
		d := enabled(t)
		ix := d.ix
		d.Forget("alice")
		assert.Same(t, ix, d.ix)
		assert.NotPanics(t, func() { new(Drafter).Forget("alice") })
	})
}

func TestDrafter_DraftMatch(t *testing.T) {
	v, _, tok := toyView(t, map[string]string{"doc": wordsUpTo("w", 40)})
	doc := mustEnc(t, tok, wordsUpTo("w", 40))
	t.Run("the stored corpus is drafted without a user", func(t *testing.T) {
		tr, m := enabled(t).DraftMatch("", nil, v.Mem.Global(), doc[4:12], 4)
		assert.Equal(t, doc[12:16], tr.Linear(4))
		assert.Equal(t, 8, m)
	})
	t.Run("equal matches of both scopes are merged", func(t *testing.T) {
		log := append(append([]int32(nil), doc[4:12]...), seq(90000, 10)...)
		tr, _ := enabled(t).DraftMatch("alice", log, v.Mem.Global(), doc[4:12], 16)
		var first []int32
		for _, n := range tr.Nodes {
			if n.Parent == -1 {
				first = append(first, n.Token)
			}
		}
		assert.ElementsMatch(t, []int32{doc[12], 90000}, first)
	})
	t.Run("the scope with the longer matched suffix wins", func(t *testing.T) {
		log := append(append([]int32(nil), doc[8:12]...), seq(90000, 10)...)
		tr, m := enabled(t).DraftMatch("alice", log, v.Mem.Global(), doc[4:12], 4)
		assert.Equal(t, doc[12:16], tr.Linear(4), "eight corpus tokens beat four of the history")
		assert.Equal(t, 8, m)
	})
	t.Run("an unknown context gives no draft", func(t *testing.T) {
		tr, m := enabled(t).DraftMatch("alice", seq(1, 20), v.Mem.Global(), seq(70000, 8), 4)
		assert.Zero(t, tr.Len())
		assert.Zero(t, m)
	})
}

func TestDrafter_Draft(t *testing.T) {
	v, _, _ := toyView(t, nil)
	t.Run("the tree of DraftMatch", func(t *testing.T) {
		tr := enabled(t).Draft("alice", seq(100, 40), v.Mem.Global(), seq(110, 8), 4)
		assert.Equal(t, seq(118, 4), tr.Linear(4))
	})
}
