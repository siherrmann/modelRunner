package brain

import (
	"context"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"math/rand"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Fixtures here are fabricated adapters and users (isolation tests need known identities; there is no real-data equivalent).

func testScopeManager(t *testing.T, dir string) *store.Manager {
	m, err := store.OpenManager(dir, store.Config{Tokenizer: "principal-test"})
	require.NoError(t, err)
	t.Cleanup(func() { m.Close() })
	return m
}

func promoteAdapter(t *testing.T, reg *worker.AdapterRegistry, dir, pid string, rank int, seed int64) *adapter.File {
	f := smallAdapter(rand.New(rand.NewSource(seed)), rank, float64(2*rank))
	p := filepath.Join(dir, "ad-"+pid[len(pid)-3:]+strconv.Itoa(rank)+strconv.FormatInt(seed, 10)+".safetensors")
	require.NoError(t, adapter.Write(p, f))
	role := adapter.PrincipalRole(pid)
	ck, err := reg.Commit(role, p, adapter.Manifest{ModelFingerprint: "fp", Principal: pid, Targets: []string{"attn_q"}}, "m", "test")
	require.NoError(t, err)
	require.NoError(t, reg.ActivateCheckpoint(role, ck.ID, "test"))
	return f
}

func actAs(t *testing.T, e *Endless, user string, groups ...string) error {
	c, err := e.mgr.Context(models.Principal{User: user, Acting: groups})
	if err != nil {
		return err
	}
	e.user, e.uctx, e.acting = user, c, normGroups(groups)
	return e.applyPrincipalAdapters()
}

func TestPrincipalAdapterNeverLoadedForOtherPrincipals(t *testing.T) {
	dir := t.TempDir()
	mgr := testScopeManager(t, filepath.Join(dir, "g"))
	reg := worker.PrincipalAdapterRegistry(filepath.Join(dir, "adapters"), mgr)
	ft := &fakeTarget{rank: 16}
	slots := llm.NewAdapterSlotsFor(ft, "fp")
	e := &Endless{mgr: mgr}
	e.AttachAdapters(slots, reg)
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, mgr.CreatePrincipal(root, "acme", "alice"))
	require.NoError(t, mgr.CreateMember(root, "acme", "bob", models.MemberWriter, true))
	fa := promoteAdapter(t, reg, dir, "user:alice", 4, 1)
	fg := promoteAdapter(t, reg, dir, "group:acme", 4, 2)
	fb := promoteAdapter(t, reg, dir, "user:bob", 4, 3)

	// alice acting as acme: her own + the group's, stacked (rank 8 of 16)
	require.NoError(t, actAs(t, e, "alice", "acme"))
	require.Equal(t, []string{"principal:group:acme", "principal:user:alice"}, slots.PrincipalRoles())
	require.Equal(t, 16, ft.last.Rank()) // composed file is padded to the pool rank
	// alice acting alone: the group adapter is gone from the process, not just disabled
	require.NoError(t, actAs(t, e, "alice"))
	require.Equal(t, []string{"principal:user:alice"}, slots.PrincipalRoles())
	require.Equal(t, ft.rank, ft.last.Rank())
	// bob (member of acme) acting as nothing: only his own adapter; alice's tensors are not in the composed file
	require.NoError(t, actAs(t, e, "bob"))
	require.Equal(t, []string{"principal:user:bob"}, slots.PrincipalRoles())
	require.Equal(t, ft.rank, ft.last.Rank())
	require.Equal(t, fb.Tensors["blk.0.attn_q.lora_A"].Data[:4], ft.last.Tensors["blk.0.attn_q.lora_A"].Data[:4])
	require.NotEqual(t, fa.Tensors["blk.0.attn_q.lora_A"].Data[:4], ft.last.Tensors["blk.0.attn_q.lora_A"].Data[:4])
	// carol is not a member: she cannot even act as the group
	require.ErrorIs(t, actAs(t, e, "carol", "acme"), models.ErrDenied)
	// bob acting as acme sees the group adapter; after his removal the SAME context drops it at the next request
	require.NoError(t, actAs(t, e, "bob", "acme"))
	require.Equal(t, []string{"principal:group:acme", "principal:user:bob"}, slots.PrincipalRoles())
	require.NoError(t, mgr.DeleteMember(root, "acme", "bob"))
	require.NoError(t, e.applyPrincipalAdapters())
	require.Equal(t, []string{"principal:user:bob"}, slots.PrincipalRoles())
	_ = fg
	// rank budget: with a 6-rank pool and two 4-rank adapters the more specific (personal) one wins
	ft.rank = 6
	require.NoError(t, mgr.CreateMember(root, "acme", "bob", models.MemberReader, true))
	require.NoError(t, actAs(t, e, "bob", "acme"))
	for _, si := range slots.Info() {
		if si.Role == "principal:group:acme" {
			require.False(t, si.Enabled, "least specific adapter skipped when the pool is full")
		}
	}
	// a principal without an adapter: nothing installed, no composed file
	require.NoError(t, actAs(t, e, "dave"))
	require.Empty(t, slots.PrincipalRoles())
}

func TestPrincipalAdapterDeletedWithPrincipal(t *testing.T) {
	dir := t.TempDir()
	mgr := testScopeManager(t, filepath.Join(dir, "g"))
	reg := worker.PrincipalAdapterRegistry(filepath.Join(dir, "adapters"), mgr)
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, mgr.CreatePrincipal(root, "lab", "alice"))
	promoteAdapter(t, reg, dir, "group:lab", 4, 5)
	_, _, ok := reg.Active(adapter.PrincipalRole("group:lab"))
	require.True(t, ok)
	_, err := mgr.DeletePrincipal(root, "lab")
	require.NoError(t, err)
	_, _, ok = reg.Active(adapter.PrincipalRole("group:lab"))
	require.False(t, ok, "the group's adapters live in its state directory and go with it")
}

// ---- the text reader acting as principals (tiny model; fabricated words are unavoidable: the tests need known content per principal) ----

func TestEndlessTextTinyPrincipals(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessTextTinyPrincipalsRun(t, plat) })
	}
}

func hasPrincipal(rs []models.Result, pid string) bool {
	for _, r := range rs {
		if r.Principal == pid {
			return true
		}
	}
	return false
}

func endlessTextTinyPrincipalsRun(t *testing.T, plat gpuer.Platform) {
	e, _ := tinyTextMemory(t, plat, t.TempDir(), 0)
	defer e.Close()
	ctx := context.Background()
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	m := e.Manager()
	require.NoError(t, m.CreatePrincipal(root, "acme", "alice"))
	require.NoError(t, m.CreatePrincipal(root, "other", "carol"))
	require.NoError(t, m.CreateMember(root, "acme", "bob", models.MemberWriter, true))
	require.NoError(t, m.CreateMember(root, "other", "alice", models.MemberReader, true))
	docAcme := models.Document{ID: "acmedoc", Version: 1, Text: strings.Repeat(tinyWord(40, 21), 12), Meta: map[string]string{"title": "acmedoc"}}
	docOther := models.Document{ID: "otherdoc", Version: 1, Text: strings.Repeat(tinyWord(40, 22), 12), Meta: map[string]string{"title": "otherdoc"}}
	st, err := e.IngestPrincipal(ctx, "alice", "acme", []models.Document{docAcme})
	require.NoError(t, err)
	require.Greater(t, st.NewBlocks, 1)
	_, err = e.IngestPrincipal(ctx, "bob", "other", []models.Document{docOther})
	require.ErrorIs(t, err, models.ErrDenied, "bob is no member of other")
	_, err = e.IngestPrincipal(ctx, "alice", "other", []models.Document{docOther})
	require.ErrorIs(t, err, models.ErrDenied, "alice is only a reader of other")
	_, err = e.IngestPrincipal(ctx, "carol", "other", []models.Document{docOther})
	require.NoError(t, err)

	ask := func(user string, groups []string, q string) ChatResult {
		r, err := e.Chat(ctx, user, q, ChatOptions{MaxTokens: 2, Ephemeral: true, Groups: groups})
		require.NoError(t, err)
		return r
	}
	qa, qo := tinyWord(40, 21), tinyWord(40, 22)
	// alice acting as acme retrieves the group's document (Kind Group, principal recorded), acting alone she does not
	r := ask("alice", []string{"acme"}, qa)
	require.True(t, r.Probed)
	require.NotEmpty(t, e.last.Results)
	require.Equal(t, models.Group, e.last.Results[0].Kind)
	require.Equal(t, "group:acme", e.last.Results[0].Principal)
	r = ask("alice", []string{}, qa)
	require.False(t, r.Probed, "acting alone alice does not see the group's content")
	// union of her groups: acme + other (reader), each document only through its own group
	r = ask("alice", []string{"acme", "other"}, qo)
	require.True(t, r.Probed)
	require.True(t, hasPrincipal(e.last.Results[:min(3, len(e.last.Results))], "group:other"), "the best candidates include the other group's document")
	ask("alice", []string{"acme"}, qo)
	require.False(t, hasPrincipal(e.last.Results, "group:other"), "other's content needs acting as other")
	// bob: acme yes, other never
	r = ask("bob", []string{"acme"}, qa)
	require.True(t, r.Probed)
	_, err = e.Chat(ctx, "bob", qo, ChatOptions{MaxTokens: 2, Ephemeral: true, Groups: []string{"other"}})
	require.ErrorIs(t, err, models.ErrDenied)
	// dave is nobody
	_, err = e.Chat(ctx, "dave", qa, ChatOptions{MaxTokens: 2, Ephemeral: true, Groups: []string{"acme"}})
	require.ErrorIs(t, err, models.ErrDenied)
	r = ask("dave", []string{}, qa)
	require.False(t, r.Probed)
	// share: bob's exchange is written into acme (attributed to bob) and found by alice acting as acme, not by alice acting alone
	say, reply := tinyWord(30, 31), tinyWord(20, 32)
	_, err = e.Chat(ctx, "bob", say, ChatOptions{MaxTokens: 2, Groups: []string{"acme"}, ShareTo: []string{"acme"}})
	require.NoError(t, err)
	r = ask("alice", []string{"acme"}, say)
	require.True(t, r.Probed)
	require.Equal(t, "group:acme", e.last.Results[0].Principal)
	_ = reply
	acme, _ := m.PrincipalScope("acme")
	bobID := m.MemberID("bob")
	n := 0
	require.NoError(t, acme.Provenance(func(p models.ProvRec) bool {
		if p.Member == bobID {
			n++
		}
		return true
	}))
	require.Greater(t, n, 0, "bob's shared units are attributed to him")
	// a reader cannot share
	_, err = e.Chat(ctx, "alice", say, ChatOptions{MaxTokens: 2, Ephemeral: false, Groups: []string{"other"}, ShareTo: []string{"other"}})
	require.ErrorIs(t, err, models.ErrDenied)
	// removal revokes at once: bob keeps the acting set of the open context, but the group is invisible from the next turn
	require.NoError(t, e.ActivateAs("bob", []string{"acme"}))
	require.Equal(t, []string{"group:acme"}, e.Acting())
	require.NoError(t, m.DeleteMember(root, "acme", "bob"))
	r = ask("bob", nil, qa)
	require.False(t, r.Probed, "removed member no longer sees the group")
	// stats per principal
	ps, err := e.PrincipalStats("group:acme")
	require.NoError(t, err)
	require.Greater(t, ps.Blocks, int64(2))
}

func Test_normGroups(t *testing.T) {
	t.Run("names become ids, blanks and doubles go", func(t *testing.T) {
		assert.Equal(t, []string{"group:crew", "group:lab"}, normGroups([]string{" crew ", "", "group:crew", "lab"}))
		assert.Empty(t, normGroups(nil))
	})
}

func Test_sameStrings(t *testing.T) {
	t.Run("compares length, content and order", func(t *testing.T) {
		assert.True(t, sameStrings(nil, []string{}))
		assert.True(t, sameStrings([]string{"a", "b"}, []string{"a", "b"}))
		assert.False(t, sameStrings([]string{"a", "b"}, []string{"b", "a"}))
		assert.False(t, sameStrings([]string{"a"}, []string{"a", "b"}))
	})
}

func TestEndless_ActivateAs(t *testing.T) {
	t.Run("switching the groups keeps the stream", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		require.NoError(t, e.AppendTurns("bob", [][2]string{{"hello", "world"}}))
		log := append([]int32(nil), e.streamLog()...)
		require.NoError(t, e.ActivateAs("bob", []string{"crew"}))
		assert.Equal(t, []string{"group:crew"}, e.Acting())
		assert.Equal(t, log, e.streamLog())
		require.NoError(t, e.ActivateAs("bob", nil))
		assert.Empty(t, e.Acting())
	})
	t.Run("a refused group leaves the active context as it was", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		require.NoError(t, e.Activate("alice"))
		assert.ErrorIs(t, e.ActivateAs("alice", []string{"crew"}), models.ErrDenied)
		assert.Equal(t, "alice", e.ActingUser())
		assert.Empty(t, e.Acting())
	})
	t.Run("a new user may not act as a foreign group either", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		assert.ErrorIs(t, e.ActivateAs("carol", []string{"crew"}), models.ErrDenied)
		assert.Empty(t, e.ActingUser())
	})
	t.Run("without the structure index the groups still act", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		e.Struct = false
		require.NoError(t, e.ActivateAs("bob", []string{"crew"}))
		assert.Nil(t, e.mem.CachedGroup("group:crew"))
		assert.Equal(t, []string{"group:crew", "user:bob"}, e.actingPrincipals())
	})
}

func TestEndless_IngestPrincipal(t *testing.T) {
	doc := []models.Document{{ID: "doc", Version: 1, Text: tinyWord(300, 9)}}
	t.Run("a member writes, a stranger does not", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		_, err := e.IngestPrincipal(context.Background(), "mallory", "crew", doc)
		assert.ErrorIs(t, err, models.ErrDenied)
		in, err := e.IngestPrincipal(context.Background(), "bob", "crew", doc)
		require.NoError(t, err)
		st, err := e.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Equal(t, int64(in.NewBlocks), st.Blocks)
		assert.Positive(t, st.Blocks)
	})
	t.Run("an unknown group is an error", func(t *testing.T) {
		_, err := tinyMemory(t).IngestPrincipal(context.Background(), "bob", "none", doc)
		assert.Error(t, err)
	})
}

func TestEndless_IngestOwn(t *testing.T) {
	doc := []models.Document{{ID: "doc", Version: 1, Text: tinyWord(300, 9)}}
	t.Run("nobody active is an error", func(t *testing.T) {
		_, err := tinyMemory(t).IngestOwn(context.Background(), doc)
		assert.ErrorContains(t, err, "no active user")
	})
	t.Run("the blocks are in the personal store, not in the global one", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Activate("alice"))
		in, err := e.IngestOwn(context.Background(), doc)
		require.NoError(t, err)
		require.Positive(t, in.NewBlocks)
		st, err := e.PrincipalStats("user:alice")
		require.NoError(t, err)
		assert.Equal(t, int64(in.NewBlocks), st.Blocks)
		assert.Zero(t, e.Manager().Global().Stats().Blocks)
	})
}
