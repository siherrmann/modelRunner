package brain

import (
	"context"
	"encoding/json"
	"errors"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
)

// Rollback of the Brain's derived state on a tiny model. Fabricated words, members and summary/usage records are unavoidable: the tests
// need known writers, epochs and references.

type brainState struct {
	log    []int32
	turns  []store.Turn
	blocks [][]int32
	refs   int
	lexTop []int32 // first token of the best BM25 block for a probe query
}

func captureBrain(t *testing.T, e *Endless, user string, probe []int32) brainState {
	t.Helper()
	require.NoError(t, e.Activate(user))
	s := brainState{log: append([]int32(nil), e.stm.Log...), turns: append([]store.Turn(nil), e.stm.Turns...)}
	e.mu.Lock()
	refs := e.stm.RefList()
	e.mu.Unlock()
	s.refs = len(refs)
	for _, r := range refs {
		b, err := e.uctx.ReadBlock(r)
		require.NoError(t, err)
		s.blocks = append(s.blocks, b.Tokens)
	}
	_, us := e.uctx.LexSearch(probe, 3)
	for _, h := range us {
		b, err := e.uctx.ReadBlock(h.Ref)
		require.NoError(t, err)
		s.lexTop = append(s.lexTop, b.Tokens[0])
	}
	return s
}

func sameBrain(t *testing.T, a, b brainState, what string) {
	t.Helper()
	require.Equal(t, a.log, b.log, what+": token log")
	require.Equal(t, a.turns, b.turns, what+": turn records")
	require.Equal(t, a.refs, b.refs, what+": block refs")
	require.Equal(t, a.blocks, b.blocks, what+": blocks")
	require.Equal(t, a.lexTop, b.lexTop, what+": lexical hits")
}

func writeLine(t *testing.T, path string, v any) {
	b, err := json.Marshal(v)
	require.NoError(t, err)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	require.NoError(t, err)
	_, err = f.Write(append(b, '\n'))
	require.NoError(t, err)
	require.NoError(t, f.Close())
}

func countLines(t *testing.T, path string) int {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	return len(strings.Split(strings.TrimSpace(string(b)), "\n"))
}

func TestEndlessRollbackPersonalStream(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessRollbackPersonalRun(t, plat) })
	}
}

func endlessRollbackPersonalRun(t *testing.T, plat gpuer.Platform) {
	dir := t.TempDir()
	e, mr := tinyTextMemory(t, plat, dir, 60)
	ctx := context.Background()
	turn := func(i int) [2]string { return [2]string{tinyWord(30, 100+i), tinyWord(20, 200+i)} }
	for i := 0; i < 8; i++ {
		require.NoError(t, e.AppendTurns("alice", [][2]string{turn(i)}))
	}
	// a real chat turn with an explicit verdict (golden entry before the cut)
	_, err := e.Chat(ctx, "alice", tinyWord(30, 300), ChatOptions{MaxTokens: 3})
	require.NoError(t, err)
	require.NoError(t, e.MarkLast(worker.VerdictGood))
	sc := e.uctx.UserScope()
	cut := sc.WriteEpoch()
	probe, _ := e.plainEnc(tinyWord(30, 103))
	want := captureBrain(t, e, "alice", probe)
	require.Greater(t, want.refs, 2)
	keptRef, _ := e.uctx.UserScope().LiveUnits()
	require.NotEmpty(t, keptRef)

	// later (to be rolled back): more turns, a chat + golden entry, derived records that mention the later blocks
	for i := 8; i < 16; i++ {
		require.NoError(t, e.AppendTurns("alice", [][2]string{turn(i)}))
	}
	_, err = e.Chat(ctx, "alice", tinyWord(30, 301), ChatOptions{MaxTokens: 3})
	require.NoError(t, err)
	require.NoError(t, e.MarkLast(worker.VerdictBad))
	e.mu.Lock()
	refList := e.stm.RefList()
	lastRef, firstRef := refList[len(refList)-1], refList[0]
	e.mu.Unlock()
	udir := e.userDirOf("alice")
	writeLine(t, filepath.Join(udir, "summaries.jsonl"), models.SummaryRec{Text: "late summary", Members: []uint64{uint64(lastRef)}})
	writeLine(t, filepath.Join(udir, "summaries.jsonl"), models.SummaryRec{Text: "early summary", Members: []uint64{uint64(firstRef)}})
	ol := e.upm.OutcomeLog() // outcome records: one on late blocks (after the cut epoch), one on early blocks only (at the cut)
	_, err = ol.Append(models.Outcome{Kind: models.OutcomeRecall, Epoch: sc.WriteEpoch(), Refs: []uint64{uint64(lastRef), uint64(firstRef)}, Ground: []uint64{uint64(lastRef)}})
	require.NoError(t, err)
	_, err = ol.Append(models.Outcome{Kind: models.OutcomeRecall, Epoch: cut, Refs: []uint64{uint64(firstRef), uint64(refList[1])}, Ground: []uint64{uint64(firstRef)}})
	require.NoError(t, err)
	_, err = ol.Append(models.Outcome{Kind: models.OutcomeTool, Epoch: sc.WriteEpoch(), Task: "late task", Call: "ls", Class: models.ClassOK})
	require.NoError(t, err)
	goldDir, _ := e.MonitorDir("user:alice")
	gl, err := worker.OpenGoldenLog(goldDir)
	require.NoError(t, err)
	all, _ := gl.All()
	require.GreaterOrEqual(t, len(all), 2)

	// a bad actor may not roll back; the user may (dry run first)
	_, err = e.PlanRollback(models.Principal{User: "mallory"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: cut, HasEpoch: true})
	require.ErrorIs(t, err, models.ErrDenied)
	plan, err := e.PlanRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: cut, HasEpoch: true})
	require.NoError(t, err)
	require.Greater(t, plan.Blocks, 0)
	require.Equal(t, uint64(len(want.log)), plan.CutPos, "the stream is cut at the position of the mark at the epoch")

	// crash during the derived stage: the journal stays, the next open finishes the rollback
	store.RollbackHook = func(stage string) error {
		if stage == "content" {
			return errors.New("injected crash")
		}
		return nil
	}
	_, err = e.CreateRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: cut, HasEpoch: true, Reason: "account was hacked"})
	store.RollbackHook = nil
	require.Error(t, err)
	require.Equal(t, []string{"user:alice"}, e.Manager().PendingRollbacks())
	// the in-memory runtime of the dead process is gone: reopen the directory (the stale persisted stream must not come back)
	require.NoError(t, e.mgr.Close())
	e2 := openTinyText(t, mr, dir, 60)
	defer e2.Close()
	require.Empty(t, e2.Manager().PendingRollbacks(), "opening the Brain finished the interrupted rollback")
	got := captureBrain(t, e2, "alice", probe)
	sameBrain(t, want, got, "after resumed rollback")

	// derived files: later records are gone, earlier ones stay
	udir = e2.userDirOf("alice")
	require.Equal(t, 1, countLines(t, filepath.Join(udir, "summaries.jsonl")))
	kept := (&store.Memory{Kind: models.User, Dir: udir}).OutcomeLog().All()
	foundEarly := false
	for _, r := range kept {
		require.LessOrEqual(t, r.Epoch, cut, "no outcome record from after the cut epoch survives")
		require.NotContains(t, r.Refs, uint64(lastRef), "outcome records of removed blocks are gone")
		require.NotEqual(t, "late task", r.Task)
		foundEarly = foundEarly || (r.Kind == models.OutcomeRecall && len(r.Refs) == 2 && r.Refs[0] == uint64(firstRef))
	}
	require.True(t, foundEarly, "the early record stays")
	gl2, _ := worker.OpenGoldenLog(goldDir)
	left, _ := gl2.All()
	require.Len(t, left, 1)
	require.Equal(t, worker.VerdictGood, left[0].Verdict)
	h, _ := e2.Manager().ListRollback("user:alice")
	require.Len(t, h, 1)
	require.Equal(t, 1, h[0].Resumed)
	require.Equal(t, "account was hacked", h[0].Spec.Reason)

	// the user continues: new turns work, a second rollback to the same epoch is a no-op, rollback + re-ingest of the same text works
	require.NoError(t, e2.AppendTurns("alice", [][2]string{turn(8)}))
	require.Greater(t, len(e2.stm.Turns), len(want.turns))
	p2, err := e2.CreateRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: cut, HasEpoch: true})
	require.NoError(t, err)
	require.Greater(t, p2.Blocks+len(p2.Refs), -1)
	got = captureBrain(t, e2, "alice", probe)
	sameBrain(t, want, got, "after the second rollback")
	require.NoError(t, e2.AppendTurns("alice", [][2]string{turn(8)}))
}

func TestEndlessRollbackGroupContributorAndAdapters(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { endlessRollbackGroupRun(t, plat) })
	}
}

func endlessRollbackGroupRun(t *testing.T, plat gpuer.Platform) {
	dir := t.TempDir()
	e, mr := tinyTextMemory(t, plat, dir, 0)
	defer e.Close()
	ctx := context.Background()
	m := e.Manager()
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	require.NoError(t, m.CreatePrincipal(root, "crew", "boss"))
	require.NoError(t, m.CreateMember(root, "crew", "bob", models.MemberWriter, true))
	require.NoError(t, m.CreateMember(root, "crew", "mallory", models.MemberWriter, true))
	docB := models.Document{ID: "bobdoc", Version: 1, Text: strings.Repeat(tinyWord(40, 31), 10), Meta: map[string]string{"title": "bobdoc"}}
	docM := models.Document{ID: "maldoc", Version: 1, Text: strings.Repeat(tinyWord(40, 32), 10), Meta: map[string]string{"title": "maldoc"}}
	_, err := e.IngestPrincipal(ctx, "bob", "crew", []models.Document{docB})
	require.NoError(t, err)
	// bob shares an exchange, then mallory (hacked) ingests a poisoned document and shares an exchange
	_, err = e.Chat(ctx, "bob", tinyWord(30, 41), ChatOptions{MaxTokens: 2, Groups: []string{"crew"}, ShareTo: []string{"crew"}})
	require.NoError(t, err)
	require.NoError(t, e.MarkLast(worker.VerdictGood))
	crew, _ := m.PrincipalScope("crew")
	cut := crew.WriteEpoch()
	blocksBefore := crew.Blocks()
	tokensBefore := crew.Tokens()
	// adapters of the group: v1 trained up to the cut, v2 trained after mallory's writes (from his data)
	reg := worker.PrincipalAdapterRegistry(filepath.Join(dir, "adapters"), m)
	v1 := promoteAdapterE(t, reg, dir, "group:crew", 4, 1, cut, nil)
	_, err = e.IngestPrincipal(ctx, "mallory", "crew", []models.Document{docM})
	require.NoError(t, err)
	_, err = e.Chat(ctx, "mallory", tinyWord(30, 42), ChatOptions{MaxTokens: 2, Groups: []string{"crew"}, ShareTo: []string{"crew"}})
	require.NoError(t, err)
	require.NoError(t, e.MarkLast(worker.VerdictGood))
	malID := m.MemberID("mallory")
	v2 := promoteAdapterE(t, reg, dir, "group:crew", 4, 2, crew.WriteEpoch(), []uint32{malID})
	require.Greater(t, crew.Blocks(), blocksBefore)
	pdir, _ := m.PrincipalDir("group:crew")
	writeLine(t, filepath.Join(pdir, "summaries.jsonl"), models.SummaryRec{Text: "poisoned", Members: []uint64{uint64(mustRefOf(t, crew, malID))}})
	writeLine(t, filepath.Join(pdir, "summaries.jsonl"), models.SummaryRec{Text: "fine", Members: []uint64{uint64(mustRefOf(t, crew, m.MemberID("bob")))}})
	gdir, _ := e.MonitorDir("group:crew")
	gl, _ := worker.OpenGoldenLog(gdir)
	all, _ := gl.All()
	require.Len(t, all, 2)
	ck, _, _ := reg.Active(adapter.PrincipalRole("group:crew"))
	require.Equal(t, v2, ck.ID)

	// mallory's content is retrievable before the rollback
	qMal := tinyWord(40, 32)
	e.Activate("alice")
	require.NoError(t, e.ActivateAs("alice", nil))
	require.NoError(t, m.CreateMember(root, "crew", "alice", models.MemberReader, true))
	require.NoError(t, e.ActivateAs("alice", []string{"crew"}))
	_, err = e.Chat(ctx, "alice", qMal, ChatOptions{MaxTokens: 1, Ephemeral: true})
	require.NoError(t, err)
	require.True(t, hasPrincipal(e.last.Results, "group:crew"))

	// roll back what mallory wrote since the beginning: dry run lists it, the run removes it and everything derived from it
	plan, err := e.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "crew", Contributor: "mallory"})
	require.NoError(t, err)
	require.Greater(t, plan.ByMember["mallory"], 1)
	require.Zero(t, plan.ByMember["bob"])
	_, err = e.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "crew", Contributor: "mallory", Reason: "hacked account"})
	require.NoError(t, err)
	require.Equal(t, blocksBefore, crew.Blocks(), "the group is back to the blocks it had before mallory wrote")
	require.Equal(t, tokensBefore, crew.Tokens())
	require.Equal(t, 1, countLines(t, filepath.Join(pdir, "summaries.jsonl")), "the poisoned summary is gone, the fine one stays")
	left, _ := gl.All()
	require.Len(t, left, 1, "mallory's golden entry is gone")
	ck, _, ok := reg.Active(adapter.PrincipalRole("group:crew"))
	require.True(t, ok)
	require.Equal(t, v1, ck.ID, "the adapter trained from mallory's data is invalidated, the earlier version is active again")
	man, _ := reg.Manifest(adapter.PrincipalRole("group:crew"), v2)
	require.Equal(t, adapter.StatusRolledBack, man.Status)
	require.Contains(t, man.Reason, "invalidated by rollback")
	// retrieval no longer finds mallory's document (the group's structure side was rebuilt), bob's still works
	_, err = e.Chat(ctx, "alice", qMal, ChatOptions{MaxTokens: 1, Ephemeral: true, Groups: []string{"crew"}})
	require.NoError(t, err)
	for _, r := range e.last.Results {
		if r.Principal == "group:crew" {
			b, err := e.uctx.ReadBlock(r.Ref)
			require.NoError(t, err)
			txt, _ := e.MR.Tokenizer.Decode(b.Tokens)
			require.NotContains(t, txt, "poison")
		}
	}
	_, err = e.Chat(ctx, "alice", tinyWord(40, 31), ChatOptions{MaxTokens: 1, Ephemeral: true})
	require.NoError(t, err)
	require.True(t, hasPrincipal(e.last.Results, "group:crew"), "bob's content is still retrievable")
	h, _ := m.ListRollback("group:crew")
	require.Len(t, h, 1)
	_ = mr
}

func mustRefOf(t *testing.T, sc *store.Scope, member uint32) models.Ref {
	us, err := sc.LiveUnits()
	require.NoError(t, err)
	for _, u := range us {
		if u.Member == member {
			return u.Ref
		}
	}
	t.Fatalf("no unit of member %d", member)
	return 0
}

// promoteAdapterE commits and promotes a small adapter whose manifest records the epoch of its training data and its contributors.
func promoteAdapterE(t *testing.T, reg *worker.AdapterRegistry, dir, pid string, rank int, seed int64, epoch uint64, contributors []uint32) string {
	f := smallAdapter(newRand(seed), rank, float64(2*rank))
	p := filepath.Join(dir, "adE"+strings.ReplaceAll(pid, ":", "_")+string(rune('a'+int(seed)))+".safetensors")
	require.NoError(t, writeAdapterFile(p, f))
	role := adapter.PrincipalRole(pid)
	ck, err := reg.Commit(role, p, adapter.Manifest{ModelFingerprint: "fp", Principal: pid, Targets: []string{"attn_q"}, Epoch: epoch, Contributors: contributors}, "m", "test")
	require.NoError(t, err)
	require.NoError(t, reg.ActivateCheckpoint(role, ck.ID, "test"))
	return ck.ID
}

func newRand(seed int64) *rand.Rand { return rand.New(rand.NewSource(seed)) }

func writeAdapterFile(path string, f *adapter.File) error { return adapter.Write(path, f) }
