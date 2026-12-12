package caller

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// toyView opens a manager with a global corpus (one block per document, the title in front) and an active user "alice" with a (still empty) stream.
func toyView(t *testing.T, docs map[string]string) (View, *Caller, wordTok) {
	tok := newWordTok()
	v, c := toyViewWith(t, docs, tok)
	return v, c, tok
}

// toyViewWith is toyView over any tokenizer.
func toyViewWith(t *testing.T, docs map[string]string, tok Tokenizer) (View, *Caller) {
	t.Helper()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "test", Dim: 64})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mgr.Close() })
	mem := store.NewMemories(mgr, dir, func(toks []int32) string { s, _ := tok.Decode(toks); return s })
	require.NoError(t, mem.OpenGlobalIndex())
	gc, err := mgr.Context(models.Principal{Roles: []string{models.RoleGlobalWriter}})
	require.NoError(t, err)
	gs, err := gc.WriteScope("global")
	require.NoError(t, err)
	for id, text := range docs {
		tok, _ := tok.Encode("[" + id + "] " + text)
		d := models.Document{ID: id, Version: 1, Text: text, Meta: map[string]string{"title": id}}
		bl := []*models.Block{{Tokens: tok}}
		_, _, refs, err := gs.ReplaceSourceRefsBy(0, id, 1, bl)
		require.NoError(t, err)
		if gs.IngestHook != nil {
			gs.IngestHook(d, refs, bl)
		}
	}
	ctx, err := mgr.Context(models.Principal{User: "alice"})
	require.NoError(t, err)
	pm := mem.Person("alice")
	require.NoError(t, pm.Stream.Load(ctx.UserScope()))
	upm, err := mem.AttachPerson("alice", ctx.UserScope(), true)
	require.NoError(t, err)
	v := View{Mem: mem, Ctx: ctx, User: "alice", UserMem: upm, Stream: pm.Stream, Struct: true}
	return v, &Caller{Tok: tok, Cfg: Config{AdmitK: 12, RecallWindow: 0, RecallText: 2, Struct: true}}
}

var toyDocs = map[string]string{
	"harbour": "the harbour crane lifts containers onto the quay every morning before the tide turns",
	"orchard": "apple trees in the orchard blossom late and the cider press waits in the old barn",
	"foundry": "molten bronze pours from the foundry ladle into sand moulds shaped like bells",
}

// TestRetrieveFindsTheBlockAndNotesRenderIt: the question's rare words bring the right global block to the front, the retrieval is relevant, and the notes
// block shows the block with its title header.
func TestRetrieveFindsTheBlockAndNotesRenderIt(t *testing.T) {
	v, c, tok := toyView(t, toyDocs)
	require.True(t, v.HasStored())
	q, _ := tok.Encode("cider press barn")
	rc := c.Retrieve(v, q)
	require.NotEmpty(t, rc.Results)
	require.Equal(t, models.Global, rc.Results[0].Kind)
	require.Equal(t, "cider press barn", rc.QText)
	require.True(t, c.Relevant(rc))
	text, notes := c.Notes(v, rc, 1, 0)
	require.Len(t, notes, 1)
	require.Contains(t, text, "cider press")
	require.True(t, strings.HasSuffix(text, "\n---\n"))
	require.Equal(t, notes[0].Text, strings.TrimSpace(strings.TrimSuffix(text, "\n---\n")))
	require.Equal(t, "", notes[0].Principal, "global content has no principal")
	// the prompt layout around it
	require.Equal(t, NoteHead+text+NoteTail+"why?", Present(text, "why?"))
	require.Equal(t, "why?", Present("", "why?"))
}

// TestRetrieveIgnoresAQuestionAboutSomethingElse: words the store has never seen give no notes (the gate keeps the model undistracted).
func TestRetrieveIgnoresAQuestionAboutSomethingElse(t *testing.T) {
	v, c, tok := toyView(t, toyDocs)
	q, _ := tok.Encode("ZXQ")
	rc := c.Retrieve(v, q)
	require.False(t, c.Relevant(rc))
}

func TestRecallOnAndAdmitCap(t *testing.T) {
	require.False(t, Config{}.RecallOn())
	require.True(t, Config{RecallText: 1}.RecallOn())
	require.True(t, Config{Orientation: 10}.RecallOn())
	v, c, tok := toyView(t, toyDocs)
	c.Cfg.AdmitK = 1
	q, _ := tok.Encode("the")
	require.LessOrEqual(t, len(c.Retrieve(v, q).Results), 1)
}

func TestFuseRRFOrdersByRankSumAndIsStable(t *testing.T) {
	a := []models.Ref{1, 2, 3}
	b := []models.Ref{3, 2, 4}
	got := FuseRRF(10, a, b)
	require.Equal(t, []models.Ref{3, 2, 1, 4}, got)
	require.Equal(t, got, FuseRRF(10, a, b))
	require.Empty(t, FuseRRF(10))
}

func TestIdfWeightsDropsUnseenAndCommonTokens(t *testing.T) {
	df := map[int32][2]int{1: {1, 100}, 2: {0, 100}, 3: {60, 100}, 4: {10, 100}}
	w := IdfWeights([]int32{1, 2, 3, 4}, func(t int32) (int, int) { return df[t][0], df[t][1] })
	require.Contains(t, w, int32(1))
	require.NotContains(t, w, int32(2), "never seen")
	require.NotContains(t, w, int32(3), "in more than 30% of the blocks")
	require.Greater(t, w[1], w[4], "rarer is heavier")
}

func TestPresentNotesFramesExcerpts(t *testing.T) {
	p := PresentNotes([]string{"alpha", " beta "}, "why?")
	require.Equal(t, NoteHead+"alpha\n---\nbeta\n---\n"+NoteTail+"why?", p)
	require.Equal(t, "why?", PresentNotes(nil, "why?"))
}

// TestDrafterBuildsLazilyAndDraftsTheStoredContinuation: observing before the first request is a no-op (the build reads the log), the draft follows the stored
// stream of the user only.
func TestDrafterBuildsLazilyAndDraftsTheStoredContinuation(t *testing.T) {
	v, _, _ := toyView(t, nil)
	var d Drafter
	created, err := d.Enable()
	require.NoError(t, err)
	require.True(t, created)
	created, err = d.Enable()
	require.NoError(t, err)
	require.False(t, created)
	log := make([]int32, 120)
	for i := range log {
		log[i] = int32(5000 + i*7%113 + i)
	}
	d.ObserveUser("alice", log) // not built yet: skipped
	ctx := log[20:32]
	tr, m := d.DraftMatch("alice", log, v.Mem.Global(), ctx, 16)
	require.NotNil(t, tr)
	require.Greater(t, m, 2)
	require.Equal(t, log[32:36], tr.Linear(4))
	// another user's tenant does not see alice's stream
	tb, _ := d.DraftMatch("bob", nil, v.Mem.Global(), ctx, 16)
	if tb.Len() > 0 {
		require.NotEqual(t, log[32:36], tb.Linear(4))
	}
	// forgetting the tenant rebuilds it from the log at the next request
	d.Forget("alice")
	tr2, _ := d.DraftMatch("alice", log, v.Mem.Global(), ctx, 16)
	require.Equal(t, log[32:36], tr2.Linear(4))
	var off Drafter
	tn, mn := off.DraftMatch("alice", log, v.Mem.Global(), ctx, 16)
	require.Nil(t, tn)
	require.Zero(t, mn)
}

// TestNoteTurnWritesRecallRecordsPerOwningPrincipal: the blocks a turn showed go into the log of the principal that owns them, together with the subset the
// answer used; the log holds the question as a hash only.
func TestNoteTurnWritesRecallRecordsPerOwningPrincipal(t *testing.T) {
	v, c, tok := toyView(t, toyDocs)
	q, _ := tok.Encode("molten bronze foundry harbour orchard")
	rc := c.Retrieve(v, q)
	require.GreaterOrEqual(t, len(rc.Results), 2)
	v.NoteTurn("q1", rc.Results, 3, "The molten bronze pours from the foundry ladle.", 7)
	recs := v.Mem.Global().OutcomeLog().All()
	require.Len(t, recs, 1)
	require.Equal(t, models.OutcomeRecall, recs[0].Kind)
	require.Equal(t, "q1", recs[0].Q)
	require.Equal(t, uint32(7), recs[0].Member)
	require.GreaterOrEqual(t, len(recs[0].Refs), 2)
	require.NotEmpty(t, recs[0].Ground, "the answer repeats rare words of a shown block")
	require.Less(t, len(recs[0].Ground), len(recs[0].Refs), "...but not of all of them")
	co, ok := recs[0].CoRetrieval()
	require.True(t, ok)
	require.True(t, co.Grounded())
	require.Empty(t, v.UserMem.OutcomeLog().All(), "no stream block was shown")
	// an answer that used nothing is a record with an empty Ground (the pairs are counter-examples), and fewer than two shown blocks write nothing
	v.NoteTurn("q2", rc.Results, 3, "I do not know.", 7)
	require.Len(t, v.Mem.Global().OutcomeLog().All(), 2)
	require.Empty(t, v.Mem.Global().OutcomeLog().All()[1].Ground)
	v.NoteTurn("q3", rc.Results, 1, "x", 7)
	require.Len(t, v.Mem.Global().OutcomeLog().All(), 2)
}

func TestNoteToolAndJudgeGoToTheActiveUser(t *testing.T) {
	v, _, _ := toyView(t, toyDocs)
	seq, err := v.NoteTool("which files does pkg hold", "ls pkg", models.ClassOK, []uint64{1}, 3)
	require.NoError(t, err)
	require.NoError(t, v.NoteJudge(seq, -1, 3))
	recs := v.UserMem.OutcomeLog().All()
	require.Len(t, recs, 2)
	require.Equal(t, models.ClassOK, recs[0].Class)
	require.Equal(t, seq, recs[1].Of)
	require.Equal(t, int8(-1), recs[1].Judge)
	_, err = View{Mem: v.Mem}.NoteTool("t", "c", models.ClassOK, nil, 0)
	require.Error(t, err, "without an active user there is nobody to record for")
}

// wordTok is the toy tokenizer of the tests: one token per whitespace-separated word (ids from a shared vocabulary), decoding joins with a space.
type wordTok struct{ v *vocab }

type vocab struct {
	id  map[string]int32
	str []string
}

func newWordTok() wordTok { return wordTok{&vocab{id: map[string]int32{}}} }

func (w wordTok) Encode(s string) ([]int32, error) {
	var out []int32
	for _, f := range strings.Fields(s) {
		i, ok := w.v.id[f]
		if !ok {
			i = int32(1000 + len(w.v.str))
			w.v.id[f] = i
			w.v.str = append(w.v.str, f)
		}
		out = append(out, i)
	}
	return out, nil
}

func (w wordTok) Decode(toks []int32) (string, error) {
	ws := make([]string, len(toks))
	for i, t := range toks {
		ws[i] = w.v.str[t-1000]
	}
	return strings.Join(ws, " "), nil
}
