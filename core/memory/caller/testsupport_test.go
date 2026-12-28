package caller

import (
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// teamView is what alice sees who acts as the group "team": a global corpus, the documents of the team and her own stream (all real stores).
type teamView struct {
	View
	c   *Caller
	tok wordTok
	mgr *store.Manager
}

// newTeamView stores global and team documents, one block each ("id text"); structured attaches the structure indexes.
func newTeamView(t *testing.T, global, team map[string]string, structured bool) *teamView {
	t.Helper()
	tok := newWordTok()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "test", Dim: 64})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mgr.Close() })
	root := models.Principal{Roles: []string{models.RoleAdmin, models.RoleGlobalWriter}}
	require.NoError(t, mgr.CreatePrincipal(root, "team", "boss"))
	require.NoError(t, mgr.CreateMember(root, "team", "alice", models.MemberWriter, true))
	mem := store.NewMemories(mgr, dir, func(toks []int32) string { s, _ := tok.Decode(toks); return s })
	if structured {
		require.NoError(t, mem.OpenGlobalIndex())
	}
	gc, err := mgr.Context(root)
	require.NoError(t, err)
	gs, err := gc.WriteScope("global")
	require.NoError(t, err)
	ctx, err := mgr.Context(models.Principal{User: "alice", Acting: []string{"team"}})
	require.NoError(t, err)
	_, err = mem.Group(ctx, "group:team") // attaches the group with its ingest hook
	require.NoError(t, err)
	ts, err := ctx.WriteScope("team")
	require.NoError(t, err)
	for _, in := range []struct {
		sc   *store.Scope
		docs map[string]string
	}{{gs, global}, {ts, team}} {
		for id, text := range in.docs {
			toks, err := tok.Encode(id + " " + text)
			require.NoError(t, err)
			bl := []*models.Block{{Tokens: toks}}
			_, _, refs, err := in.sc.ReplaceSourceRefsBy(0, id, 1, bl)
			require.NoError(t, err)
			if in.sc.IngestHook != nil {
				in.sc.IngestHook(models.Document{ID: id, Version: 1, Text: text}, refs, bl)
			}
		}
	}
	pm := mem.Person("alice")
	require.NoError(t, pm.Stream.Load(ctx.UserScope()))
	upm, err := mem.AttachPerson("alice", ctx.UserScope(), structured)
	require.NoError(t, err)
	return &teamView{View: View{Mem: mem, Ctx: ctx, User: "alice", UserMem: upm, Stream: pm.Stream, Acting: []string{"group:team"}, Struct: structured}, mgr: mgr, tok: tok,
		c: &Caller{Tok: tok, Cfg: Config{AdmitK: 12, RecallText: 2, Struct: structured}}}
}

// say appends one sealed block to alice's stream: the text, filled up with the word "hm".
func (v *teamView) say(t *testing.T, text string) models.Ref {
	t.Helper()
	toks := v.enc(t, text)
	require.LessOrEqual(t, len(toks), models.StreamBlockTokens)
	hm := v.enc(t, "hm")[0]
	for len(toks) < models.StreamBlockTokens {
		toks = append(toks, hm)
	}
	refs, err := v.Ctx.AppendStream([]*models.Block{{Tokens: toks}})
	require.NoError(t, err)
	v.Stream.Log = append(v.Stream.Log, toks...)
	_, err = v.Stream.AddRef(v.Stream.Blocks(), refs[0])
	require.NoError(t, err)
	return refs[0]
}

func (v *teamView) enc(t *testing.T, s string) []int32 {
	t.Helper()
	return mustEnc(t, v.tok, s)
}

// globalRef is the block of the global scope that holds the word.
func (v *teamView) globalRef(t *testing.T, word string) models.Ref {
	t.Helper()
	hits := v.Mem.Global().Scope.LexSearch(v.enc(t, word), 1)
	require.Len(t, hits, 1)
	return hits[0].Ref
}

// refsOf lists the refs of the results of one kind, in order.
func refsOf(rs []models.Result, k models.Kind) []models.Ref {
	var out []models.Ref
	for _, r := range rs {
		if r.Kind == k {
			out = append(out, r.Ref)
		}
	}
	return out
}

// brokenTok is a tokenizer whose vocabulary is damaged.
type brokenTok struct{}

func (brokenTok) Encode(string) ([]int32, error) { return nil, errors.New("bad vocabulary") }
func (brokenTok) Decode([]int32) (string, error) { return "", errors.New("bad vocabulary") }

// wordsUpTo is "prefix0 prefix1 ..." with n words.
func wordsUpTo(prefix string, n int) string {
	ws := make([]string, n)
	for i := range ws {
		ws[i] = prefix + string(rune('a'+i/26)) + string(rune('a'+i%26))
	}
	return strings.Join(ws, " ")
}
