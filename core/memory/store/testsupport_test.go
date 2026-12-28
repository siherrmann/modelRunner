package store

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// contextOf opens the request context of a user acting in the given groups.
func contextOf(t *testing.T, m *Manager, user string, acting ...string) *Context {
	t.Helper()
	c, err := m.Context(models.Principal{User: user, Acting: acting})
	require.NoError(t, err)
	return c
}

// firstBadCut decodes every strict prefix of body and returns the length of the first one that was accepted (-1: every cut is an error).
func firstBadCut(body []byte, decode func(b []byte) error) int {
	for n := range body {
		if decode(body[:n:n]) == nil {
			return n
		}
	}
	return -1
}

// teamContext opens a manager with the groups team and crew (admin alice) and alice acting in both.
func teamContext(t *testing.T) (*Manager, *Context) {
	t.Helper()
	m, _ := open(t, testCfg())
	alice := models.Principal{User: "alice"}
	require.NoError(t, m.CreatePrincipal(alice, "team", ""))
	require.NoError(t, m.CreatePrincipal(alice, "crew", ""))
	return m, contextOf(t, m, "alice", "team", "crew")
}

// fedIndex is a RAM index that was fed n blocks with the keys 1..n.
func fedIndex(n int) *index {
	pm := ramMem()
	feedBlocks(pm, 1, synthBlocks(n))
	settled(pm).Close()
	return pm.idx
}

// layeredEnv is a global memory whose structure lies in two sealed runs and a tail.
func layeredEnv(t *testing.T) *structEnv {
	t.Helper()
	cfg := testCfg()
	cfg.CompactRuns = -1
	e := openStructEnv(t, t.TempDir(), cfg)
	t.Cleanup(func() { _ = e.m.Close() })
	for i := range 3 {
		e.ingest(t, corpusDocs(int64(i+1), 3*i, 3, 8))
		settled(e.pm).Close()
		if i < 2 {
			require.NoError(t, e.m.Global().Flush())
		}
	}
	m := e.pm.idx.bi.M
	require.GreaterOrEqual(t, m.disk.pages(), 2)
	require.NotEmpty(t, m.tail)
	return e
}

// hitIDs lists the units of the hits in order.
func hitIDs(hs []models.UnitHit) (ids []int32) {
	for _, h := range hs {
		ids = append(ids, h.ID)
	}
	return ids
}

// twoTopicEnv is a global memory with documents of two directories; the cleanup closes it.
func twoTopicEnv(t *testing.T) *structEnv {
	t.Helper()
	e := openStructEnv(t, t.TempDir(), testCfg())
	t.Cleanup(func() { _ = e.m.Close() })
	e.ingest(t, corpusDocs(3, 0, 6, 8))
	return e
}

// addToks stores blocks of the given tokens, all of one source.
func addToks(t *testing.T, sc *Scope, source string, blocks ...[]int32) []models.Ref {
	t.Helper()
	var refs []models.Ref
	for _, b := range blocks {
		r, _, err := sc.Add(&models.Block{Tokens: b}, models.SourceMeta{Source: source, Version: 1})
		require.NoError(t, err)
		refs = append(refs, r)
	}
	return refs
}

// waitClock makes sure that two writes have different millisecond times.
func waitClock() { time.Sleep(3 * time.Millisecond) }

// jsonLines writes the values as a JSON-lines file.
func jsonLines(t *testing.T, path string, vs ...any) {
	t.Helper()
	var out []byte
	for _, v := range vs {
		b, err := json.Marshal(v)
		require.NoError(t, err)
		out = append(append(out, b...), '\n')
	}
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o750))
	require.NoError(t, os.WriteFile(path, out, 0o600))
}

// tokenRange is the token sequence from, from+1, ... of n tokens.
func tokenRange(from, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(from + i)
	}
	return out
}

// chatStream gives the user a stream of n exchanges of one block each: the block, the turn and the mark behind it. It returns the marks and the refs.
func chatStream(t *testing.T, c *Context, n int) (s *Stream, marks []uint64, refs []models.Ref) {
	t.Helper()
	const bt = models.StreamBlockTokens
	s = &Stream{}
	sc := c.UserScope()
	require.NoError(t, s.Load(sc))
	for i := range n {
		toks := tokenRange(1000*(i+1), bt)
		s.Log = append(s.Log, toks...)
		require.NoError(t, s.Persist())
		require.NoError(t, s.AppendTurn(Turn{U: string(rune('a' + i)), Off: i * bt, N: bt}))
		rs, err := c.AppendStream([]*models.Block{{Tokens: toks}})
		require.NoError(t, err)
		refs = append(refs, rs...)
		_, err = s.AddRef(i, rs[0])
		require.NoError(t, err)
		marks = append(marks, sc.Mark(c.Member(), uint64((i+1)*bt)))
	}
	return s, marks, refs
}
