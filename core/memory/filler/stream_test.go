package filler

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestFiller_Session(t *testing.T) {
	t.Run("binds the filler to the user", func(t *testing.T) {
		f := &Filler{}
		ctx := &store.Context{}
		mem := &store.Memory{}
		stm := &store.Stream{}
		s := f.Session(ctx, mem, stm)
		assert.Same(t, f, s.F)
		assert.Same(t, ctx, s.Ctx)
		assert.Same(t, mem, s.Mem)
		assert.Same(t, stm, s.Stream)
	})
}

func TestSession_AppendTurn(t *testing.T) {
	// the turn record, the token log, the draft hook, the stored blocks (and the structure index) of a user
	t.Run("appends turns and stores complete blocks", func(t *testing.T) {
		f := newFiller(t, 1024)
		var observed int
		f.Observe = func(toks []int32) { observed += len(toks) }
		s := userSession(t, f, "alice", true)
		pm, upm := f.Mem.Person("alice"), s.Mem
		for i := 0; i < 6; i++ {
			require.NoError(t, s.AppendTurn(strings.Repeat("question ", 8), strings.Repeat("answer ", 12)))
		}
		require.Equal(t, 6, len(pm.Stream.Turns))
		require.Equal(t, len(pm.Stream.Log)/models.StreamBlockTokens, pm.Stream.Blocks(), "every complete block is stored")
		require.Greater(t, pm.Stream.Blocks(), 2)
		require.Equal(t, len(pm.Stream.Log), observed, "the draft hook saw every token of the stream")
		require.Equal(t, len(strings.Repeat("question ", 8))+len(strings.Repeat("answer ", 12)), pm.Stream.Turns[0].N)
		require.Equal(t, pm.Stream.Blocks(), f.Stats().BlocksAppended)
		// the blocks are in the store and in the structure index
		sn := upm.LexView()
		require.EqualValues(t, pm.Stream.Blocks(), sn.Blocks())
		sn.Close()
		rv := upm.ReadView()
		require.NotEmpty(t, rv.QueryRefs("question answer", 4))
		rv.Close()
		// raw history needs no turn record
		before := len(pm.Stream.Log)
		require.NoError(t, s.AppendRaw(nil))
		require.Equal(t, before, len(pm.Stream.Log))
		require.NoError(t, s.AppendRaw(tokens(strings.Repeat("z", 3*models.StreamBlockTokens))))
		require.Equal(t, len(pm.Stream.Log)/models.StreamBlockTokens, pm.Stream.Blocks())
		require.Equal(t, 6, len(pm.Stream.Turns))
	})
	t.Run("without TurnTokens the turn length is zero", func(t *testing.T) {
		f := newFiller(t, 1024)
		f.TurnTokens = nil
		s := userSession(t, f, "alice", false)
		require.NoError(t, s.AppendTurn("u", "a"))
		require.Len(t, s.Stream.Turns, 1)
		assert.Equal(t, 0, s.Stream.Turns[0].N)
		assert.Equal(t, ExchangeText("u", "a"), mustDecode(s.Stream.Log))
	})
	t.Run("an encoder error leaves the stream untouched", func(t *testing.T) {
		f := newFiller(t, 1024)
		f.Enc = failTok{}
		s := userSession(t, f, "alice", false)
		assert.ErrorIs(t, s.AppendTurn(FAIL_MARK, "a"), errTok)
		assert.Empty(t, s.Stream.Turns)
		assert.Empty(t, s.Stream.Log)
	})
	t.Run("a closed store fails the turn record", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		require.NoError(t, f.Mgr.Close())
		assert.Error(t, s.AppendTurn("u", "a"))
		assert.Empty(t, s.Stream.Turns)
	})
}

func TestSession_AppendRaw(t *testing.T) {
	t.Run("no tokens do nothing", func(t *testing.T) {
		observed := false
		f := &Filler{Observe: func([]int32) { observed = true }}
		s := f.Session(nil, nil, &store.Stream{})
		require.NoError(t, s.AppendRaw(nil))
		assert.False(t, observed)
	})
	t.Run("imports tokens, feeds the hook and seals blocks", func(t *testing.T) {
		f := newFiller(t, 1024)
		var observed int
		f.Observe = func(toks []int32) { observed += len(toks) }
		s := userSession(t, f, "alice", false)
		require.NoError(t, s.AppendRaw(tokens(strings.Repeat("r", models.StreamBlockTokens+10))))
		assert.Equal(t, models.StreamBlockTokens+10, observed)
		assert.Equal(t, 1, s.Stream.Blocks())
		assert.Empty(t, s.Stream.Turns)
	})
	t.Run("without a hook the tokens are still imported", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		require.NoError(t, s.AppendRaw(tokens("abc")))
		assert.Equal(t, "abc", mustDecode(s.Stream.Log))
	})
}

func TestSession_finish(t *testing.T) {
	t.Run("persists, seals and marks", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", true)
		s.Stream.Log = append(s.Stream.Log, tokens(strings.Repeat("f", models.StreamBlockTokens))...)
		require.NoError(t, s.finish())
		assert.Equal(t, 1, s.Stream.Blocks())
		// the persisted log survives a reload
		pm := f.Mem.Person("alice")
		require.NoError(t, pm.Stream.Load(s.Ctx.UserScope()))
		assert.Len(t, pm.Stream.Log, models.StreamBlockTokens)
	})
	t.Run("a persist error is returned", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		s.Stream.Log = append(s.Stream.Log, tokens("x")...)
		require.NoError(t, f.Mgr.Close())
		assert.Error(t, s.finish())
	})
	t.Run("a seal error is returned", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		anon, err := f.Mgr.Context(models.Principal{})
		require.NoError(t, err)
		s.Ctx = anon
		s.Stream.Log = append(s.Stream.Log, tokens(strings.Repeat("x", models.StreamBlockTokens))...)
		assert.ErrorIs(t, s.finish(), models.ErrDenied)
	})
	t.Run("without a request context nothing is marked", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		s.Ctx = nil
		s.Stream.Log = append(s.Stream.Log, tokens("short")...)
		require.NoError(t, s.finish())
		assert.Equal(t, 0, s.Stream.Blocks())
	})
}

func TestSession_Seal(t *testing.T) {
	t.Run("stores every complete block that is not stored yet", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		s.Stream.Log = tokens(strings.Repeat("s", 3*models.StreamBlockTokens-1))
		require.NoError(t, s.Seal())
		assert.Equal(t, 2, s.Stream.Blocks())
		require.NoError(t, s.Seal())
		assert.Equal(t, 2, s.Stream.Blocks(), "a second seal stores nothing")
		assert.Equal(t, 2, f.Stats().BlocksAppended)
	})
	t.Run("a short log stores nothing", func(t *testing.T) {
		s := (&Filler{}).Session(nil, nil, &store.Stream{Log: []int32{1, 2}})
		require.NoError(t, s.Seal())
	})
	t.Run("a store error is returned", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		anon, err := f.Mgr.Context(models.Principal{})
		require.NoError(t, err)
		s.Ctx = anon
		s.Stream.Log = tokens(strings.Repeat("s", models.StreamBlockTokens))
		assert.ErrorIs(t, s.Seal(), models.ErrDenied)
		assert.Equal(t, 0, s.Stream.Blocks())
	})
}

func TestSession_target(t *testing.T) {
	t.Run("stores the block and feeds the structure index", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", true)
		require.NoError(t, s.target(0, TextBlock(tokens("indexed words here"))))
		assert.Equal(t, 1, s.Stream.Blocks())
		assert.EqualValues(t, 1, blocks(s.Mem))
		rv := s.Mem.ReadView()
		defer rv.Close()
		assert.NotEmpty(t, rv.QueryRefs("indexed words", 4))
	})
	t.Run("without an index the block is stored only", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		require.False(t, s.Mem.HasIndex())
		require.NoError(t, s.target(0, TextBlock(tokens("plain"))))
		assert.Equal(t, 1, s.Stream.Blocks())
		assert.Equal(t, 1, f.Stats().BlocksAppended)
	})
	t.Run("an ordinal that is not the next one is refused", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		assert.Error(t, s.target(5, TextBlock(tokens("late"))))
		assert.Equal(t, 0, s.Stream.Blocks())
		assert.Equal(t, 0, f.Stats().BlocksAppended)
	})
	t.Run("a denied write is returned", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		anon, err := f.Mgr.Context(models.Principal{})
		require.NoError(t, err)
		s.Ctx = anon
		assert.ErrorIs(t, s.target(0, TextBlock(tokens("x"))), models.ErrDenied)
	})
}

func TestSession_mark(t *testing.T) {
	t.Run("marks the stream position of a user", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", true)
		s.Stream.Log = tokens("abc")
		assert.NotPanics(t, s.mark)
	})
	t.Run("an anonymous context is not marked", func(t *testing.T) {
		f := newFiller(t, 1024)
		anon, err := f.Mgr.Context(models.Principal{})
		require.NoError(t, err)
		s := f.Session(anon, nil, &store.Stream{})
		assert.NotPanics(t, s.mark)
	})
	t.Run("without a memory nothing is marked", func(t *testing.T) {
		f := newFiller(t, 1024)
		s := userSession(t, f, "alice", false)
		s.Mem = nil
		assert.NotPanics(t, s.mark)
	})
	t.Run("without a context nothing is marked", func(t *testing.T) {
		s := (&Filler{}).Session(nil, nil, &store.Stream{})
		assert.NotPanics(t, s.mark)
	})
}

func TestSession_Share(t *testing.T) {
	t.Run("needs an active user", func(t *testing.T) {
		s := (&Filler{Enc: byteTok{}}).Session(nil, nil, nil)
		assert.ErrorContains(t, s.Share("team", "u", "a", true), "needs an active user")
	})
	t.Run("writes the exchange into the group and its index", func(t *testing.T) {
		f := newFiller(t, 1024)
		newTeam(t, f)
		s := userSession(t, f, "alice", false, "team")
		require.NoError(t, s.Share("team", "shared question", "shared answer", true))
		g, err := f.Mem.Group(s.Ctx, "group:team")
		require.NoError(t, err)
		assert.EqualValues(t, 1, blocks(g))
		rv := g.ReadView()
		defer rv.Close()
		assert.NotEmpty(t, rv.QueryRefs("shared answer", 4))
	})
	t.Run("without the index only the store is written", func(t *testing.T) {
		f := newFiller(t, 1024)
		newTeam(t, f)
		s := userSession(t, f, "alice", false, "team")
		require.NoError(t, s.Share("team", "u", strings.Repeat("a", 2*models.StreamBlockTokens), false))
		sc, err := f.Mgr.PrincipalScope("group:team")
		require.NoError(t, err)
		assert.Len(t, sc.LexSearch(tokens("a"), 10), 3)
	})
	t.Run("a group the user does not act in is written without index", func(t *testing.T) {
		f := newFiller(t, 1024)
		newTeam(t, f)
		s := userSession(t, f, "alice", false)
		require.NoError(t, s.Share("team", "u", "a", true))
		assert.Nil(t, f.Mem.CachedGroup("group:team"))
	})
	t.Run("an encoder error is returned", func(t *testing.T) {
		f := newFiller(t, 1024)
		newTeam(t, f)
		s := userSession(t, f, "alice", false, "team")
		f.Enc = failTok{}
		assert.ErrorIs(t, s.Share("team", FAIL_MARK, "a", true), errTok)
	})
	t.Run("a reader may not share", func(t *testing.T) {
		f := newFiller(t, 1024)
		newTeam(t, f)
		s := userSession(t, f, "bob", false, "team")
		assert.ErrorIs(t, s.Share("team", "u", "a", true), models.ErrDenied)
	})
}
