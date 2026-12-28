package store

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestStream_Scope(t *testing.T) {
	t.Run("the store it was loaded from", func(t *testing.T) {
		m, _ := open(t, testCfg())
		var s Stream
		assert.Nil(t, s.Scope())
		require.NoError(t, s.Load(m.Global()))
		assert.Same(t, m.Global(), s.Scope())
	})
}

func TestCsView_streamEvents(t *testing.T) {
	m, _ := open(t, testCfg())
	sc := m.Global()
	add := func(tok int32, at int64) {
		require.NoError(t, sc.commitStream([]streamEv{{kind: evTokens, a: at, toks: []int32{tok}}}))
	}
	add(1, 0)
	require.NoError(t, sc.Flush())
	add(2, 1)
	v, err := sc.cs.acquire()
	require.NoError(t, err)
	defer v.release()
	add(3, 2)
	t.Run("sealed and tail events up to the epoch of the view", func(t *testing.T) {
		evs, err := v.streamEvents()
		require.NoError(t, err)
		require.Len(t, evs, 2)
		assert.Equal(t, []int32{1}, evs[0].toks)
		assert.Equal(t, []int32{2}, evs[1].toks)
	})
	t.Run("sealed events behind the epoch are left out", func(t *testing.T) {
		old := *v
		old.epoch = 0
		evs, err := old.streamEvents()
		require.NoError(t, err)
		assert.Empty(t, evs)
	})
}

func Test_replayStream(t *testing.T) {
	t.Run("a truncation cuts log and turns and later events go on from there", func(t *testing.T) {
		log, turns, hot, err := replayStream([]streamEv{
			{kind: evTokens, toks: []int32{1, 2, 3, 4}},
			{kind: evTurn, s: `{"u":"one"}`}, {kind: evTurn, s: `{"u":"two"}`}, {kind: evState, a: 2},
			{kind: evTruncate, a: 2, b: 1, c: 1},
			{kind: evTokens, a: 2, toks: []int32{9}},
		})
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2, 9}, log)
		assert.Equal(t, []Turn{{U: "one"}}, turns)
		assert.Equal(t, 1, hot)
	})
	t.Run("a gap in the log is an error", func(t *testing.T) {
		_, _, _, err := replayStream([]streamEv{{kind: evTokens, a: 5, toks: []int32{1}}})
		assert.ErrorContains(t, err, "offset 5")
	})
	t.Run("a hot window behind the turns starts at the beginning", func(t *testing.T) {
		_, _, hot, err := replayStream([]streamEv{{kind: evState, a: 7}})
		require.NoError(t, err)
		assert.Zero(t, hot)
	})
}

func TestStream_Load(t *testing.T) {
	t.Run("a closed store", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := m.Global()
		require.NoError(t, m.Close())
		assert.ErrorIs(t, (&Stream{}).Load(sc), models.ErrClosed)
	})
	t.Run("a damaged event sequence is reported", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.Global().commitStream([]streamEv{{kind: evTokens, a: 5, toks: []int32{1}}}))
		assert.Error(t, (&Stream{}).Load(m.Global()))
	})
}

func TestStream_Reset(t *testing.T) {
	t.Run("log and turns go, blocks and store stay", func(t *testing.T) {
		m, _ := open(t, testCfg())
		s, _, _ := chatStream(t, contextOf(t, m, "alice"), 2)
		s.HotStart = 1
		s.Reset()
		assert.Empty(t, s.Log)
		assert.Empty(t, s.Turns)
		assert.Zero(t, s.HotStart)
		assert.Equal(t, 2, s.Blocks())
		assert.NotNil(t, s.Scope())
	})
}

func TestScope_commitStream(t *testing.T) {
	t.Run("nothing to commit", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.Global().commitStream(nil))
		assert.Zero(t, m.Global().Epoch())
	})
	t.Run("events that do not fit one batch are committed as several", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := m.Global()
		n := models.WALMaxBatchTokens/2 + 1
		require.NoError(t, sc.commitStream([]streamEv{{kind: evTokens, toks: tokenRange(0, n)}, {kind: evTokens, a: int64(n), toks: tokenRange(n, n)}}))
		assert.Equal(t, uint64(2), sc.Epoch())
		var s Stream
		require.NoError(t, s.Load(sc))
		assert.Equal(t, tokenRange(0, 2*n), s.Log)
	})
	t.Run("a closed store", func(t *testing.T) {
		m, _ := open(t, testCfg())
		require.NoError(t, m.Close())
		big := streamEv{kind: evTokens, toks: tokenRange(0, 2*models.WALMaxBatchTokens)}
		assert.ErrorIs(t, m.Global().commitStream([]streamEv{{kind: evState}}), models.ErrClosed)
		assert.ErrorIs(t, m.Global().commitStream([]streamEv{big}), models.ErrClosed)
		assert.ErrorIs(t, m.Global().commitStream([]streamEv{{kind: evState}, big}), models.ErrClosed)
	})
}

func TestStream_Persist(t *testing.T) {
	t.Run("a big import is split and comes back whole", func(t *testing.T) {
		m, _ := open(t, testCfg())
		var s, back Stream
		require.NoError(t, s.Load(m.Global()))
		s.Log = tokenRange(7, 2*models.WALMaxBatchTokens+100)
		require.NoError(t, s.Persist())
		require.NoError(t, back.Load(m.Global()))
		assert.Equal(t, s.Log, back.Log)
	})
	t.Run("a failed commit is repeated by the next one", func(t *testing.T) {
		m, _ := open(t, testCfg())
		var s Stream
		require.NoError(t, s.Load(m.Global()))
		s.Log = []int32{1}
		require.NoError(t, m.Close())
		require.ErrorIs(t, s.Persist(), models.ErrClosed)
		assert.Zero(t, s.saved)
	})
}

func TestStream_AppendTurn(t *testing.T) {
	t.Run("a turn that was not committed is not kept", func(t *testing.T) {
		m, _ := open(t, testCfg())
		var s Stream
		require.NoError(t, s.Load(m.Global()))
		require.NoError(t, m.Close())
		assert.ErrorIs(t, s.AppendTurn(Turn{U: "q"}), models.ErrClosed)
		assert.Empty(t, s.Turns)
	})
}

func TestStream_RefList(t *testing.T) {
	t.Run("a copy in block order", func(t *testing.T) {
		m, _ := open(t, testCfg())
		s, _, refs := chatStream(t, contextOf(t, m, "alice"), 3)
		got := s.RefList()
		assert.Equal(t, refs, got)
		got[0] = 0
		assert.Equal(t, refs, s.RefList())
	})
}

func TestStream_AddRef(t *testing.T) {
	t.Run("a stream that was never loaded", func(t *testing.T) {
		var s Stream
		ok, err := s.AddRef(0, 42)
		require.NoError(t, err)
		assert.True(t, ok)
		o, found := s.Ord(42)
		assert.True(t, found)
		assert.Zero(t, o)
	})
}

func TestStream_HotOffset(t *testing.T) {
	s := Stream{Log: tokenRange(0, 30), Turns: []Turn{{Off: 0}, {Off: 10}}}
	t.Run("the first hot turn", func(t *testing.T) {
		s.HotStart = 1
		assert.Equal(t, 10, s.HotOffset())
	})
	t.Run("no hot turn: the end of the log", func(t *testing.T) {
		s.HotStart = 2
		assert.Equal(t, 30, s.HotOffset())
	})
}

func TestManager_TruncateStream(t *testing.T) {
	const bt = models.StreamBlockTokens
	alice := PersonID("alice")
	reload := func(t *testing.T, c *Context) *Stream {
		t.Helper()
		var s Stream
		require.NoError(t, s.Load(c.UserScope()))
		return &s
	}
	t.Run("a principal that never wrote", func(t *testing.T) {
		m, _ := open(t, testCfg())
		_, ok, err := m.TruncateStream(&models.RollbackPlan{PID: alice}, nil)
		require.NoError(t, err)
		assert.False(t, ok, "no store")
		contextOf(t, m, "alice")
		_, ok, err = m.TruncateStream(&models.RollbackPlan{PID: alice}, nil)
		require.NoError(t, err)
		assert.False(t, ok, "no stream")
	})
	t.Run("the cut keeps whole turns and removes the blocks behind them", func(t *testing.T) {
		m, _ := open(t, testCfg())
		c := contextOf(t, m, "alice")
		s, _, refs := chatStream(t, c, 4)
		s.HotStart = 3
		require.NoError(t, s.Persist())
		removed := map[models.Ref]bool{}
		p := &models.RollbackPlan{PID: alice, HasCut: true, CutPos: 2*bt + 40}
		n, ok, err := m.TruncateStream(p, removed)
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, 2, n)
		assert.Equal(t, map[models.Ref]bool{refs[2]: true, refs[3]: true}, removed)
		got := reload(t, c)
		assert.Equal(t, s.Log[:2*bt], got.Log)
		assert.Equal(t, s.Turns[:2], got.Turns)
		assert.Equal(t, 2, got.HotStart)
		assert.Equal(t, refs[:2], got.RefList())

		ep := c.UserScope().Epoch()
		n, ok, err = m.TruncateStream(p, removed)
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, 2, n)
		assert.Equal(t, ep, c.UserScope().Epoch(), "a repeated cut writes nothing")
	})
	t.Run("without a mark the kept blocks decide", func(t *testing.T) {
		m, _ := open(t, testCfg())
		c := contextOf(t, m, "alice")
		s, _, refs := chatStream(t, c, 3)
		_, err := c.UserScope().ForgetRefs(refs[1:])
		require.NoError(t, err)
		n, ok, err := m.TruncateStream(&models.RollbackPlan{PID: alice}, map[models.Ref]bool{})
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, 1, n)
		assert.Equal(t, s.Log[:bt], reload(t, c).Log)
	})
	t.Run("a stream with a tail that is not in blocks yet keeps it when nothing is cut", func(t *testing.T) {
		m, _ := open(t, testCfg())
		c := contextOf(t, m, "alice")
		var s Stream
		require.NoError(t, s.Load(c.UserScope()))
		s.Log = tokenRange(1, 50)
		require.NoError(t, s.Persist())
		_, ok, err := m.TruncateStream(&models.RollbackPlan{PID: alice, HasCut: true, CutPos: 50}, map[models.Ref]bool{})
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Len(t, reload(t, c).Log, 50)
	})
}
