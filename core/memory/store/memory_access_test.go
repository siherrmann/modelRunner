package store

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// W2.6: Writer / Snapshot / Maintenance on a Memory.

func TestWriterIsExclusive(t *testing.T) {
	pm := ramMem()
	w, err := pm.Writer()
	require.NoError(t, err)
	_, err = pm.Writer()
	require.ErrorIs(t, err, ErrWriterBusy, "a second Writer of the same memory is refused")
	w.Close()
	w.Close() // idempotent
	w2, err := pm.Writer()
	require.NoError(t, err, "the lease is free again after Close")
	w2.Close()
}

// The Settle of the former BlockIndex read methods now happens once, when the snapshot is taken: reads do not settle.
func TestSnapshotSettlesOnce(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(40))
	bi := pm.idx.bi
	require.True(t, bi.dirty, "Writer.Block marks the index dirty but does not settle")
	require.Zero(t, bi.settleCalls)

	snap := pm.Snapshot(SnapOpts{Settle: true})
	require.Equal(t, 1, bi.settleCalls, "taking the snapshot settles exactly once")
	require.Equal(t, 1, bi.flushes, "and closes the open unit")
	require.False(t, bi.dirty)
	for i := 0; i < 5; i++ { // every read method that used to call Settle()
		_ = snap.Query("where is zqmark7xx", 3)
		_ = snap.Orientation(60, 10)
		_ = snap.Summaries("harbour", 3)
		_ = snap.PendingSummaries()
		_ = snap.Units([]uint64{1, 2})
		_ = snap.Grounded(7, "zqmark7xx")
	}
	require.Equal(t, 1, bi.settleCalls, "reading through the snapshot never settles")
	snap.Close()

	// no settle requested (scans of the worker, replay): nothing is closed
	feedBlocks(pm, 100, synthBlocks(3))
	pm.Snapshot(SnapOpts{}).Close()
	require.Equal(t, 1, bi.settleCalls)
	require.True(t, bi.dirty)
	// the next settling snapshot closes the newly added blocks
	pm.Snapshot(SnapOpts{Settle: true}).Close()
	require.Equal(t, 2, bi.settleCalls)
	require.Equal(t, 2, bi.flushes)
	require.False(t, bi.dirty)
	require.Zero(t, StaleSnapshotReads.Load(), "no stale snapshot read happened")
}

// Design R4 (the epoch comparison): a snapshot held across a Maintenance write is counted as stale.
func TestSnapshotStaleAfterMaintenance(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(30))
	before := StaleSnapshotReads.Load()
	snap := settled(pm)
	_ = snap.Query("zqmark3xx", 2)
	require.Equal(t, before, StaleSnapshotReads.Load(), "a fresh snapshot is not stale")
	_, _ = pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(1, true, 3, 20)}, LearnOpts{})
	_ = snap.Query("zqmark3xx", 2)
	require.Equal(t, before+1, StaleSnapshotReads.Load(), "the Maintenance write after the snapshot is detected")
	snap.Close()
	_ = snap.Len()
	require.Equal(t, before+2, StaleSnapshotReads.Load(), "a read after Close is detected")
	StaleSnapshotReads.Store(before)
}

// Design R1: Add, Query, restart, Query give the same set of hits. The stored blocks come back from the lexicon of the store; the structure
// index is rebuilt from them (OpenGlobalIndex) and its Snapshot settles once, like the live one.
func TestAddQueryRestartQuery(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	text := func(toks []int32) string {
		var sb strings.Builder
		for _, x := range toks {
			fmt.Fprintf(&sb, "w%d ", x)
		}
		return sb.String()
	}
	const nDocs, perDoc = 24, 2
	weave := func(d models.Document) ([]*models.Block, error) {
		var id int
		fmt.Sscanf(d.ID, "doc%d", &id)
		r := rand.New(rand.NewSource(int64(id)))
		var out []*models.Block
		for j := 0; j < perDoc; j++ {
			out = append(out, mkBlock(r, id%5, blockTok, int32(10000+id*1000+j*100)))
		}
		return out, nil
	}
	queries := func() []string {
		var qs []string
		for _, id := range []int{0, 5, 11, 17, 23} {
			qs = append(qs, fmt.Sprintf("w%d w%d w%d w%d", 10000+id*1000+1, 10000+id*1000+2, 10000+id*1000+100+3, 10000+id*1000+100+4))
		}
		return qs
	}()
	hitSet := func(pm *Memory) []map[models.Ref]bool {
		snap := pm.Snapshot(SnapOpts{Settle: true})
		defer snap.Close()
		var out []map[models.Ref]bool
		for _, q := range queries {
			s := map[models.Ref]bool{}
			for _, r := range snap.QueryRefs(q, 6) {
				s[r] = true
			}
			out = append(out, s)
		}
		return out
	}
	keys := func(s map[models.Ref]bool) []uint64 {
		var k []uint64
		for r := range s {
			k = append(k, uint64(r))
		}
		sort.Slice(k, func(i, j int) bool { return k[i] < k[j] })
		return k
	}

	// live session: ingest through the hook (a Writer batch per document), then one settling snapshot
	m, err := OpenManager(dir, cfg)
	require.NoError(t, err)
	ms := NewMemories(m, dir, text)
	require.NoError(t, ms.OpenGlobalIndex())
	var docs []models.Document
	for i := 0; i < nDocs; i++ {
		docs = append(docs, models.Document{ID: fmt.Sprintf("doc%d", i), Version: 1})
	}
	_, err = Documents(m.Global(), docs, weave, 1)
	require.NoError(t, err)
	gm := ms.Global()
	require.Equal(t, int(m.Global().Blocks()), gm.Snapshot(SnapOpts{}).Len())
	live := hitSet(gm)
	nonEmpty := 0
	for _, s := range live {
		if len(s) > 0 {
			nonEmpty++
		}
	}
	require.Greater(t, nonEmpty, 0, "the queries find something")
	require.NoError(t, m.Close())

	// restart: a new manager, the index is rebuilt from the store
	m2, err := OpenManager(dir, cfg)
	require.NoError(t, err)
	defer m2.Close()
	ms2 := NewMemories(m2, dir, text)
	require.NoError(t, ms2.OpenGlobalIndex())
	again := hitSet(ms2.Global())
	for i := range queries {
		require.Equal(t, keys(live[i]), keys(again[i]), "query %q: same set of hits after the restart", queries[i])
	}
}

// The Batch mark is written after the blocks, at Commit; Abort drops it.
func TestBatchMarkAtCommit(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	ms := NewMemories(m, t.TempDir(), func(toks []int32) string { return "x" })
	pm, err := ms.AttachPerson("alice", m.Global(), true)
	require.NoError(t, err)
	w, err := pm.Writer()
	require.NoError(t, err)
	defer w.Close()
	b := w.Begin(7)
	b.Block(models.Ref(1), "some text")
	b.Mark(128)
	require.Equal(t, 1, pm.Snapshot(SnapOpts{}).Len(), "the block is in the index before Commit")
	ep, err := b.Commit()
	require.NoError(t, err)
	require.NotZero(t, ep, "Commit returns the write epoch of the mark")
	b2 := w.Begin(7)
	b2.Mark(256)
	b2.Abort()
	ep2, err := b2.Commit()
	require.NoError(t, err)
	require.Zero(t, ep2)
}

// noIndex is a memory without structure index and without store.
func noIndex() *Memory { return &Memory{Kind: models.User} }

func TestMemory_HasIndex(t *testing.T) {
	t.Run("only a memory with a structure", func(t *testing.T) {
		assert.True(t, ramMem().HasIndex())
		assert.False(t, noIndex().HasIndex())
		assert.False(t, (*Memory)(nil).HasIndex())
	})
}

func TestBatch_Block(t *testing.T) {
	t.Run("a finished batch takes no more blocks", func(t *testing.T) {
		pm := ramMem()
		w := pm.AcquireWriter()
		defer w.Close()
		b := w.Begin(0)
		b.Block(1, "one text")
		_, err := b.Commit()
		require.NoError(t, err)
		b.Block(2, "another text")
		assert.Equal(t, 1, pm.LexView().Len())
	})
	t.Run("a memory without a structure ignores blocks", func(t *testing.T) {
		w := noIndex().AcquireWriter()
		defer w.Close()
		b := w.Begin(0)
		b.Block(1, "one text")
		ep, err := b.Commit()
		assert.NoError(t, err)
		assert.Zero(t, ep)
	})
}

func TestMemory_Snapshot(t *testing.T) {
	t.Run("a closed store gives an empty view", func(t *testing.T) {
		m, dir := open(t, testCfg())
		addToks(t, m.Global(), "doc", []int32{1})
		pm := NewMemories(m, dir, structText).Global()
		require.NoError(t, m.Close())
		s := pm.LexView()
		defer s.Close()
		assert.Equal(t, uint64(1), s.Epoch())
		assert.Zero(t, s.Blocks())
	})
}

func TestSnapshot_Err(t *testing.T) {
	t.Run("a view without a store never expires", func(t *testing.T) { assert.NoError(t, noIndex().LexView().Err()) })
}

func TestSnapshot_Len(t *testing.T) {
	t.Run("no structure", func(t *testing.T) { assert.Zero(t, noIndex().LexView().Len()) })
	t.Run("fed blocks", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 1, synthBlocks(3))
		assert.Equal(t, 3, pm.LexView().Len())
	})
}

func TestSnapshot_Query(t *testing.T) {
	t.Run("no structure and an empty structure", func(t *testing.T) {
		assert.Nil(t, noIndex().LexView().Query("w1", 3))
		assert.Nil(t, ramMem().ReadView().Query("w1", 3))
	})
}

func TestSnapshot_QueryRefs(t *testing.T) {
	t.Run("the refs of the hits", func(t *testing.T) {
		pm := ramMem()
		assert.Nil(t, pm.ReadView().QueryRefs("zqmark3xx", 1))
		feedBlocks(pm, 100, synthBlocks(20))
		assert.Equal(t, []models.Ref{103}, pm.ReadView().QueryRefs("where is zqmark3xx", 1))
	})
}

func TestSnapshot_Units(t *testing.T) {
	t.Run("no structure", func(t *testing.T) { assert.Nil(t, noIndex().LexView().Units([]uint64{1})) })
	t.Run("units of known blocks", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 100, synthBlocks(5))
		s := pm.ReadView()
		assert.NotEmpty(t, s.Units([]uint64{102}))
		assert.Empty(t, s.Units([]uint64{999}))
	})
}

func TestSnapshot_Grounded(t *testing.T) {
	t.Run("no structure", func(t *testing.T) { assert.False(t, noIndex().LexView().Grounded(1, "word")) })
	t.Run("the answer uses the rare word of the block", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 100, synthBlocks(5))
		s := pm.ReadView()
		assert.True(t, s.Grounded(102, "it is zqmark2xx"))
		assert.False(t, s.Grounded(102, "it is zqmark3xx"))
	})
}

func TestSnapshot_Summaries(t *testing.T) {
	t.Run("no structure and an empty structure", func(t *testing.T) {
		assert.Nil(t, noIndex().LexView().Summaries("harbour", 3))
		assert.Nil(t, ramMem().ReadView().Summaries("harbour", 3))
	})
}

func TestSnapshot_Orientation(t *testing.T) {
	t.Run("no structure and an empty structure", func(t *testing.T) {
		assert.Nil(t, noIndex().LexView().Orientation(60, 10))
		assert.Nil(t, ramMem().ReadView().Orientation(60, 10))
	})
}

func TestSnapshot_PendingSummaries(t *testing.T) {
	t.Run("no structure", func(t *testing.T) { assert.Zero(t, noIndex().LexView().PendingSummaries()) })
}

func TestSnapshot_EachUnit(t *testing.T) {
	t.Run("every unit until the visitor stops", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 1, synthBlocks(20))
		s := pm.ReadView()
		var ids []int32
		s.EachUnit(func(u *models.Unit) bool { ids = append(ids, u.ID); return true })
		assert.Len(t, ids, pm.idx.bi.M.NumUnits())
		n := 0
		s.EachUnit(func(*models.Unit) bool { n++; return n < 2 })
		assert.Equal(t, 2, n)
	})
	t.Run("no structure", func(t *testing.T) {
		called := false
		noIndex().LexView().EachUnit(func(*models.Unit) bool { called = true; return true })
		assert.False(t, called)
	})
}

func TestSnapshot_LexSearch(t *testing.T) {
	t.Run("no store", func(t *testing.T) { assert.Nil(t, noIndex().LexView().LexSearch([]int32{1}, 3)) })
}

// lexSnap is a view of a global store with three blocks and their refs.
func lexSnap(t *testing.T) (*Snapshot, []models.Ref) {
	t.Helper()
	m, dir := open(t, testCfg())
	refs := addToks(t, m.Global(), "doc", []int32{1, 2, 3}, []int32{1, 4}, []int32{5})
	s := NewMemories(m, dir, structText).Global().LexView()
	t.Cleanup(s.Close)
	return s, refs
}

func TestSnapshot_LexCoverage(t *testing.T) {
	t.Run("no store", func(t *testing.T) { assert.Zero(t, noIndex().LexView().LexCoverage([]int32{1}, 1)) })
	t.Run("a hit of a part of the question covers less than one of all of it", func(t *testing.T) {
		s, _ := lexSnap(t)
		q := []int32{2, 4}
		best := s.LexSearch([]int32{2}, 1)[0].Score
		assert.Greater(t, s.LexCoverage([]int32{2}, best), s.LexCoverage(q, best))
		assert.Greater(t, s.LexCoverage(q, best), 0.0)
	})
}

func TestSnapshot_DocFreq(t *testing.T) {
	t.Run("no store", func(t *testing.T) {
		df, n := noIndex().LexView().DocFreq(1)
		assert.Zero(t, df)
		assert.Zero(t, n)
	})
	t.Run("blocks that hold the token", func(t *testing.T) {
		s, _ := lexSnap(t)
		df, n := s.DocFreq(1)
		assert.Equal(t, 2, df)
		assert.Equal(t, 3, n)
	})
}

func TestSnapshot_Blocks(t *testing.T) {
	t.Run("no store", func(t *testing.T) { assert.Zero(t, noIndex().LexView().Blocks()) })
}

func TestSnapshot_ReadBlock(t *testing.T) {
	s, refs := lexSnap(t)
	t.Run("a visible block", func(t *testing.T) {
		b, err := s.ReadBlock(refs[1])
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 4}, b.Tokens)
	})
	t.Run("another scope is denied", func(t *testing.T) {
		_, err := s.ReadBlock(models.RefOf(9, 1))
		assert.ErrorIs(t, err, models.ErrDenied)
		_, err = noIndex().LexView().ReadBlock(refs[0])
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("an unknown block", func(t *testing.T) {
		_, err := s.ReadBlock(models.RefOf(0, 99))
		assert.ErrorIs(t, err, errNoBlock)
	})
}

func TestSnapshot_Live(t *testing.T) {
	s, refs := lexSnap(t)
	t.Run("only blocks of the scope", func(t *testing.T) {
		assert.True(t, s.Live(refs[0]))
		assert.False(t, s.Live(models.RefOf(9, 1)))
		assert.False(t, noIndex().LexView().Live(refs[0]))
	})
}

func TestSnapshot_Provenance(t *testing.T) {
	t.Run("the writes up to the snapshot", func(t *testing.T) {
		s, refs := lexSnap(t)
		addToks(t, s.sc, "later", []int32{8})
		var got []models.Ref
		require.NoError(t, s.Provenance(func(r models.ProvRec) bool { got = append(got, r.Ref); return true }))
		assert.Equal(t, refs, got)
	})
	t.Run("no store", func(t *testing.T) { assert.NoError(t, noIndex().LexView().Provenance(nil)) })
}

func TestSnapshot_EachLexBlock(t *testing.T) {
	t.Run("the blocks of the snapshot in store order", func(t *testing.T) {
		s, refs := lexSnap(t)
		addToks(t, s.sc, "later", []int32{8})
		var got []models.Ref
		var toks [][]int32
		require.NoError(t, s.EachLexBlock(func(r models.Ref, b []int32) { got, toks = append(got, r), append(toks, b) }))
		assert.Equal(t, refs, got)
		assert.Equal(t, [][]int32{{1, 2, 3}, {1, 4}, {5}}, toks)
	})
	t.Run("no store", func(t *testing.T) { assert.NoError(t, noIndex().LexView().EachLexBlock(nil)) })
}

func TestMaintenance_AddSummary(t *testing.T) {
	t.Run("no structure", func(t *testing.T) {
		pm := noIndex()
		pm.Maintenance().AddSummary(models.SummaryRec{Text: "x"})
		assert.False(t, pm.HasIndex())
	})
	t.Run("the summary is found with its members", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 100, synthBlocks(20))
		pm.ReadView().Close()
		pm.Maintenance().AddSummary(models.SummaryRec{Text: "the zqmark3xx and its harbour3 surroundings", Members: []uint64{103}})
		got := pm.ReadView().Summaries("zqmark3xx harbour3", 1)
		require.Len(t, got, 1)
		assert.Equal(t, "the zqmark3xx and its harbour3 surroundings", got[0].Text)
		assert.Contains(t, got[0].Members, uint64(103))
	})
}

func TestMaintenance_RunSummaries(t *testing.T) {
	t.Run("no structure", func(t *testing.T) {
		recs, err := noIndex().Maintenance().RunSummaries(&fakeSum{}, 3)
		assert.NoError(t, err)
		assert.Empty(t, recs)
	})
}

func TestMaintenance_Revert(t *testing.T) {
	t.Run("a memory outside a set", func(t *testing.T) {
		assert.ErrorContains(t, ramMem().Maintenance().Revert(&models.RollbackPlan{PID: "group:x"}, nil), "Memories")
	})
	t.Run("a bad principal id", func(t *testing.T) {
		m, dir := open(t, testCfg())
		assert.ErrorIs(t, NewMemories(m, dir, structText).Maintenance().Revert(&models.RollbackPlan{PID: "x"}, nil), models.ErrBadID)
	})
}

func TestMaintenance_Compact(t *testing.T) {
	t.Run("the killed blocks leave the disk", func(t *testing.T) {
		e := twoTopicEnv(t)
		require.NoError(t, e.m.Global().Flush())
		n, err := e.m.Global().ForgetSource("doc1")
		require.NoError(t, err)
		st, err := e.pm.Maintenance().Compact()
		require.NoError(t, err)
		assert.Equal(t, n, st.Dropped)
		assert.Equal(t, 1, e.m.Global().Stats().Runs)
	})
	t.Run("no store", func(t *testing.T) {
		st, err := noIndex().Maintenance().Compact()
		assert.NoError(t, err)
		assert.Zero(t, st)
	})
}

func TestMaintenance_GC(t *testing.T) {
	t.Run("runs go when the last snapshot releases them", func(t *testing.T) {
		m, dir := open(t, testCfg())
		pm := NewMemories(m, dir, structText).Global()
		for i := int32(1); i < 3; i++ {
			addToks(t, m.Global(), "doc", []int32{i})
			require.NoError(t, m.Global().Flush())
		}
		s := pm.LexView()
		_, err := pm.Maintenance().Compact()
		require.NoError(t, err)
		assert.Zero(t, pm.Maintenance().GC(), "pinned")
		s.v.releaseRuns()
		s.v.snap.Release()
		s.v.closed = true
		assert.LessOrEqual(t, pm.Maintenance().GC(), 2)
		assert.Equal(t, 1, m.Global().Stats().Runs)
	})
	t.Run("no store", func(t *testing.T) { assert.Zero(t, noIndex().Maintenance().GC()) })
}

func TestWriter_Seal(t *testing.T) {
	t.Run("the tail becomes a run", func(t *testing.T) {
		e := twoTopicEnv(t)
		w := e.pm.AcquireWriter()
		defer w.Close()
		require.Positive(t, e.m.Global().Stats().TailBatches)
		require.NoError(t, w.Seal())
		assert.Zero(t, e.m.Global().Stats().TailBatches)
	})
	t.Run("no writer and no store", func(t *testing.T) {
		assert.NoError(t, (*Writer)(nil).Seal())
		w := noIndex().AcquireWriter()
		defer w.Close()
		assert.NoError(t, w.Seal())
	})
}

func TestMemory_ReadView(t *testing.T) {
	t.Run("the open unit is settled", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 1, synthBlocks(1))
		pm.ReadView().Close()
		assert.Equal(t, 1, pm.idx.bi.settleCalls)
		assert.False(t, pm.idx.bi.dirty)
	})
}

func TestSnapshot_SeqDocFreq(t *testing.T) {
	t.Run("blocks that hold the word", func(t *testing.T) {
		s, _ := lexSnap(t)
		assert.Equal(t, 1, s.SeqDocFreq([]int32{2, 3}, 5))
		assert.Zero(t, s.SeqDocFreq([]int32{1, 3}, 5))
	})
	t.Run("no store", func(t *testing.T) { assert.Zero(t, noIndex().LexView().SeqDocFreq([]int32{1}, 5)) })
}
