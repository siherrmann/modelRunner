package store

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"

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
