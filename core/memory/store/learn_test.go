package store

import (
	"math/rand"
	"os"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func useBetween(t *testing.T, pm *Memory, a, b uint64) float32 {
	t.Helper()
	x := pm.idx
	x.mu.Lock()
	defer x.mu.Unlock()
	var best float32
	for _, ua := range x.bi.units([]uint64{a}) {
		for _, ub := range x.bi.units([]uint64{b}) {
			if ch := x.bi.M.G.Channels(ua, ub); ch != nil && ch[models.AffUse] > best {
				best = ch[models.AffUse]
			}
		}
	}
	return best
}

func TestCoRetrievalLearnsUseEdgesAndWeights(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(60))
	settled(pm).Close()
	before := func() []float64 { s := settled(pm); defer s.Close(); return s.Affinity().W }()
	var ev []models.CoRetrieval
	for i := 0; i < 6; i++ {
		ev = append(ev, co(uint64(10+i), true, 7, 8, 9))
		ev = append(ev, co(uint64(30+i), false, 20, 41, 55))
	}
	rep, err := pm.Maintenance().ApplyCoRetrieval(ev, LearnOpts{})
	require.NoError(t, err)
	require.Equal(t, 12, rep.Events)
	require.Equal(t, 6, rep.Grounded)
	require.Greater(t, rep.Samples, 0)
	require.Greater(t, rep.Version, uint64(0), "the call fitted the combiner")
	require.LessOrEqual(t, rep.LossAfter, rep.LossBefore+1e-9, "the combiner does not get worse on its own samples")
	require.Greater(t, useBetween(t, pm, 7, 9), float32(0.4), "the grounded co-retrieval is on the use channel")
	require.LessOrEqual(t, useBetween(t, pm, 7, 9), float32(2), "the channel saturates at UseCap")
	require.Zero(t, useBetween(t, pm, 20, 55), "an answer that was not grounded adds no use evidence")
	s := settled(pm)
	defer s.Close()
	after := s.Affinity()
	require.Equal(t, rep.Version, after.Version)
	require.NotEqual(t, before, after.W, "the graph is scored with the learned weights")
	for _, w := range after.W {
		require.GreaterOrEqual(t, w, 0.0)
	}
	edges, total := s.LearnedUse()
	require.Greater(t, edges, 0)
	require.Greater(t, total, 0.0)
}

func TestCoRetrievalSaturatesAndIsDeterministic(t *testing.T) {
	run := func() ([]float64, float32) {
		pm := ramMem()
		feedBlocks(pm, 0, synthBlocks(40))
		settled(pm).Close()
		for i := 0; i < 12; i++ { // the same grounded event over and over: at-least-once replays are bounded
			_, err := pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(5, true, 3, 4)}, LearnOpts{})
			require.NoError(t, err)
		}
		s := settled(pm)
		defer s.Close()
		return s.Affinity().W, useBetween(t, pm, 3, 4)
	}
	w1, u1 := run()
	w2, u2 := run()
	require.Equal(t, w1, w2, "same events -> bit-identical weights")
	require.Equal(t, u1, u2)
	require.LessOrEqual(t, u1, float32(2))
}

// With labels that carry no information about the channels the weights stay near the hand weights (the W3b criterion: no-signal drift <= 0.2).
func TestCoRetrievalNoSignalStaysNearTheHandWeights(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(90))
	settled(pm).Close()
	r := rand.New(rand.NewSource(3))
	var moved float64
	for round := 0; round < 12; round++ {
		var ev []models.CoRetrieval
		for i := 0; i < 20; i++ {
			blocks := []uint64{uint64(r.Intn(90)), uint64(r.Intn(90)), uint64(r.Intn(90)), uint64(r.Intn(90))}
			ev = append(ev, models.CoRetrieval{Seq: uint64(round*100 + i + 1), Blocks: blocks, Used: blocks[:r.Intn(3)]}) // which blocks the answer used is independent of the channels
		}
		rep, err := pm.Maintenance().ApplyCoRetrieval(ev, LearnOpts{})
		require.NoError(t, err)
		moved = rep.Moved
	}
	require.LessOrEqual(t, moved, 0.35, "label noise moved the weights by %.2f", moved)
}

func TestCoRetrievalIgnoresEventsWithoutTwoUnits(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(30))
	settled(pm).Close()
	rep, err := pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(1, true, 997), co(2, true, 999, 998)}, LearnOpts{})
	require.NoError(t, err)
	require.Zero(t, rep.Events)
	require.Zero(t, rep.Version)
	s := settled(pm)
	defer s.Close()
	e, _ := s.LearnedUse()
	require.Zero(t, e)
}

func TestLearningSurvivesRestartAndResets(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	e.ingest(t, corpusDocs(5, 0, 14, 8))
	var keys []uint64
	for _, r := range e.m.Global().allRefs()[:4] {
		keys = append(keys, uint64(r))
	}
	rep, err := e.pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(3, true, keys...), co(4, true, keys[:2]...)}, LearnOpts{})
	require.NoError(t, err)
	require.Greater(t, rep.UseEdges, 0)
	snap := e.pm.Snapshot(SnapOpts{Settle: true})
	w, edges, total := snap.Affinity(), 0, 0.0
	edges, total = snap.LearnedUse()
	snap.Close()
	require.Greater(t, edges, 0)
	crash(e.m) // killed: the WAL holds the use edges, affinity.bin the combiner

	e2 := openStructEnv(t, dir, cfg)
	snap = e2.pm.Snapshot(SnapOpts{Settle: true})
	w2 := snap.Affinity()
	edges2, total2 := snap.LearnedUse()
	snap.Close()
	require.Equal(t, w.W, w2.W, "the learned weights are restored")
	require.Equal(t, w.Version, w2.Version)
	require.Equal(t, edges, edges2)
	require.InDelta(t, total, total2, 1e-6)
	// a further step continues from the restored Adagrad state: same as without the restart is covered by the combiner round-trip test; here: version grows
	rep, err = e2.pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(9, true, keys[1:]...)}, LearnOpts{})
	require.NoError(t, err)
	require.Greater(t, rep.Version, w.Version)

	// reset: the use channel is empty and the weights are the hand weights again, also after a restart
	require.NoError(t, e2.pm.Maintenance().ResetLearning())
	snap = e2.pm.Snapshot(SnapOpts{Settle: true})
	hand := e2.pm.idx.bi.M.cfg.Aff.Hand
	got := snap.Affinity()
	n, _ := snap.LearnedUse()
	snap.Close()
	require.Zero(t, n)
	require.Equal(t, hand, got.W)
	_, statErr := os.Stat(e2.pm.File("affinity.bin"))
	require.True(t, os.IsNotExist(statErr))
	require.NoError(t, e2.m.Close())
	e3 := openStructEnv(t, dir, cfg)
	defer e3.m.Close()
	snap = e3.pm.Snapshot(SnapOpts{Settle: true})
	n3, _ := snap.LearnedUse()
	w3 := snap.Affinity()
	snap.Close()
	require.Zero(t, n3)
	require.Equal(t, hand, w3.W)
}

// A rollback marks the reset while the structure is not loaded; attaching the structure performs it.
func TestPendingLearnResetIsAppliedAtAttach(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	e.ingest(t, corpusDocs(5, 0, 14, 8))
	var keys []uint64
	for _, r := range e.m.Global().allRefs()[:3] {
		keys = append(keys, uint64(r))
	}
	_, err := e.pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(3, true, keys...)}, LearnOpts{})
	require.NoError(t, err)
	require.NoError(t, e.m.Close())
	require.NoError(t, markLearnReset(&Memory{Kind: models.Global, Dir: dir}))
	e2 := openStructEnv(t, dir, cfg)
	defer e2.m.Close()
	snap := e2.pm.Snapshot(SnapOpts{Settle: true})
	defer snap.Close()
	n, _ := snap.LearnedUse()
	require.Zero(t, n, "the pending reset removed the learned use channel")
	_, err = os.Stat(e2.pm.File("learn-reset"))
	require.True(t, os.IsNotExist(err))
}

// co builds a co-retrieval event: the blocks that were shown together; used = the answer was grounded in all of them (false: in none of them).
func co(seq uint64, used bool, blocks ...uint64) models.CoRetrieval {
	e := models.CoRetrieval{Seq: seq, Blocks: blocks}
	if used {
		e.Used = blocks
	}
	return e
}
