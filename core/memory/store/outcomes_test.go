package store

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func newLog(t *testing.T, kind models.Kind) *OutcomeLog {
	t.Helper()
	ol := (&Memory{Kind: kind, Dir: t.TempDir()}).OutcomeLog()
	t.Cleanup(func() { _ = ol.Close() }) // Windows cannot remove a directory with an open file
	return ol
}

func TestOutcomeLogAppendScanAndWatermark(t *testing.T) {
	ol := newLog(t, models.User)
	require.Empty(t, ol.All(), "a log that does not exist is empty")
	seq1, err := ol.Append(models.Outcome{Kind: models.OutcomeRecall, Q: "h1", Refs: []uint64{1, 2}, Ground: []uint64{2}})
	require.NoError(t, err)
	seq2, err := ol.CreateOutcome("list the go files in pkg", "  ls   pkg/*.go ", models.ClassOK, []uint64{1}, 3)
	require.NoError(t, err)
	require.Greater(t, seq2, seq1, "Seq is a strictly increasing clock")
	_, err = ol.JudgeOutcome(seq2, 1, 3)
	require.NoError(t, err)
	all := ol.All()
	require.Len(t, all, 3)
	require.Equal(t, "ls pkg/*.go", all[1].Call, "the call is stored normalised")
	require.NotZero(t, all[0].T)
	require.Equal(t, models.OutcomeJudge, all[2].Kind)
	// incremental reading: the mark behind the last record handled reads nothing, then exactly the new records
	var seen []models.OutcomeKind
	mark, reset, err := ol.Scan(OutcomeMark{}, func(r models.Outcome) bool { seen = append(seen, r.Kind); return true })
	require.NoError(t, err)
	require.False(t, reset)
	require.Len(t, seen, 3)
	require.NoError(t, ol.SetWatermark(WatermarkAffinity, mark))
	require.Equal(t, mark, ol.Watermark(WatermarkAffinity))
	require.Equal(t, OutcomeMark{}, ol.Watermark(WatermarkTraining), "watermarks are per consumer")
	n := 0
	mark2, _, err := ol.Scan(ol.Watermark(WatermarkAffinity), func(models.Outcome) bool { n++; return true })
	require.NoError(t, err)
	require.Zero(t, n)
	require.Equal(t, mark, mark2)
	_, err = ol.CreateOutcome("t2", "cat x", models.ClassMissingPath, nil, 0)
	require.NoError(t, err)
	var got []models.Outcome
	_, _, err = ol.Scan(mark, func(r models.Outcome) bool { got = append(got, r); return true })
	require.NoError(t, err)
	require.Len(t, got, 1, "only the record after the watermark")
	require.Equal(t, models.ClassMissingPath, got[0].Class)
	// invalid input never reaches the log
	_, err = ol.CreateOutcome("", "cat x", models.ClassOK, nil, 0)
	require.Error(t, err)
	_, err = ol.CreateOutcome("t", "cat x", models.OutcomeClass("weird"), nil, 0)
	require.Error(t, err)
	_, err = ol.JudgeOutcome(0, 2, 0)
	require.Error(t, err)
	_, err = ol.Append(models.Outcome{})
	require.Error(t, err)
	// scan stops where fn says and the mark is right behind that record
	first := OutcomeMark{}
	cnt := 0
	stop, _, err := ol.Scan(first, func(models.Outcome) bool { cnt++; return cnt < 2 })
	require.NoError(t, err)
	rest := 0
	_, _, _ = ol.Scan(stop, func(models.Outcome) bool { rest++; return true })
	require.Equal(t, 2, cnt)
	require.Equal(t, 2, rest, "4 records, 2 handled, 2 left")
}

func TestOutcomeLogGlobalNameAndRAMMemory(t *testing.T) {
	dir := t.TempDir()
	g := (&Memory{Kind: models.Global, Dir: dir}).OutcomeLog()
	t.Cleanup(func() { _ = g.Close() })
	_, err := g.Append(models.Outcome{Kind: models.OutcomeRecall, Refs: []uint64{1, 2}})
	require.NoError(t, err)
	_, err = os.Stat(filepath.Join(dir, "global-outcomes"))
	require.NoError(t, err)
	ram := ramMem().OutcomeLog()
	_, err = ram.Append(models.Outcome{Kind: models.OutcomeRecall})
	require.Error(t, err, "a RAM-only memory has no outcome directory")
	require.Empty(t, ram.All())
}

func TestOutcomeLogRevert(t *testing.T) {
	ol := newLog(t, models.User)
	add := func(o models.Outcome) uint64 {
		s, err := ol.Append(o)
		require.NoError(t, err)
		return s
	}
	keep := add(models.Outcome{Kind: models.OutcomeRecall, Epoch: 3, Refs: []uint64{10, 11}, Ground: []uint64{10}, Member: 1})
	late := add(models.Outcome{Kind: models.OutcomeRecall, Epoch: 9, Refs: []uint64{10, 12}, Member: 1})
	evid := add(models.Outcome{Kind: models.OutcomeTool, Epoch: 4, Task: "t", Call: "c", Class: models.ClassOK, Refs: []uint64{99}, Member: 1})
	other := add(models.Outcome{Kind: models.OutcomeTool, Epoch: 5, Task: "t2", Call: "c2", Class: models.ClassOK, Member: 2})
	noep := add(models.Outcome{Kind: models.OutcomeTool, Task: "t3", Call: "c3", Class: models.ClassOK, T: 1000})
	add(models.Outcome{Kind: models.OutcomeJudge, Epoch: 4, Judge: 1, Of: late}) // judges a record that goes
	add(models.Outcome{Kind: models.OutcomeJudge, Epoch: 4, Judge: -1, Of: keep})
	mark, _, _ := ol.Scan(OutcomeMark{}, func(models.Outcome) bool { return true })
	require.NoError(t, ol.SetWatermark(WatermarkAffinity, mark))

	// nothing to drop: the log is not rewritten (same generation, the watermark stays valid)
	n, err := ol.Revert(&models.RollbackPlan{})
	require.NoError(t, err)
	require.Zero(t, n)
	require.Equal(t, mark, ol.Watermark(WatermarkAffinity))

	// epoch cut 5 + a removed block + the records of contributor 2 since forever
	p := &models.RollbackPlan{HasCut: true, CutSeq: 5, CutTimeMs: 500, Refs: []uint64{99}, Member: 2}
	n, err = ol.Revert(p)
	require.NoError(t, err)
	require.Equal(t, 5, n, "late (epoch 9), the judgement of late, the tool record on block 99, contributor 2's record and the epochless record cut by time")
	left := map[uint64]bool{}
	for _, r := range ol.All() {
		left[r.Seq] = true
	}
	require.True(t, left[keep])
	require.True(t, left[noep] == false, "a record without an epoch is cut by time: T 1000 > cut 500+1 s")
	require.False(t, left[late])
	require.False(t, left[evid])
	require.False(t, left[other])
	require.Len(t, left, 2, "keep and its judgement")

	// the watermark of the old generation is recognised as stale: the scan restarts at the beginning and says so
	n2 := 0
	_, reset, err := ol.Scan(ol.Watermark(WatermarkAffinity), func(models.Outcome) bool { n2++; return true })
	require.NoError(t, err)
	require.True(t, reset)
	require.Equal(t, 2, n2)

	// appends continue after a rewrite
	_, err = ol.CreateOutcome("t4", "c4", models.ClassOK, nil, 0)
	require.NoError(t, err)
	require.Len(t, ol.All(), 3)
}

func TestOutcomeLogRecoversAnInterruptedRewrite(t *testing.T) {
	ol := newLog(t, models.User)
	_, err := ol.CreateOutcome("t", "c", models.ClassOK, nil, 0)
	require.NoError(t, err)
	// a crash between "move the old log away" and "move the new one in"
	require.NoError(t, ol.Close())
	require.NoError(t, os.Rename(ol.dir, ol.dir+".old"))
	require.NoError(t, os.MkdirAll(ol.dir+".new", 0o755))
	require.Len(t, ol.All(), 1, "the old log is back")
	_, err = os.Stat(ol.dir + ".new")
	require.True(t, os.IsNotExist(err), "the half-written new log is dropped")
	// a torn tail is ignored: garbage after the last record
	segs, _ := filepath.Glob(filepath.Join(ol.dir, "*.seg"))
	require.NotEmpty(t, segs)
	f, err := os.OpenFile(segs[0], os.O_APPEND|os.O_WRONLY, 0)
	require.NoError(t, err)
	_, _ = f.Write([]byte("torn-record-garbage"))
	require.NoError(t, f.Close())
	require.Len(t, ol.All(), 1)
}
