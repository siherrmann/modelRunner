package brain

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// The outcome log of a principal: a real turn writes one recall record per principal whose blocks it showed (an ephemeral turn writes none), the
// worker applies the log to the affinity incrementally (ApplyLearning), NoLearn is the "learning off" control arm, tool results are recorded with
// NoteOutcome, and the idle tick starts a training cycle only when idle enough with enough new verified outcomes.
func TestBrainOutcomeLogAndLearningTiny(t *testing.T) {
	for _, plat := range llmtest.SupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) { brainOutcomeRun(t, plat) })
	}
}

func brainOutcomeRun(t *testing.T, plat gpuer.Platform) {
	dir := t.TempDir()
	e, _ := tinyTextMemory(t, plat, dir, 60)
	defer e.Close()
	ctx := context.Background()
	var turns [][2]string
	for i := 0; i < 24; i++ {
		turns = append(turns, [2]string{tinyWord(30, i), tinyWord(20, i+50)})
	}
	require.NoError(t, e.AppendTurns("alice", turns))
	require.NoError(t, e.Activate("alice"))
	ol := e.upm.OutcomeLog()
	t.Cleanup(func() { _ = ol.Close() })

	// an ephemeral question leaves no record, a real one does
	_, err := e.Chat(ctx, "alice", tinyWord(30, 3), ChatOptions{MaxTokens: 2, Ephemeral: true})
	require.NoError(t, err)
	require.Empty(t, ol.All())
	for i := 0; i < 3; i++ {
		_, err = e.Chat(ctx, "alice", tinyWord(30, 3), ChatOptions{MaxTokens: 2})
		require.NoError(t, err)
	}
	recs := ol.All()
	require.NotEmpty(t, recs, "the retrieved blocks must have been logged")
	for _, r := range recs {
		require.Equal(t, models.OutcomeRecall, r.Kind)
		require.GreaterOrEqual(t, len(r.Refs), 2)
		require.NotEmpty(t, r.Q, "the question is logged as a hash")
		require.NotZero(t, r.T)
	}

	// the control arm "learning off": nothing is applied, the log keeps growing
	e.NoLearn = true
	got, err := e.ApplyLearning()
	require.NoError(t, err)
	require.Empty(t, got)
	_, err = e.LearnTick(ctx)
	require.NoError(t, err)
	e.NoLearn = false
	// learning on: the records are applied from the watermark, a second call has nothing new
	got, err = e.ApplyLearning()
	require.NoError(t, err)
	require.Equal(t, len(recs), got[e.upm.PID].Scanned)
	got, err = e.ApplyLearning()
	require.NoError(t, err)
	require.Zero(t, got[e.upm.PID].Scanned)

	// a verified tool result of the coder, and the user's verdict
	seq, err := e.NoteOutcome("list the go files", "ls *.go", models.ClassOK, nil)
	require.NoError(t, err)
	require.NotZero(t, seq)
	require.NoError(t, e.MarkLast(worker.VerdictGood))
	all := ol.All()
	require.Equal(t, models.OutcomeTool, all[len(all)-2].Kind)
	require.Equal(t, models.OutcomeJudge, all[len(all)-1].Kind)
	require.Equal(t, int8(1), all[len(all)-1].Judge)

	// the idle tick: not idle -> wait; idle but too few verified outcomes -> wait; then it launches once and respects the interval
	launches := 0
	now := time.Now()
	e.LearnTrainer = worker.TrainerFunc(func(context.Context, string) error { launches++; return nil })
	e.LearnPolicy = worker.SchedulePolicy{MinIdle: time.Minute, MinNew: 3, MinInterval: time.Hour, MaxPerDay: 5}
	w := e.learnWorker()
	w.Now = func() time.Time { return now }
	w.LastActive = func() time.Time { return now.Add(-time.Hour) }
	rep, err := w.Tick(ctx)
	require.NoError(t, err)
	require.False(t, rep.Decision.Run, rep.Decision.Reason) // one verified outcome, three needed
	for i := 0; i < 3; i++ {
		_, err = e.NoteOutcome("task", "ls "+tinyWord(5, i), models.ClassOK, nil)
		require.NoError(t, err)
	}
	rep, err = w.Tick(ctx)
	require.NoError(t, err)
	require.True(t, rep.Trained, rep.Decision.Reason)
	require.Equal(t, 1, launches)
	rep, err = w.Tick(ctx)
	require.NoError(t, err)
	require.False(t, rep.Decision.Run)
	require.Equal(t, 1, launches, "the interval between jobs is respected")
}
