package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreateOutcome(t *testing.T) {
	ctx := context.Background()
	t.Run("a tool result is appended with its class", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		o, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "list files", Call: "ls", Class: model.CLASS_OK, Refs: []uint64{1}})
		require.NoError(t, err)
		assert.Equal(t, "group:team", o.Principal)
		assert.Equal(t, model.OUTCOME_TOOL, o.Kind)
		assert.Equal(t, "ok", o.Class)
		assert.NotZero(t, o.Seq)
		assert.NotZero(t, o.Time)
	})
	t.Run("without a class it is derived from the exit code", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		exit := 1
		o, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "build", Call: "make", Exit: &exit, Output: "boom"})
		require.NoError(t, err)
		assert.Equal(t, string(models.ClassifyResult(1, "boom")), o.Class)
	})
	t.Run("an unknown class is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "t", Call: "c", Class: "great"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "nobody", Task: "t", Call: "c"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_ListOutcome(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	for _, call := range []string{"a", "b", "c"} {
		_, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "task " + call, Call: call, Class: model.CLASS_OK})
		require.NoError(t, err)
	}
	require.NoError(t, mr.JudgeOutcome(ctx, "team", 0, false))
	t.Run("the records in their order with the judgement", func(t *testing.T) {
		os, err := mr.ListOutcome(ctx, model.OutcomeFilter{Principal: "team"})
		require.NoError(t, err)
		require.Len(t, os, 3)
		assert.Equal(t, "a", os[0].Call)
		assert.Equal(t, "bad", os[2].Judgement)
		assert.Empty(t, os[0].Judgement)
	})
	t.Run("a limit keeps the newest", func(t *testing.T) {
		os, err := mr.ListOutcome(ctx, model.OutcomeFilter{Principal: "team", Limit: 2})
		require.NoError(t, err)
		require.Len(t, os, 2)
		assert.Equal(t, "b", os[0].Call)
	})
	t.Run("an empty log has no records", func(t *testing.T) {
		os, err := mr.ListOutcome(ctx, model.OutcomeFilter{Principal: "user:alice"})
		require.NoError(t, err)
		assert.Empty(t, os)
	})
}

func TestModelRunner_JudgeOutcome(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	first, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "t1", Call: "c1", Class: model.CLASS_OK})
	require.NoError(t, err)
	_, err = mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "t2", Call: "c2", Class: model.CLASS_OK})
	require.NoError(t, err)
	t.Run("a record is judged by its number", func(t *testing.T) {
		require.NoError(t, mr.JudgeOutcome(ctx, "team", first.Seq, true))
		os, err := mr.ListOutcome(ctx, model.OutcomeFilter{Principal: "team"})
		require.NoError(t, err)
		assert.Equal(t, "good", os[0].Judgement)
		assert.Empty(t, os[1].Judgement)
	})
	t.Run("an unknown record is not found", func(t *testing.T) {
		assert.ErrorIs(t, mr.JudgeOutcome(ctx, "team", 999, true), model.ErrNotFound)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		assert.ErrorIs(t, mr.JudgeOutcome(ctx, "nobody", 0, true), model.ErrNotFound)
	})
}

func Test_hasOutcome(t *testing.T) {
	rs := []models.Outcome{{Seq: 1, Kind: models.OutcomeTool}, {Seq: 2, Kind: models.OutcomeJudge, Of: 1}}
	t.Run("a tool record is there", func(t *testing.T) {
		assert.True(t, hasOutcome(rs, 1))
	})
	t.Run("a judgement is no record to judge", func(t *testing.T) {
		assert.False(t, hasOutcome(rs, 2))
	})
	t.Run("a missing number is not there", func(t *testing.T) {
		assert.False(t, hasOutcome(rs, 3))
	})
}

func Test_outcomesFrom(t *testing.T) {
	t.Run("judgements fold into the records they judge", func(t *testing.T) {
		rs := []models.Outcome{
			{Seq: 1, Kind: models.OutcomeTool, Task: "t1", Call: "c1"},
			{Seq: 2, Kind: models.OutcomeRecall, Q: "q"},
			{Seq: 3, Kind: models.OutcomeJudge, Of: 1, Judge: 1},
			{Seq: 4, Kind: models.OutcomeJudge, Of: 0, Judge: -1},
			{Seq: 5, Kind: models.OutcomeJudge, Of: 9, Judge: 1},
		}
		out := outcomesFrom("group:team", rs)
		require.Len(t, out, 2)
		assert.Equal(t, "good", out[0].Judgement)
		assert.Equal(t, "bad", out[1].Judgement)
	})
	t.Run("a judgement before any record is dropped", func(t *testing.T) {
		out := outcomesFrom("group:team", []models.Outcome{{Seq: 1, Kind: models.OutcomeJudge, Of: 0, Judge: 1}})
		assert.Empty(t, out)
		assert.NotNil(t, out)
	})
}

func Test_outcomeFrom(t *testing.T) {
	t.Run("a tool record", func(t *testing.T) {
		o := outcomeFrom("group:team", models.Outcome{Seq: 4, T: 9, Kind: models.OutcomeTool, Task: "t", Call: "c", Class: models.OutcomeClass("ok"), Refs: []uint64{7}})
		assert.Equal(t, model.Outcome{Principal: "group:team", Kind: model.OUTCOME_TOOL, Task: "t", Call: "c", Class: "ok", Refs: []uint64{7}, Seq: 4, Time: 9}, o)
	})
	t.Run("a recall record has its question as task", func(t *testing.T) {
		o := outcomeFrom("user:alice", models.Outcome{Seq: 2, Kind: models.OutcomeRecall, Q: "where?"})
		assert.Equal(t, model.OUTCOME_RECALL, o.Kind)
		assert.Equal(t, "where?", o.Task)
		assert.Empty(t, o.Call)
	})
}
