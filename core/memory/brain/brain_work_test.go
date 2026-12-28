package brain

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func TestEndless_StartIdleWorker(t *testing.T) {
	t.Run("without an active user the global groups get their summaries", func(t *testing.T) {
		e := tinyMemory(t)
		for i := 0; i < 150; i++ {
			topic := []string{"harbour", "orchard", "foundry", "library"}[(i/10)%4]
			feedStruct(e.mem.Global(), models.Ref(3000+i), strings.Repeat(fmt.Sprintf("%s%d common%d ", topic, i%7, i%3), 30))
		}
		e.SummarizerOverride = &fakeSummarizer{}
		_, before := e.IdleSummariesPending()
		require.Positive(t, before)
		stop := e.StartIdleWorker(context.Background(), time.Millisecond)
		assert.Eventually(t, func() bool { _, g := e.IdleSummariesPending(); return g < before }, 20*time.Second, 50*time.Millisecond)
		stop()
	})
}

func TestEndless_learnMemories(t *testing.T) {
	t.Run("the user, the global scope and the loaded groups", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		assert.Len(t, e.learnMemories(), 1, "nobody is active: the global scope alone")
		require.NoError(t, e.ActivateAs("bob", []string{"crew"}))
		var pids []string
		for _, m := range e.learnMemories() {
			pids = append(pids, m.PID)
		}
		assert.Equal(t, []string{"user:bob", e.mem.Global().PID, "group:crew"}, pids)
	})
}

func TestEndless_learnWorker(t *testing.T) {
	t.Run("an unset policy is the default schedule", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Equal(t, worker.DefaultSchedule(), e.learnWorker().Policy)
		e.LearnPolicy = worker.SchedulePolicy{MinNew: 7}
		assert.Equal(t, 7, e.learnWorker().Policy.MinNew)
	})
	t.Run("the trace pool belongs to an active user", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Nil(t, e.learnWorker().Pool(""))
		require.NoError(t, e.Activate("alice"))
		pool := e.learnWorker().Pool("alice")
		require.NotNil(t, pool)
		dir, err := e.MonitorDir("user:alice")
		require.NoError(t, err)
		assert.Equal(t, dir, pool.Dir)
	})
	t.Run("a tick takes the turn lock and gives it back", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Activate("alice"))
		e.lastActive.Store(time.Now().UnixNano())
		e.LearnTrainer = worker.TrainerFunc(func(context.Context, string) error { return nil })
		w := e.learnWorker()
		assert.WithinDuration(t, time.Now(), w.LastActive(), time.Minute)
		rep, err := w.Tick(context.Background())
		require.NoError(t, err)
		assert.False(t, rep.Trained, "a turn just happened")
		require.True(t, e.turnMu.TryLock())
		e.turnMu.Unlock()
	})
}

func TestEndless_LearnTick(t *testing.T) {
	t.Run("nobody active is a no-op", func(t *testing.T) {
		rep, err := tinyMemory(t).LearnTick(context.Background())
		require.NoError(t, err)
		assert.Empty(t, rep.Affinity)
	})
}

func TestEndless_NoteOutcome(t *testing.T) {
	t.Run("nobody active is an error", func(t *testing.T) {
		seq, err := tinyMemory(t).NoteOutcome("list", "ls", models.ClassOK, nil)
		assert.ErrorContains(t, err, "no active user")
		assert.Zero(t, seq)
	})
	t.Run("a result keeps its call, class and writer", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Activate("alice"))
		t.Cleanup(func() { _ = e.upm.OutcomeLog().Close() })
		_, err := e.NoteOutcome("list the files", "ls", models.ClassOK, nil)
		require.NoError(t, err)
		all := e.upm.OutcomeLog().All()
		require.Len(t, all, 1)
		assert.Equal(t, "ls", all[0].Call)
		assert.Equal(t, models.ClassOK, all[0].Class)
		assert.Equal(t, e.mgr.MemberID("alice"), all[0].Member)
	})
}

func TestEndless_member(t *testing.T) {
	t.Run("is the writer id of the active user, 0 without one", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Zero(t, e.member())
		require.NoError(t, e.Activate("alice"))
		assert.NotZero(t, e.member())
		assert.Equal(t, e.mgr.MemberID("alice"), e.member())
	})
}

func TestEndless_stackName(t *testing.T) {
	t.Run("names the loaded adapters and is empty without slots", func(t *testing.T) {
		dir := t.TempDir()
		mgr := testScopeManager(t, dir+"/g")
		e := &Endless{mgr: mgr}
		assert.Empty(t, e.stackName())
		slots := llm.NewAdapterSlotsFor(&fakeTarget{rank: 8}, "fp")
		reg := worker.PrincipalAdapterRegistry(dir+"/adapters", mgr)
		e.AttachAdapters(slots, reg)
		require.NoError(t, actAs(t, e, "alice"))
		none := e.stackName()
		promoteAdapter(t, reg, dir, "user:alice", 4, 1)
		require.NoError(t, e.applyPrincipalAdapters())
		assert.NotEqual(t, none, e.stackName())
		assert.Equal(t, slots.Signature(), e.stackName())
	})
}

func TestEndless_MarkLast(t *testing.T) {
	t.Run("without an exchange there is nothing to judge", func(t *testing.T) {
		assert.Error(t, tinyMemory(t).MarkLast(worker.VerdictGood))
	})
	t.Run("a bad verdict is a negative judgement in the outcome log", func(t *testing.T) {
		e := tinyMemory(t)
		_, err := e.Chat(context.Background(), "alice", "hello there", ChatOptions{MaxTokens: 2})
		require.NoError(t, err)
		t.Cleanup(func() { _ = e.upm.OutcomeLog().Close() })
		_, err = e.NoteOutcome("list", "ls", models.ClassOK, nil)
		require.NoError(t, err)
		require.NoError(t, e.MarkLast(worker.VerdictBad))
		all := e.upm.OutcomeLog().All()
		require.Len(t, all, 2)
		assert.Equal(t, models.OutcomeJudge, all[1].Kind)
		assert.Equal(t, int8(-1), all[1].Judge)
	})
}

func TestEndless_AttachAdapters(t *testing.T) {
	mgr := testScopeManager(t, t.TempDir())
	e := &Endless{mgr: mgr}
	t.Run("a plain registry keeps the adapters of a principal in the state directory of the principal", func(t *testing.T) {
		require.NoError(t, mgr.CreatePrincipal(admin, "crew", "boss"))
		reg := worker.NewAdapterRegistry(t.TempDir())
		e.AttachAdapters(nil, reg)
		want, err := mgr.PrincipalDir("group:crew")
		require.NoError(t, err)
		require.NotNil(t, reg.PrincipalRoot)
		assert.Equal(t, want, reg.PrincipalRoot("group:crew"))
	})
	t.Run("a registry with its own root keeps it", func(t *testing.T) {
		reg := worker.NewAdapterRegistry(t.TempDir())
		reg.PrincipalRoot = func(string) string { return "mine" }
		e.AttachAdapters(nil, reg)
		assert.Equal(t, "mine", reg.PrincipalRoot("group:crew"))
	})
}

func TestEndless_actingPrincipals(t *testing.T) {
	t.Run("nobody active acts as nobody, a removed member no longer as the group", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Nil(t, e.actingPrincipals())
		createCrew(t, e)
		require.NoError(t, e.ActivateAs("bob", []string{"crew"}))
		assert.Equal(t, []string{"group:crew", "user:bob"}, e.actingPrincipals())
		require.NoError(t, e.mgr.DeleteMember(admin, "crew", "bob"))
		assert.Equal(t, []string{"user:bob"}, e.actingPrincipals())
	})
}

func TestEndless_CreateRollback(t *testing.T) {
	t.Run("a stranger may not roll a user back", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{"hello", "world"}}))
		_, err := e.CreateRollback(models.Principal{User: "mallory"}, models.RollbackSpec{Principal: "user:alice", HasEpoch: true})
		assert.ErrorIs(t, err, models.ErrDenied)
		assert.Equal(t, "alice", e.ActingUser())
	})
}

func TestEndlessAdmin_PlanRollback(t *testing.T) {
	t.Run("the dry run counts the writes of a member and changes nothing", func(t *testing.T) {
		a, blocks := crewAdmin(t)
		plan, err := a.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "crew", Contributor: "bob"})
		require.NoError(t, err)
		assert.Equal(t, int(blocks), plan.Blocks)
		st, err := a.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Equal(t, blocks, st.Blocks)
	})
	t.Run("a stranger is refused", func(t *testing.T) {
		a, _ := crewAdmin(t)
		_, err := a.PlanRollback(models.Principal{User: "mallory"}, models.RollbackSpec{Principal: "crew", Contributor: "bob"})
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestEndlessAdmin_CreateRollback(t *testing.T) {
	t.Run("removes the writes of a member without a model", func(t *testing.T) {
		a, _ := crewAdmin(t)
		_, err := a.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "crew", Contributor: "bob", Reason: "hacked"})
		require.NoError(t, err)
		st, err := a.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Zero(t, st.Blocks)
		h, err := a.Manager().ListRollback("group:crew")
		require.NoError(t, err)
		require.Len(t, h, 1)
		assert.Equal(t, "hacked", h[0].Spec.Reason)
	})
}

func TestEndlessAdmin_ResumeRollback(t *testing.T) {
	t.Run("nothing interrupted, nothing resumed", func(t *testing.T) {
		a, _ := crewAdmin(t)
		done, err := a.ResumeRollback()
		require.NoError(t, err)
		assert.Empty(t, done)
	})
	t.Run("finishes a rollback a crash interrupted", func(t *testing.T) {
		a, _ := crewAdmin(t)
		crashRollback(t, "content", func() error {
			_, err := a.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "crew", Contributor: "bob"})
			return err
		})
		require.Equal(t, []string{"group:crew"}, a.Manager().PendingRollbacks())
		done, err := a.ResumeRollback()
		require.NoError(t, err)
		assert.Equal(t, []string{"group:crew"}, done)
		assert.Empty(t, a.Manager().PendingRollbacks())
		st, err := a.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Zero(t, st.Blocks)
	})
}
