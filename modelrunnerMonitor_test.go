package modelrunner

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/model"
)

// seedLarge is seedTeam with 40 more blocks of alice in team: enough cloze
// items for the gate to decide.
func seedLarge(t *testing.T, mgr *store.Manager) {
	t.Helper()
	seedTeam(t, mgr)
	c, err := mgr.Context(models.Principal{User: "alice", Acting: []string{"group:team"}})
	require.NoError(t, err)
	_, err = c.AppendStreamTo("group:team", testBlocks(40, 2000))
	require.NoError(t, err)
}

// fakeMeasurer scores every cloze item of a stack with the loss of its
// name and answers every prompt with "ok".
type fakeMeasurer struct{ loss map[string]float64 }

// Cloze scores every item with the stack's loss, none reconstructed exactly.
func (f *fakeMeasurer) Cloze(_ context.Context, fs *worker.FrozenSet, st worker.StackRef) (gate.ClozeScores, error) {
	var c gate.ClozeScores
	for i := range fs.Items {
		c.Loss = append(c.Loss, f.loss[st.Name]+float64(i%3)*0.01)
		c.Tokens = append(c.Tokens, 4)
		c.Exact = append(c.Exact, false)
	}
	return c, nil
}

// Answer answers "ok" to every prompt.
func (f *fakeMeasurer) Answer(_ context.Context, _ worker.StackRef, ps []worker.Prompt) ([]string, error) {
	out := make([]string, len(ps))
	for i := range out {
		out[i] = "ok"
	}
	return out, nil
}

// withMonitor runs f on the monitors of pid of mr's memory.
func withMonitor(t *testing.T, mr *ModelRunner, pid string, f func(p *principalMonitor)) {
	t.Helper()
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, pid)
		require.NoError(t, err)
		f(p)
		return nil
	}))
}

func TestModelRunner_GetMonitor(t *testing.T) {
	ctx := context.Background()
	t.Run("the stored view of a principal without measurements", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		mo, err := mr.GetMonitor(ctx, "team")
		require.NoError(t, err)
		assert.Equal(t, "group:team", mo.Principal)
		assert.True(t, mo.Passed)
		assert.Contains(t, mo.Report, "adapter versions: 0")
		assert.Contains(t, mo.Report, "outcome log: empty")
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.GetMonitor(ctx, "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_RunMonitor(t *testing.T) {
	ctx := context.Background()
	t.Run("a run without a model is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.RunMonitor(ctx, "team", model.MonitorOptions{})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("without an active version there is nothing to monitor", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		addTinyLLM(t, mr, "llm")
		_, err := mr.RunMonitor(ctx, "team", model.MonitorOptions{Model: "llm"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("an unknown principal is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		addTinyLLM(t, mr, "llm")
		_, err := mr.RunMonitor(ctx, "nobody", model.MonitorOptions{Model: "llm"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func TestModelRunner_FreezeMonitor(t *testing.T) {
	ctx := context.Background()
	t.Run("exactly one set is frozen", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.FreezeMonitor(ctx, "team", model.FreezeOptions{})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.FreezeMonitor(ctx, "team", model.FreezeOptions{Tools: true, Overview: "q.jsonl"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("a cloze set needs a model", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.FreezeMonitor(ctx, "team", model.FreezeOptions{Cloze: true})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("the tool set comes from the verified outcomes", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "open the handler", Call: "file open a.go", Class: model.CLASS_OK})
		require.NoError(t, err)
		mo, err := mr.FreezeMonitor(ctx, "team", model.FreezeOptions{Tools: true})
		require.NoError(t, err)
		assert.Contains(t, mo.Report, "froze tool task set")
		got, err := mr.GetMonitor(ctx, "team")
		require.NoError(t, err)
		assert.Contains(t, got.Report, "frozen tools tasks (M1)")
	})
	t.Run("the overview set comes from a question file", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		p := filepath.Join(t.TempDir(), "q.jsonl")
		require.NoError(t, os.WriteFile(p, []byte(`{"task":"what does the handler do?","accept":["handler"]}`+"\n"), 0o600))
		mo, err := mr.FreezeMonitor(ctx, "team", model.FreezeOptions{Overview: p})
		require.NoError(t, err)
		assert.Contains(t, mo.Report, "froze overview question set")
	})
	t.Run("units the model reads as too few words freeze no cloze set", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		addTinyLLM(t, mr, "llm")
		_, err := mr.FreezeMonitor(ctx, "team", model.FreezeOptions{Cloze: true, Model: "llm"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func Test_memory_monitor(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("the monitors of a group under its role", func(t *testing.T) {
			p, err := m.monitor(mgr, "team")
			require.NoError(t, err)
			assert.Equal(t, "group:team", p.pid)
			assert.Equal(t, "principal:group:team", p.role)
			assert.Equal(t, "monitor", filepath.Base(p.mdir))
		})
		t.Run("an unknown principal is no principal", func(t *testing.T) {
			_, err := m.monitor(mgr, "nobody")
			assert.ErrorIs(t, err, models.ErrNoPrincipal)
		})
		return nil
	}))
}

func Test_principalMonitor_epoch(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		t.Run("the write epoch of the principal's store", func(t *testing.T) {
			assert.Equal(t, p.pm.Scope.WriteEpoch(), p.epoch())
			assert.NotZero(t, p.epoch())
		})
	})
}

func Test_principalMonitor_passed(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		t.Run("true before any measurement", func(t *testing.T) {
			assert.True(t, p.passed())
		})
		t.Run("false after a rejecting measurement", func(t *testing.T) {
			require.NoError(t, p.ms.Append(worker.MetricRecord{Kind: "monitor", Note: "reject"}))
			assert.False(t, p.passed())
		})
		t.Run("a gate record is no measurement", func(t *testing.T) {
			require.NoError(t, p.ms.Append(worker.MetricRecord{Kind: "gate", Note: "promote"}))
			assert.False(t, p.passed())
		})
	})
}

func TestModelRunner_measurer(t *testing.T) {
	t.Run("the measurer works on the checkpoint and the principal's registry", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		path := addTinyLLM(t, mr, "llm")
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			meas, err := mr.measurer(p, path)
			require.NoError(t, err)
			defer meas.Close()
			assert.Equal(t, "group:team", meas.PID)
			assert.Same(t, p.reg, meas.Reg)
			assert.Equal(t, filepath.Join(p.mdir, "work"), meas.Work)
		})
	})
	t.Run("a missing checkpoint fails", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			_, err := mr.measurer(p, filepath.Join(t.TempDir(), "none.gguf"))
			assert.Error(t, err)
		})
	})
}

func Test_principalMonitor_frozenSet(t *testing.T) {
	mr, _ := memoryRunner(t, seedLarge)
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		decode := func(toks []int32) (string, error) { return tokenText(toks), nil }
		t.Run("the first set is taken when there is none, then kept", func(t *testing.T) {
			var b strings.Builder
			f1, err := p.frozenSet(&b, decode)
			require.NoError(t, err)
			assert.Contains(t, b.String(), "froze reference set")
			f2, err := p.frozenSet(&b, decode)
			require.NoError(t, err)
			assert.Equal(t, f1.ID, f2.ID)
		})
	})
}

func Test_principalMonitor_freezeCloze(t *testing.T) {
	decode := func(toks []int32) (string, error) { return tokenText(toks), nil }
	t.Run("one item per unit with enough words", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedLarge)
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			f, err := p.freezeCloze(&b, decode)
			require.NoError(t, err)
			assert.Len(t, f.Items, 42)
		})
	})
	t.Run("units too short for an item are invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			_, err := p.freezeCloze(&b, func([]int32) (string, error) { return "short", nil })
			assert.ErrorIs(t, err, model.ErrInvalid)
		})
	})
}

func Test_principalMonitor_freezeTools(t *testing.T) {
	t.Run("an empty outcome log is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			assert.ErrorIs(t, p.freezeTools(&b), model.ErrInvalid)
		})
	})
}

func Test_principalMonitor_freezeOverview(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		write := func(content string) string {
			path := filepath.Join(t.TempDir(), "q.jsonl")
			require.NoError(t, os.WriteFile(path, []byte(content), 0o600))
			return path
		}
		t.Run("a missing file is invalid", func(t *testing.T) {
			var b strings.Builder
			assert.ErrorIs(t, p.freezeOverview(&b, filepath.Join(t.TempDir(), "none.jsonl")), model.ErrInvalid)
		})
		t.Run("a line that is no JSON is invalid", func(t *testing.T) {
			var b strings.Builder
			assert.ErrorIs(t, p.freezeOverview(&b, write("not json\n")), model.ErrInvalid)
		})
		t.Run("questions without expected strings are invalid", func(t *testing.T) {
			var b strings.Builder
			assert.ErrorIs(t, p.freezeOverview(&b, write(`{"task":"q"}`+"\n\n")), model.ErrInvalid)
		})
		t.Run("the questions are frozen", func(t *testing.T) {
			var b strings.Builder
			require.NoError(t, p.freezeOverview(&b, write(`{"task":"q1","accept":["a"]}`+"\n"+`{"task":"q2","accept":["b"]}`+"\n")))
			assert.Contains(t, b.String(), "2 questions")
		})
	})
}

func Test_principalMonitor_acceptedEntries(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		t.Run("an empty golden log has none", func(t *testing.T) {
			es, err := p.acceptedEntries(5)
			require.NoError(t, err)
			assert.Empty(t, es)
		})
		t.Run("the accepted entries with a question, newest first, at most max", func(t *testing.T) {
			l, err := worker.OpenGoldenLog(p.mdir)
			require.NoError(t, err)
			for _, e := range []worker.GoldenEntry{
				{Q: "q1", A: "a", Verdict: worker.VerdictGood},
				{Q: "q2", A: "a", Verdict: worker.VerdictBad},
				{Q: "q3", A: "a", Verdict: worker.VerdictGood},
				{A: "a", Verdict: worker.VerdictGood},
				{Q: "q5", A: "a", Verdict: worker.VerdictGood},
			} {
				_, err := l.Append(e)
				require.NoError(t, err)
			}
			es, err := p.acceptedEntries(2)
			require.NoError(t, err)
			require.Len(t, es, 2)
			assert.Equal(t, "q5", es[0].Q)
			assert.Equal(t, "q3", es[1].Q)
		})
	})
}

func Test_principalMonitor_writeStored(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	id := commitVersion(t, mr, "team")
	require.NoError(t, mr.ActivateCheckpoint(context.Background(), "team", id))
	withMonitor(t, mr, "team", func(p *principalMonitor) {
		t.Run("versions, sets, outcomes and the metric series", func(t *testing.T) {
			require.NoError(t, p.ms.Append(worker.MetricRecord{Kind: "monitor", Version: id, Metrics: map[string]float64{"cloze": 1.5}}))
			require.NoError(t, p.ms.Append(worker.MetricRecord{Kind: "ground", Metrics: map[string]float64{"claims": 4, "supported": 3}}))
			var b strings.Builder
			p.writeStored(&b)
			out := b.String()
			assert.Contains(t, out, "principal group:team")
			assert.Contains(t, out, "* "+id)
			assert.Contains(t, out, "frozen cloze set (M4): none")
			assert.Contains(t, out, "cloze=1.5")
			assert.Contains(t, out, "live groundedness: 0.750")
		})
	})
}

func Test_principalMonitor_writeOutcomes(t *testing.T) {
	ctx := context.Background()
	mr, _ := memoryRunner(t, seedTeam)
	t.Run("an empty log", func(t *testing.T) {
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			p.writeOutcomes(&b)
			assert.Equal(t, "outcome log: empty\n", b.String())
		})
	})
	t.Run("the records by kind and class", func(t *testing.T) {
		_, err := mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "t", Call: "c", Class: model.CLASS_OK})
		require.NoError(t, err)
		_, err = mr.CreateOutcome(ctx, &model.Outcome{Principal: "team", Task: "t", Call: "d", Class: model.CLASS_ERROR})
		require.NoError(t, err)
		require.NoError(t, mr.JudgeOutcome(ctx, "team", 0, true))
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			p.writeOutcomes(&b)
			assert.Contains(t, b.String(), "3 records")
			assert.Contains(t, b.String(), "2 tool, 1 judgements")
			assert.Contains(t, b.String(), "tool results: error 1, ok 1")
		})
	})
}

func Test_principalMonitor_run(t *testing.T) {
	ctx := context.Background()
	decode := func(toks []int32) (string, error) { return tokenText(toks), nil }
	t.Run("without an active version there is nothing to monitor", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedLarge)
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			_, err := p.run(ctx, &b, &fakeMeasurer{}, decode, false)
			assert.ErrorIs(t, err, model.ErrNotFound)
		})
	})
	t.Run("a version as good as the base passes and is recorded", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedLarge)
		id := commitVersion(t, mr, "team")
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", id))
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			ok, err := p.run(ctx, &b, &fakeMeasurer{loss: map[string]float64{"current": 1, "base": 1}}, decode, false)
			require.NoError(t, err)
			assert.True(t, ok)
			assert.Contains(t, b.String(), "verdict:")
			recs, err := p.ms.Records()
			require.NoError(t, err)
			require.NotEmpty(t, recs)
			assert.Equal(t, id, recs[len(recs)-1].Version)
		})
	})
	t.Run("an enforced run rolls a rejected version back", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedLarge)
		id := commitVersion(t, mr, "team")
		require.NoError(t, mr.ActivateCheckpoint(ctx, "team", id))
		withMonitor(t, mr, "team", func(p *principalMonitor) {
			var b strings.Builder
			ok, err := p.run(ctx, &b, &fakeMeasurer{loss: map[string]float64{"current": 5, "base": 1}}, decode, true)
			require.NoError(t, err)
			assert.False(t, ok)
			assert.Contains(t, b.String(), "ENFORCED")
			_, _, active := p.reg.Active(p.role)
			assert.False(t, active)
			assert.False(t, p.passed())
		})
	})
}

func Test_writeMonitorReport(t *testing.T) {
	st := map[string]*gate.Stack{
		"base":    {Name: "base", Cloze: gate.ClozeScores{Loss: []float64{2}, Exact: []bool{false}}},
		"current": {Name: "current", Cloze: gate.ClozeScores{Loss: []float64{1}, Exact: []bool{true}}, Agree: []bool{true, false}, Ground: []gate.Ground{{N: 2, Supported: 1}}},
	}
	d := gate.Decision{Verdict: "keep", Reasons: []string{"too few"}, Checks: []gate.Check{{Name: "cloze", Status: "pass", N: 1}}}
	t.Run("with golden replay", func(t *testing.T) {
		var b strings.Builder
		writeMonitorReport(&b, st, d, 1, 2)
		out := b.String()
		assert.Contains(t, out, "current   1.0000   exact reconstruction 100.0%")
		assert.Contains(t, out, "agreement 1/2")
		assert.Contains(t, out, "verdict: keep  (too few)")
	})
	t.Run("without golden replay", func(t *testing.T) {
		var b strings.Builder
		writeMonitorReport(&b, st, d, 1, 0)
		assert.Contains(t, b.String(), "golden replay: no accepted exchanges yet")
	})
}

func Test_exactRate(t *testing.T) {
	t.Run("the share of exact items", func(t *testing.T) {
		assert.Equal(t, 0.5, exactRate(gate.ClozeScores{Exact: []bool{true, false}}))
	})
	t.Run("no items is 0", func(t *testing.T) {
		assert.Zero(t, exactRate(gate.ClozeScores{}))
	})
}

func Test_meanGround(t *testing.T) {
	t.Run("answers without claims do not count", func(t *testing.T) {
		r, n := meanGround([]gate.Ground{{N: 2, Supported: 1}, {N: 0}, {N: 4, Supported: 4}})
		assert.Equal(t, 2, n)
		assert.InDelta(t, 0.75, r, 1e-9)
	})
}

func Test_agreeRate(t *testing.T) {
	t.Run("agreeing answers of all", func(t *testing.T) {
		k, n := agreeRate([]bool{true, false, true})
		assert.Equal(t, 2, k)
		assert.Equal(t, 3, n)
	})
}

func Test_orNoVersion(t *testing.T) {
	t.Run("a version", func(t *testing.T) {
		assert.Equal(t, "v1", orNoVersion("v1"))
	})
	t.Run("no version", func(t *testing.T) {
		assert.Equal(t, "(none)", orNoVersion(""))
	})
}

func Test_fmtMetrics(t *testing.T) {
	t.Run("known metrics in a fixed order, others left out", func(t *testing.T) {
		assert.Equal(t, "cloze_base=2 cloze=1.5 decision=-1", fmtMetrics(map[string]float64{"decision": -1, "cloze": 1.5, "cloze_base": 2, "other": 3}))
	})
}
