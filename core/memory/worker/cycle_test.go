package worker

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// failingModel is the scripted model with failures: every hook that is set decides about its call.
type failingModel struct {
	*scriptedModel
	cloze  func(st StackRef) error
	answer func(st StackRef, ps []Prompt) error
	fit    func(ctx context.Context) error
}

func (m *failingModel) Cloze(ctx context.Context, f *FrozenSet, st StackRef) (gate.ClozeScores, error) {
	if m.cloze != nil {
		if err := m.cloze(st); err != nil {
			return gate.ClozeScores{}, err
		}
	}
	return m.scriptedModel.Cloze(ctx, f, st)
}

func (m *failingModel) Answer(ctx context.Context, st StackRef, ps []Prompt) ([]string, error) {
	if m.answer != nil {
		if err := m.answer(st, ps); err != nil {
			return nil, err
		}
	}
	return m.scriptedModel.Answer(ctx, st, ps)
}

func (m *failingModel) Fit(ctx context.Context, set *TrainingSet, prev *adapter.Checkpoint, epoch uint64) (adapter.Checkpoint, error) {
	if m.fit != nil {
		if err := m.fit(ctx); err != nil {
			return adapter.Checkpoint{}, err
		}
	}
	return m.scriptedModel.Fit(ctx, set, prev, epoch)
}

// echoModel answers every prompt with a fixed text (or fewer answers than prompts) and counts the calls.
type echoModel struct {
	answers []string
	loss    []float64
	err     error
	calls   int
	prompts []Prompt
}

func (m *echoModel) Cloze(context.Context, *FrozenSet, StackRef) (gate.ClozeScores, error) {
	m.calls++
	return gate.ClozeScores{Loss: m.loss}, m.err
}

func (m *echoModel) Answer(_ context.Context, _ StackRef, ps []Prompt) ([]string, error) {
	m.calls++
	m.prompts = ps
	return m.answers, m.err
}

func TestCycleConfig_fill(t *testing.T) {
	t.Run("zero fields take the defaults", func(t *testing.T) {
		var c CycleConfig
		c.fill()
		assert.Equal(t, 0.05, c.Alpha)
		assert.Equal(t, 0.05, c.SchemaMargin)
		assert.Equal(t, 0.25, c.ReplayFrac)
		assert.Equal(t, []int{100, 100, 96, 400, 40, 100, 8}, []int{c.MinN, c.FreezeTools, c.FreezeCloze, c.MaxTraces, c.MaxReplay, c.Anchors, c.MinExamples})
		assert.Equal(t, int64(7), c.Seed)
	})
	t.Run("set fields stay", func(t *testing.T) {
		c := CycleConfig{Alpha: 0.01, MinN: 3, SchemaMargin: 0.2, FreezeTools: 4, FreezeCloze: 5, MaxTraces: 6, MaxReplay: 7, ReplayFrac: 0.5, Anchors: 8, MinExamples: 9, Seed: 10}
		d := c
		d.fill()
		assert.Equal(t, c, d)
	})
}

func TestCycle_valid(t *testing.T) {
	t.Run("without a grammar any call is valid", func(t *testing.T) {
		c := &Cycle{}
		assert.True(t, c.valid("ls"))
		assert.False(t, c.valid(""))
	})
	t.Run("the grammar decides and never sees an empty call", func(t *testing.T) {
		c := &Cycle{Cfg: CycleConfig{Valid: func(call string) bool { return call != "rm" }}}
		assert.True(t, c.valid("ls"))
		assert.False(t, c.valid("rm"))
		assert.False(t, c.valid(""))
	})
}

func TestCycle_FreezeTools(t *testing.T) {
	pool := func(t *testing.T, e *cycleEnv) *TracePool {
		t.Helper()
		p := &TracePool{Dir: e.c.Dir, Log: e.mem.OutcomeLog()}
		_, _, err := p.Refresh()
		require.NoError(t, err)
		return p
	}
	t.Run("enough verified tasks are frozen and saved", func(t *testing.T) {
		e := newCycleEnv(t, 120)
		s, err := e.c.FreezeTools(pool(t, e))
		require.NoError(t, err)
		require.NotNil(t, s)
		assert.Len(t, s.Items, 100)
		assert.Equal(t, uint64(100), s.Epoch)
		saved, err := LatestTaskSet(e.c.Dir, TaskTools)
		require.NoError(t, err)
		assert.Equal(t, s.Hash, saved.Hash)
	})
	t.Run("too few verified tasks freeze nothing", func(t *testing.T) {
		e := newCycleEnv(t, 99)
		s, err := e.c.FreezeTools(pool(t, e))
		require.NoError(t, err)
		assert.Nil(t, s)
		assert.Empty(t, TaskSetIDs(e.c.Dir, TaskTools))
	})
	t.Run("an unreadable pool is an error", func(t *testing.T) {
		e := newCycleEnv(t, 0)
		p := pool(t, e)
		dirAt(t, p.path())
		_, err := e.c.FreezeTools(p)
		assert.Error(t, err)
	})
}

func TestCycle_Run(t *testing.T) {
	ctx := context.Background()
	role := adapter.PrincipalRole("user:alice")
	t.Run("a cancelled training activates nothing", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		cctx, cancel := context.WithCancel(ctx)
		e.c.Fit = &failingModel{scriptedModel: e.m, fit: func(c context.Context) error { cancel(); return c.Err() }}
		rep, err := e.c.Run(cctx)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rep.Candidate)
		_, _, ok := e.c.Reg.Active(role)
		assert.False(t, ok)
		assert.Empty(t, LoadLastTraining(e.c.Dir), "nothing was trained, so nothing is replayed")
	})
	boom := errors.New("device lost")
	t.Run("a failed distillation answer stops before the training", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		e.c.Meas = &failingModel{scriptedModel: e.m, answer: func(StackRef, []Prompt) error { return boom }}
		_, err := e.c.Run(ctx)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "anchors")
		assert.Empty(t, e.m.fitted)
	})
	t.Run("a failed measurement names the stack and activates nothing", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		e.c.Meas = &failingModel{scriptedModel: e.m, cloze: func(st StackRef) error {
			if st == StackBase {
				return boom
			}
			return nil
		}}
		rep, err := e.c.Run(ctx)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "measuring base")
		assert.Equal(t, adapter.StatusCandidate, e.candidateStatus(t, rep.Candidate))
		_, _, ok := e.c.Reg.Active(role)
		assert.False(t, ok)
	})
	t.Run("NoPromote leaves the winner a candidate", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		e.c.Cfg.NoPromote = true
		rep, err := e.c.Run(ctx)
		require.NoError(t, err)
		assert.Equal(t, "promote", rep.Verdict)
		assert.Equal(t, adapter.StatusCandidate, e.candidateStatus(t, rep.Candidate))
		_, _, ok := e.c.Reg.Active(role)
		assert.False(t, ok)
		assert.Nil(t, (&MonitorStore{Dir: e.c.Dir}).GetAnchor())
		assert.Empty(t, e.aud)
	})
	t.Run("accepted exchanges are trained on and replayed against every stack", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		gl, err := OpenGoldenLog(e.c.Dir)
		require.NoError(t, err)
		for i := 0; i < 3; i++ {
			_, err = gl.Append(GoldenEntry{Q: fmt.Sprintf("question %d", i), A: "tool anchor", Verdict: VerdictGood})
			require.NoError(t, err)
		}
		_, err = gl.Append(GoldenEntry{Q: "rejected", A: "tool anchor", Verdict: VerdictBad})
		require.NoError(t, err)
		e.c.Cfg.MaxReplay = 2
		rep, err := e.c.Run(ctx)
		require.NoError(t, err)
		assert.Equal(t, 3, rep.Examples[ExAnswer])
		rs, err := (&MonitorStore{Dir: e.c.Dir}).Records()
		require.NoError(t, err)
		require.Len(t, rs, 1)
		assert.Equal(t, "gate", rs[0].Kind)
		assert.Equal(t, rep.Candidate, rs[0].Version)
		assert.Equal(t, 1.0, rs[0].Metrics["agree"], "the scripted answer repeats the accepted one")
		var term *gate.TermResult
		for i := range rep.Promotion.Terms {
			if strings.HasPrefix(rep.Promotion.Terms[i].Name, "accepted answers") {
				term = &rep.Promotion.Terms[i]
			}
		}
		require.NotNil(t, term)
		assert.Equal(t, 2, term.N, "MaxReplay bounds the replay")
	})
	t.Run("an anchor other than the previous version is measured as well", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		ms, err := OpenMonitorStore(e.c.Dir)
		require.NoError(t, err)
		require.NoError(t, ms.SetAnchor(Anchor{Version: "first"}))
		e.m.cloze["first"] = 3
		_, err = e.c.Run(ctx)
		require.NoError(t, err)
		assert.Positive(t, e.m.asked["first"])
		assert.Equal(t, "first", ms.GetAnchor().Version, "the anchor stays the FIRST approved version")
	})
	t.Run("without real units there is no reference set and no training", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		e.c.Units = func() ([]PrincipalUnit, error) { return nil, nil }
		rep, err := e.c.Run(ctx)
		require.NoError(t, err)
		assert.Equal(t, "keep", rep.Verdict)
		assert.Contains(t, strings.Join(rep.Reasons, ";"), "no real units")
		assert.Empty(t, e.m.fitted)
	})
	t.Run("units that cannot be read are an error", func(t *testing.T) {
		e := newCycleEnv(t, 0)
		e.c.Units = func() ([]PrincipalUnit, error) { return nil, boom }
		_, err := e.c.Run(ctx)
		assert.ErrorIs(t, err, boom)
	})
	for name, sub := range map[string][]string{"reference set": {"frozen", "x.json"}, "tool task set": {"tasks", "tools-x.json"}, "overview task set": {"tasks", "overview-x.json"}} {
		t.Run("a damaged "+name+" stops the cycle", func(t *testing.T) {
			e := newCycleEnv(t, 220)
			fileAt(t, append([]string{e.c.Dir}, sub...)...)
			_, err := e.c.Run(ctx)
			assert.Error(t, err)
			assert.Empty(t, e.m.fitted, "no training without the monitors that would judge it")
		})
	}
	t.Run("a monitor directory that cannot be created is an error", func(t *testing.T) {
		e := newCycleEnv(t, 0)
		fileAt(t, e.c.Dir)
		_, err := e.c.Run(ctx)
		assert.ErrorContains(t, err, "trace pool")
	})
	t.Run("a principal without a state directory is an error", func(t *testing.T) {
		e := newCycleEnv(t, 220)
		e.c.Reg.PrincipalRoot = func(string) string { return "" }
		_, err := e.c.Run(ctx)
		assert.ErrorContains(t, err, "user:alice")
	})
	t.Run("units, epoch, neighbours and audit come from the store by default", func(t *testing.T) {
		env := newTeamEnv(t)
		for i := int32(0); i < 12; i++ {
			env.write(t, "alice", "", 100+20*i) // neighbouring blocks share half of their words
		}
		mem := store.NewMemories(env.mgr, env.dir, nil)
		sc, err := env.mgr.PrincipalScope("user:alice")
		require.NoError(t, err)
		pm, err := mem.AttachPerson("alice", sc, false)
		require.NoError(t, err)
		t.Cleanup(func() { _ = pm.OutcomeLog().Close() })
		reg := PrincipalAdapterRegistry(filepath.Join(env.dir, "adapters"), env.mgr)
		m := newCycleEnv(t, 0).m
		m.reg = reg
		c := &Cycle{PID: "user:alice", Mgr: env.mgr, Mem: pm, Reg: reg, Dir: env.monitorDir(t, "user:alice"), Decode: decodeWords, Fit: m, Meas: m,
			Cfg: CycleConfig{FreezeCloze: 2}}
		rep, err := c.Run(ctx)
		require.NoError(t, err)
		require.Len(t, m.fitted, 1, "%v", rep.Reasons)
		assert.Equal(t, 10, rep.Examples[ExNextText], "12 units without the 2 frozen ones")
		withContext := 0
		for _, ex := range m.fitted[0].Examples {
			if ex.Kind == ExNextText && ex.Prefix != "" {
				withContext++
			}
		}
		assert.Equal(t, 10, withContext, "every unit has a neighbour in the store")
		man, err := reg.Manifest(role, rep.Candidate)
		require.NoError(t, err)
		assert.Equal(t, sc.Epoch(), man.Epoch)
	})
}

func TestBuildOpts_ToolPromptOrDefault(t *testing.T) {
	t.Run("the task itself", func(t *testing.T) { assert.Equal(t, "list", BuildOpts{}.ToolPromptOrDefault()("list")) })
	t.Run("the given prompt", func(t *testing.T) {
		assert.Equal(t, "TOOLS list", BuildOpts{ToolPrompt: func(s string) string { return "TOOLS " + s }}.ToolPromptOrDefault()("list"))
	})
}

func Test_rate(t *testing.T) {
	t.Run("share of true", func(t *testing.T) { assert.Equal(t, 0.25, rate([]bool{true, false, false, false})) })
	t.Run("nothing measured", func(t *testing.T) { assert.Zero(t, rate(nil)) })
}

func Test_stackOf(t *testing.T) {
	t.Run("nothing measured is no stack", func(t *testing.T) { assert.Nil(t, stackOf(nil, "x")) })
	t.Run("the monitors of the gate are handed over", func(t *testing.T) {
		m := &measured{cloze: gate.ClozeScores{Loss: []float64{1}}, agree: []bool{true}, ground: []gate.Ground{{N: 2}}}
		assert.Equal(t, &gate.Stack{Name: "x", Cloze: m.cloze, Agree: m.agree, Ground: m.ground}, stackOf(m, "x"))
	})
}

func TestClozeScores(t *testing.T) {
	ctx := context.Background()
	f := &FrozenSet{ID: "f", Items: make([]ClozeItem, 2)}
	st := StackRef{Name: "anchor", Version: "v1"}
	t.Run("a stack is scored once per frozen set", func(t *testing.T) {
		ms := &MonitorStore{Dir: t.TempDir()}
		m := &echoModel{loss: []float64{1, 2}}
		for i := 0; i < 2; i++ {
			cs, err := ClozeScores(ctx, ms, m, f, st)
			require.NoError(t, err)
			assert.Equal(t, []float64{1, 2}, cs.Loss)
		}
		assert.Equal(t, 1, m.calls)
	})
	t.Run("a cache of another size is measured again", func(t *testing.T) {
		ms := &MonitorStore{Dir: t.TempDir()}
		require.NoError(t, ms.PutScores("f", "v1", gate.ClozeScores{Loss: []float64{9}}))
		m := &echoModel{loss: []float64{1, 2}}
		cs, err := ClozeScores(ctx, ms, m, f, st)
		require.NoError(t, err)
		assert.Equal(t, []float64{1, 2}, cs.Loss)
	})
	t.Run("a failed measurement is not cached", func(t *testing.T) {
		ms := &MonitorStore{Dir: t.TempDir()}
		_, err := ClozeScores(ctx, ms, &echoModel{err: context.Canceled}, f, st)
		assert.ErrorIs(t, err, context.Canceled)
		_, ok := ms.GetScores("f", "v1")
		assert.False(t, ok)
	})
}

func TestGoldenReplay(t *testing.T) {
	ctx := context.Background()
	golden := []GoldenEntry{{Q: "who leads?", A: "Ingrid Voss leads.", Excerpts: []string{"The lead is Ingrid Voss."}}, {Q: "code?", A: "KV-1"}, {Q: "never answered", A: "x"}}
	t.Run("answers are judged against the accepted ones and their excerpts", func(t *testing.T) {
		m := &echoModel{answers: []string{"Hannah Brecht leads.", "kv 1"}}
		agree, ground, err := GoldenReplay(ctx, m, StackBase, golden)
		require.NoError(t, err)
		assert.Equal(t, []Prompt{{Excerpts: golden[0].Excerpts, Question: "who leads?"}, {Question: "code?"}, {Question: "never answered"}}, m.prompts)
		assert.Equal(t, []bool{false, true}, agree, "a missing answer is not judged")
		require.Len(t, ground, 2)
		assert.Equal(t, 1, ground[0].N)
		assert.Zero(t, ground[0].Supported)
		assert.Zero(t, ground[1].N, "without excerpts there is nothing to be grounded in")
	})
	t.Run("an empty log asks nothing", func(t *testing.T) {
		m := &echoModel{}
		agree, ground, err := GoldenReplay(ctx, m, StackBase, nil)
		require.NoError(t, err)
		assert.Empty(t, agree)
		assert.Empty(t, ground)
		assert.Zero(t, m.calls)
	})
	t.Run("a failed model is an error", func(t *testing.T) {
		_, _, err := GoldenReplay(ctx, &echoModel{err: context.Canceled}, StackBase, golden)
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestCycle_measure(t *testing.T) {
	ctx := context.Background()
	f := &FrozenSet{ID: "f", Items: make([]ClozeItem, 1)}
	tools := toolSetOf(t, 1, 1, 2)
	over := NewOverviewTasks("p", 1, []TaskItem{{Task: "where", Accept: []string{"pkg"}}, {Task: "who", Accept: []string{"pkg"}}})
	prompts := []Prompt{{Question: "a"}, {Question: "b"}}
	t.Run("a missing answer solves nothing and is no valid call", func(t *testing.T) {
		m := &echoModel{loss: []float64{1}, answers: []string{tools.Items[0].Accept[0] + " "}}
		got, err := (&Cycle{Meas: m}).measure(ctx, &MonitorStore{Dir: t.TempDir()}, f, StackBase, nil, tools, prompts, nil, nil)
		require.NoError(t, err)
		assert.Equal(t, []bool{true, false}, got.tools)
		assert.Equal(t, []bool{true, false}, got.valid)
		assert.Empty(t, got.over)
	})
	t.Run("overview questions are judged by their required strings", func(t *testing.T) {
		m := &echoModel{loss: []float64{1}, answers: []string{"in PKG"}}
		got, err := (&Cycle{Meas: m}).measure(ctx, &MonitorStore{Dir: t.TempDir()}, f, StackBase, nil, nil, nil, over, prompts)
		require.NoError(t, err)
		assert.Equal(t, []bool{true, false}, got.over)
	})
	for name, tc := range map[string]struct {
		golden []GoldenEntry
		tp, op []Prompt
	}{
		"replay":   {golden: []GoldenEntry{{Q: "q", A: "a"}}},
		"tools":    {tp: prompts},
		"overview": {op: prompts},
	} {
		t.Run("a model that fails on the "+name+" is an error", func(t *testing.T) {
			ms := &MonitorStore{Dir: t.TempDir()}
			require.NoError(t, ms.PutScores("f", StackBase.Version, gate.ClozeScores{Loss: []float64{1}}))
			_, err := (&Cycle{Meas: &echoModel{err: context.Canceled}}).measure(ctx, ms, f, StackBase, tc.golden, tools, tc.tp, over, tc.op)
			assert.ErrorIs(t, err, context.Canceled)
		})
	}
}

func TestCycle_epoch(t *testing.T) {
	e := newTeamEnv(t)
	e.write(t, "alice", "team", 100)
	sc, err := e.mgr.PrincipalScope("team")
	require.NoError(t, err)
	t.Run("the seam wins", func(t *testing.T) {
		assert.Equal(t, uint64(5), (&Cycle{Epoch: func() uint64 { return 5 }, Mem: &store.Memory{Scope: sc}}).epoch())
	})
	t.Run("the epoch of the store", func(t *testing.T) {
		assert.Equal(t, sc.Epoch(), (&Cycle{Mem: &store.Memory{Scope: sc}}).epoch())
		assert.NotZero(t, sc.Epoch())
	})
	t.Run("a memory without a store is at epoch 0", func(t *testing.T) { assert.Zero(t, (&Cycle{Mem: &store.Memory{}}).epoch()) })
}

func TestCycle_units(t *testing.T) {
	e := newTeamEnv(t)
	ref := e.write(t, "alice", "team", 100)
	t.Run("read from the store", func(t *testing.T) {
		us, err := (&Cycle{PID: teamPID, Mgr: e.mgr, Decode: decodeWords}).units()
		require.NoError(t, err)
		require.Len(t, us, 1)
		assert.Equal(t, uint64(ref), us[0].Ref)
	})
	t.Run("a cycle without a detokenizer is refused", func(t *testing.T) {
		_, err := (&Cycle{PID: teamPID, Mgr: e.mgr}).units()
		assert.ErrorContains(t, err, "decode")
	})
}

func TestCycle_mayTrain(t *testing.T) {
	e := newTeamEnv(t)
	c := &Cycle{PID: teamPID, Mgr: e.mgr}
	t.Run("the member's flag in the store", func(t *testing.T) {
		assert.True(t, c.mayTrain(e.mgr.MemberID("alice")))
		assert.False(t, c.mayTrain(e.mgr.MemberID("bob")))
		assert.False(t, c.mayTrain(9999), "an unknown contributor never consented")
	})
	t.Run("records of the system are free", func(t *testing.T) { assert.True(t, c.mayTrain(0)) })
	t.Run("the seam wins", func(t *testing.T) {
		assert.False(t, (&Cycle{PID: teamPID, Mgr: e.mgr, MayTrain: func(uint32) bool { return false }}).mayTrain(e.mgr.MemberID("alice")))
	})
}

func TestCycle_audit(t *testing.T) {
	t.Run("the audit log of the store", func(t *testing.T) {
		e := newTeamEnv(t)
		(&Cycle{PID: teamPID, Mgr: e.mgr}).audit("promote-adapter", "v1")
		es, err := e.mgr.ListAudit(teamPID)
		require.NoError(t, err)
		require.NotEmpty(t, es)
		last := es[len(es)-1]
		assert.Equal(t, models.AuditEntry{Time: last.Time, Actor: "learn", Action: "promote-adapter", Principal: teamPID, Detail: "v1"}, last)
	})
	t.Run("the seam wins", func(t *testing.T) {
		e := newTeamEnv(t)
		before, err := e.mgr.ListAudit("")
		require.NoError(t, err)
		got := ""
		(&Cycle{Mgr: e.mgr, Audit: func(a, d string) { got = a + d }}).audit("a", "b")
		after, err := e.mgr.ListAudit("")
		require.NoError(t, err)
		assert.Equal(t, "ab", got)
		assert.Len(t, after, len(before))
	})
}
