package worker

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// ---- the affinity half: ApplyOutcomes ----

// globalEnv is a store with a structure index over nDocs documents of one block each (tokens are numbers; the text is "w<token> ...").
func globalEnv(t *testing.T, nDocs int) (*store.Memories, *store.Memory, []models.Ref) {
	t.Helper()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "worker-test", Dim: 64})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mgr.Close() })
	ms := store.NewMemories(mgr, dir, func(toks []int32) string {
		var sb strings.Builder
		for _, x := range toks {
			fmt.Fprintf(&sb, "w%d ", x)
		}
		return sb.String()
	})
	require.NoError(t, ms.OpenGlobalIndex())
	gc, err := mgr.Context(models.Principal{Roles: []string{models.RoleGlobalWriter}})
	require.NoError(t, err)
	gs, err := gc.WriteScope("global")
	require.NoError(t, err)
	var refs []models.Ref
	for d := 0; d < nDocs; d++ {
		b := &models.Block{}
		for i := 0; i < 24; i++ {
			b.Tokens = append(b.Tokens, int32(1000*(d+1)+i))
		}
		_, _, rs, err := gs.ReplaceSourceRefsBy(0, fmt.Sprintf("doc%d", d), 1, []*models.Block{b})
		require.NoError(t, err)
		gs.IngestHook(models.Document{ID: fmt.Sprintf("doc%d", d), Version: 1}, rs, []*models.Block{b})
		refs = append(refs, rs...)
	}
	return ms, ms.Global(), refs
}

func TestApplyOutcomesIsIncrementalAndRelearnsAfterARewrite(t *testing.T) {
	_, g, refs := globalEnv(t, 10)
	ol := g.OutcomeLog()
	rec := func(a, b models.Ref, used bool) {
		o := models.Outcome{Kind: models.OutcomeRecall, Refs: []uint64{uint64(a), uint64(b)}}
		if used {
			o.Ground = o.Refs
		}
		_, err := ol.Append(o)
		require.NoError(t, err)
	}
	rec(refs[0], refs[9], true)
	rec(refs[0], refs[9], true)
	rec(refs[2], refs[5], false)
	rep, err := ApplyOutcomes(g, store.LearnOpts{})
	require.NoError(t, err)
	require.Equal(t, 3, rep.Scanned)
	require.Equal(t, 3, rep.Events)
	require.Greater(t, rep.Learn.UseEdges, 0)
	require.False(t, rep.Reset)
	sn := g.ReadView()
	edges, _ := sn.LearnedUse()
	v1 := sn.Affinity().Version
	sn.Close()
	require.Greater(t, edges, 0)
	// nothing new: nothing read, nothing learned
	rep, err = ApplyOutcomes(g, store.LearnOpts{})
	require.NoError(t, err)
	require.Zero(t, rep.Scanned)
	require.Zero(t, rep.Events)
	// one new record: exactly that one is read
	rec(refs[3], refs[8], true)
	rep, err = ApplyOutcomes(g, store.LearnOpts{})
	require.NoError(t, err)
	require.Equal(t, 1, rep.Scanned)
	sn = g.ReadView()
	require.Greater(t, sn.Affinity().Version, v1)
	edgesAll, _ := sn.LearnedUse()
	sn.Close()
	// a rollback that removes the block of the first records rewrites the log: the learned state is undone and the surviving log is learned again
	n, err := ol.Revert(&models.RollbackPlan{Refs: []uint64{uint64(refs[9])}})
	require.NoError(t, err)
	require.Equal(t, 2, n)
	rep, err = ApplyOutcomes(g, store.LearnOpts{})
	require.NoError(t, err)
	require.True(t, rep.Reset, "the stale watermark is recognised")
	require.Equal(t, 2, rep.Scanned, "the surviving log is read from its beginning")
	sn = g.ReadView()
	defer sn.Close()
	// only the pair of blocks 3 and 8 survived: what is learned now equals a fresh structure that saw only that record
	e2, t2 := sn.LearnedUse()
	require.Greater(t, e2, 0)
	_, g2, refs2 := globalEnv(t, 10)
	_, err = g2.OutcomeLog().Append(models.Outcome{Kind: models.OutcomeRecall, Refs: []uint64{uint64(refs2[3]), uint64(refs2[8])}, Ground: []uint64{uint64(refs2[3]), uint64(refs2[8])}})
	require.NoError(t, err)
	_, err = ApplyOutcomes(g2, store.LearnOpts{})
	require.NoError(t, err)
	sn2 := g2.ReadView()
	defer sn2.Close()
	e3, t3 := sn2.LearnedUse()
	require.Equal(t, e3, e2)
	require.InDelta(t, t3, t2, 1e-6)
	require.GreaterOrEqual(t, edgesAll, e2)
}

// ---- the trace pool ----

func TestTracePoolRefreshIsIncrementalAndAppliesJudgements(t *testing.T) {
	mem := &store.Memory{Kind: models.User, Dir: t.TempDir()}
	ol := mem.OutcomeLog()
	t.Cleanup(func() { _ = ol.Close() })
	pool := &TracePool{Dir: filepath.Join(t.TempDir(), "monitor"), Log: ol}
	add := func(task, call string, class models.OutcomeClass) uint64 {
		s, err := ol.CreateOutcome(task, call, class, []uint64{1}, 1)
		require.NoError(t, err)
		return s
	}
	a := add("list the go files", "ls *.go", models.ClassOK)
	add("list the go files", "ls *.py", models.ClassEmpty)
	b := add("count lines in main", "wc -l main.go", models.ClassOK)
	_, err := ol.JudgeOutcome(0, -1, 1) // the newest record before it is judged bad
	require.NoError(t, err)
	n, rebuilt, err := pool.Refresh()
	require.NoError(t, err)
	require.False(t, rebuilt)
	require.Equal(t, 3, n)
	n, _, err = pool.Refresh()
	require.NoError(t, err)
	require.Zero(t, n, "a second refresh reads nothing")
	c := add("show the license", "cat LICENSE", models.ClassOK)
	_, err = ol.JudgeOutcome(a, 1, 1)
	require.NoError(t, err)
	n, _, err = pool.Refresh()
	require.NoError(t, err)
	require.Equal(t, 1, n)
	ts, err := pool.Traces()
	require.NoError(t, err)
	require.Len(t, ts, 4)
	bySeq := map[uint64]Trace{}
	for _, tr := range ts {
		bySeq[tr.Seq] = tr
	}
	require.True(t, bySeq[a].Good)
	require.True(t, bySeq[b].Bad, "Of 0 = the newest record before the judgement, also across refreshes")
	require.False(t, bySeq[c].Good || bySeq[c].Bad)

	// rejection sampling: only verified successes, not judged bad, one line per (task, call), held-out tasks and untrainable contributors dropped
	sel := SelectTraces(ts, SelectOpts{})
	var calls []string
	for _, tr := range sel {
		calls = append(calls, tr.Call)
	}
	require.ElementsMatch(t, []string{"ls *.go", "cat LICENSE"}, calls, "the empty result, the failure and the call judged bad are never examples")
	require.Equal(t, []string{"ls *.go"}, func() (o []string) {
		for _, tr := range SelectTraces(ts, SelectOpts{Exclude: map[string]bool{TaskID("show the license"): true}}) {
			o = append(o, tr.Call)
		}
		return
	}())
	require.Empty(t, SelectTraces(ts, SelectOpts{Contribute: func(m uint32) bool { return false }}))
	// a rollback rewrote the log: the pool is rebuilt from what survived
	_, err = ol.Revert(&models.RollbackPlan{Refs: []uint64{1}})
	require.NoError(t, err)
	_, rebuilt, err = pool.Refresh()
	require.NoError(t, err)
	require.True(t, rebuilt)
	ts, _ = pool.Traces()
	require.Empty(t, ts)
}

// ---- frozen task sets ----

func TestTaskSetsAreFrozenAndJudgeAnswers(t *testing.T) {
	dir := t.TempDir()
	var ts []Trace
	for i := 0; i < 30; i++ {
		ts = append(ts, Trace{Seq: uint64(i + 1), Epoch: uint64(i + 1), Task: fmt.Sprintf("find handler %d", i), Call: fmt.Sprintf("grep -rn handler%d src/", i), Class: models.ClassOK, Refs: []uint64{uint64(100 + i)}})
	}
	ts = append(ts, Trace{Seq: 99, Epoch: 40, Task: "find handler 3", Call: "grep -rn Handler3 src/", Class: models.ClassOK}, // a second verified call for the same task
		Trace{Seq: 100, Epoch: 41, Task: "broken one", Call: "oops", Class: models.ClassError},
		Trace{Seq: 101, Epoch: 90, Task: "too late", Call: "ls", Class: models.ClassOK})
	s := BuildToolTasks("user:alice", ts, 50, 20, 1)
	require.Len(t, s.Items, 20)
	for _, it := range s.Items {
		require.NotEqual(t, TaskID("broken one"), it.ID, "only verified successes are tasks")
		require.NotEqual(t, TaskID("too late"), it.ID, "records after the epoch are not eligible")
	}
	require.Equal(t, s.Hash, BuildToolTasks("user:alice", ts, 50, 20, 1).Hash, "deterministic")
	require.NoError(t, s.Save(dir))
	require.ErrorIs(t, s.Save(dir), ErrTaskSetFrozen)
	l, err := LatestTaskSet(dir, TaskTools)
	require.NoError(t, err)
	require.Equal(t, s.ID, l.ID)
	require.Len(t, l.TaskIDs(), 20)
	// solved: any verified call, however the model wraps it
	it := TaskItem{ID: TaskID("find handler 3"), Task: "find handler 3", Accept: []string{"grep -rn handler3 src/", "grep -rn Handler3 src/"}}
	require.True(t, l.Solved(it, "```bash\ngrep   -rn handler3 src/\n```"))
	require.True(t, l.Solved(it, "$ grep -rn Handler3 src/\nthis finds it"))
	require.False(t, l.Solved(it, "I would search for the handler."))
	require.False(t, l.Solved(it, "grep -rn handler4 src/"))
	// overview: every required string must occur
	ov := NewOverviewTasks("user:alice", 50, []TaskItem{{Task: "which package holds the parser", Accept: []string{"pkg/parse", "Parser"}}, {Task: "", Accept: []string{"x"}}})
	require.Len(t, ov.Items, 1)
	require.True(t, ov.Solved(ov.Items[0], "The Parser lives in  pkg/parse."))
	require.False(t, ov.Solved(ov.Items[0], "pkg/parse only"))
	// tampering is detected; a rollback drops sets of later epochs and sets built on removed blocks
	p := filepath.Join(dir, "tasks", s.ID+".json")
	b, _ := os.ReadFile(p)
	_ = os.Chmod(p, 0o644)
	require.NoError(t, os.WriteFile(p, []byte(strings.Replace(string(b), "handler", "hundler", 1)), 0o644))
	_, err = LoadTaskSet(dir, s.ID)
	require.Error(t, err)
	require.NoError(t, os.WriteFile(p, b, 0o644))
	var src uint64
	for _, it := range s.Items {
		if len(it.Sources) > 0 {
			src = it.Sources[0]
			break
		}
	}
	gone, err := DropTaskSetsWith(dir, map[models.Ref]bool{models.Ref(src): true})
	require.NoError(t, err)
	require.Len(t, gone, 1)
	require.NoError(t, s.Save(dir))
	gone, err = DropTaskSetsAfter(dir, 10)
	require.NoError(t, err)
	require.Len(t, gone, 1)
}

// ---- the training set ----

func TestTrainingSetIsMadeOfRealDataOnly(t *testing.T) {
	var units []PrincipalUnit
	for i := 1; i <= 20; i++ {
		units = append(units, PrincipalUnit{Ref: uint64(i), Member: 1, Train: i != 5, Text: "User: " + strings.Repeat(fmt.Sprintf("alpha%d ", i), 70) + "\nAssistant: model words that must never be trained\n"})
	}
	held := map[uint64]bool{7: true}
	opts := BuildOpts{Held: held, MaxUnits: 10,
		Neighbors: func(u PrincipalUnit) []string { return []string{fmt.Sprintf("neighbour of %d", u.Ref)} },
		Present:   func(ex []string, q string) string { return "NOTES[" + strings.Join(ex, "|") + "] " + q }}
	ex := UnitExamples(units, opts)
	require.NotEmpty(t, ex)
	units10 := map[uint64]bool{}
	var nCloze int
	for _, e := range ex {
		units10[e.Unit] = true
		require.NotContains(t, e.Answer+e.Prefix, "model words", "the assistant's own words are not training data")
		require.NotEqual(t, uint64(5), e.Unit, "a contributor without the training flag")
		require.NotEqual(t, uint64(7), e.Unit, "the frozen cloze units are held out")
		switch e.Kind {
		case ExNextText:
			require.True(t, strings.HasPrefix(e.Prefix, "NOTES[neighbour of"), "next text is retrieval-supported")
		case ExCloze:
			nCloze++
			require.True(t, strings.HasPrefix(e.Answer, " "))
		}
	}
	require.LessOrEqual(t, len(units10), 10, "at most MaxUnits units")
	require.Greater(t, nCloze, 0)
	require.Contains(t, units10, uint64(20), "newest units first")

	tool := ToolExamples([]Trace{{Task: "list files", Call: "ls", Class: models.ClassOK, Member: 2}}, BuildOpts{ToolPrompt: func(s string) string { return "TOOLS " + s }})
	require.Equal(t, []TrainExample{{Kind: ExTool, Prompt: "TOOLS list files", Answer: "ls", Member: 2}}, tool)
	ans := AnswerExamples([]GoldenEntry{
		{Q: "what is x", A: " x is 4 ", Excerpts: []string{"x = 4"}, Verdict: VerdictGood, Member: 1},
		{Q: "implicit", A: "a", Verdict: VerdictImplicitGood},
		{Q: "bad", A: "a", Verdict: VerdictBad},
		{Q: "untrainable", A: "a", Verdict: VerdictGood, Member: 9},
	}, opts, func(m uint32) bool { return m != 9 })
	require.Len(t, ans, 1, "only explicit /good of trainable contributors")
	require.Equal(t, "NOTES[x = 4] what is x", ans[0].Prompt)

	set := &TrainingSet{Examples: append(append(ex, tool...), ans...)}
	set.Examples = append(set.Examples, ReplayExamples(ex, 5, 1)...)
	set.Seal()
	require.Equal(t, 5, set.Counts[ExReplay])
	require.NotEmpty(t, set.Hash)
	require.True(t, set.Contributors[1] && set.Contributors[2] && !set.Contributors[9])
	require.Equal(t, len(set.Examples)-5, set.Real())
	h := set.Hash
	set.Shuffle(3)
	set.Seal()
	require.NotEqual(t, h, set.Hash, "the hash covers the order the trainer sees")
	require.Empty(t, ReplayExamples(nil, 5, 1))
}

// ---- a whole cycle with a scripted model ----

type scriptedModel struct {
	reg    *AdapterRegistry
	pid    string
	dir    string
	r      *rand.Rand
	solve  func(stack string, i int) bool // does the stack solve tool task i
	valid  func(stack string, i int) bool // is its answer a valid call
	over   func(stack string, i int) bool
	cloze  map[string]float64
	fitted []*TrainingSet
	asked  map[string]int
}

func taskIndex(q string) int {
	for _, f := range strings.Fields(q) {
		if strings.HasPrefix(f, "task-") {
			n, _ := strconv.Atoi(strings.TrimPrefix(f, "task-"))
			return n
		}
	}
	return -1
}

func (m *scriptedModel) Cloze(_ context.Context, f *FrozenSet, st StackRef) (gate.ClozeScores, error) {
	var c gate.ClozeScores
	for range f.Items {
		c.Loss = append(c.Loss, m.cloze[st.Version]+0.02*m.r.NormFloat64())
		c.Tokens = append(c.Tokens, 14)
		c.Exact = append(c.Exact, false)
	}
	return c, nil
}

func (m *scriptedModel) Answer(_ context.Context, st StackRef, ps []Prompt) ([]string, error) {
	m.asked[st.Version] += len(ps)
	stack := "cand"
	if st.Version == "none" {
		stack = "base"
	}
	var out []string
	for _, p := range ps {
		i := taskIndex(p.Question)
		switch {
		case strings.Contains(p.Question, "overview-"):
			n, _ := strconv.Atoi(strings.TrimPrefix(p.Question, "overview-"))
			if m.over != nil && m.over(stack, n) {
				out = append(out, fmt.Sprintf("answer needle-%d", n))
			} else {
				out = append(out, "no idea")
			}
		case i >= 0:
			switch {
			case m.valid != nil && !m.valid(stack, i):
				out = append(out, "Well, you could try searching.")
			case m.solve(stack, i):
				out = append(out, fmt.Sprintf("tool run-%d", i))
			default:
				out = append(out, fmt.Sprintf("tool wrong-%d", i))
			}
		default:
			out = append(out, "tool anchor")
		}
	}
	return out, nil
}

func (m *scriptedModel) Fit(_ context.Context, set *TrainingSet, prev *adapter.Checkpoint, epoch uint64) (adapter.Checkpoint, error) {
	m.fitted = append(m.fitted, set)
	p := filepath.Join(m.dir, fmt.Sprintf("cand%d.safetensors", len(m.fitted)))
	if err := adapter.Write(p, smallAdapter(m.r, 4, 8)); err != nil {
		return adapter.Checkpoint{}, err
	}
	man := adapter.Manifest{ModelFingerprint: "fp", TrainDataHash: set.Hash, Epoch: epoch, Principal: m.pid}
	return m.reg.Commit(adapter.PrincipalRole(m.pid), p, man, "model", "scripted")
}

type cycleEnv struct {
	c   *Cycle
	m   *scriptedModel
	mem *store.Memory
	dir string
	aud []string
}

func newCycleEnv(t *testing.T, nTasks int) *cycleEnv {
	t.Helper()
	dir := t.TempDir()
	mem := &store.Memory{Kind: models.User, Dir: filepath.Join(dir, "state")}
	require.NoError(t, os.MkdirAll(mem.Dir, 0o755))
	t.Cleanup(func() { _ = mem.OutcomeLog().Close() }) // Windows cannot remove a directory with an open file
	reg := NewAdapterRegistry(filepath.Join(dir, "adapters"))
	reg.PrincipalRoot = func(pid string) string { return filepath.Join(dir, "principals") }
	m := &scriptedModel{reg: reg, pid: "user:alice", dir: dir, r: rand.New(rand.NewSource(4)), asked: map[string]int{},
		solve: func(stack string, i int) bool { return stack == "cand" || i%5 < 2 },
		cloze: map[string]float64{"none": 3.0}}
	e := &cycleEnv{m: m, mem: mem, dir: dir}
	for i := 0; i < nTasks; i++ {
		_, err := mem.OutcomeLog().CreateOutcome(fmt.Sprintf("find the code of task-%d please", i), fmt.Sprintf("tool run-%d", i), models.ClassOK, []uint64{uint64(i + 1)}, 1)
		require.NoError(t, err)
	}
	var units []PrincipalUnit
	for i := 0; i < 200; i++ {
		units = append(units, PrincipalUnit{Ref: uint64(1000 + i), Epoch: uint64(i + 1), Member: 1, Train: true,
			Text: "User: " + strings.Repeat(fmt.Sprintf("topic%d detail ", i), 20)})
	}
	e.c = &Cycle{PID: "user:alice", Mem: mem, Reg: reg, Dir: filepath.Join(dir, "monitor"), Fit: m, Meas: m,
		Units: func() ([]PrincipalUnit, error) { return units, nil }, MayTrain: func(uint32) bool { return true }, Epoch: func() uint64 { return 100 },
		Audit: func(a, d string) { e.aud = append(e.aud, a+": "+d) },
		Cfg: CycleConfig{Valid: func(call string) bool { return strings.HasPrefix(call, "tool ") }, MinN: 100, FreezeTools: 100,
			Build: BuildOpts{ToolPrompt: func(t string) string { return t }}}}
	return e
}

func (e *cycleEnv) candidateStatus(t *testing.T, id string) string {
	t.Helper()
	m, err := e.c.Reg.Manifest(adapter.PrincipalRole(e.c.PID), id)
	require.NoError(t, err)
	return m.Status
}

func TestCyclePromotesOnlyWithAShownTaskGainAndHoldingGuards(t *testing.T) {
	e := newCycleEnv(t, 220)
	rep, err := e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "promote", rep.Verdict, "%v\n%+v", rep.Reasons, rep.Promotion.Terms)
	require.Equal(t, adapter.StatusPromoted, e.candidateStatus(t, rep.Candidate))
	require.Len(t, e.m.fitted, 1)
	require.Equal(t, 220, rep.NewTraces)
	// the training set: real data only, the frozen tool tasks held out, anchors from the base model, no synthetic source
	set := e.m.fitted[0]
	frozen, err := LatestTaskSet(e.c.Dir, TaskTools)
	require.NoError(t, err)
	require.Len(t, frozen.Items, 100)
	held := frozen.TaskIDs()
	for _, ex := range set.Examples {
		if ex.Kind == ExTool {
			for id := range held {
				_ = id
			}
			require.NotContains(t, held, TaskID(ex.Prompt), "a frozen task was trained on: %s", ex.Prompt)
		}
	}
	require.Equal(t, 120, set.Counts[ExTool], "220 verified tasks - 100 frozen")
	require.Greater(t, set.Counts[ExNextText], 0)
	require.Equal(t, 0, set.Counts[ExReplay], "first cycle: nothing to replay yet")
	require.Greater(t, set.Counts[ExAnchor], 0)
	require.NotEmpty(t, e.aud)
	// the promoted version is the anchor and the gate report is in its manifest
	anc := (&MonitorStore{Dir: e.c.Dir}).GetAnchor()
	require.NotNil(t, anc)
	man, _ := e.c.Reg.Manifest(adapter.PrincipalRole(e.c.PID), rep.Candidate)
	require.NotNil(t, man.Gate["promotion"])

	// second cycle with the same data: the frozen sets are reused (immutable), the replay is made from the first set, a second candidate comes out
	// and is compared with the PREVIOUS version -- which solves everything already: no gain, the current version stays
	e.m.cloze[rep.Candidate] = 2.9
	rep2, err := e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "keep", rep2.Verdict, "%v", rep2.Reasons)
	require.Equal(t, rep.Frozen["tools"], rep2.Frozen["tools"])
	require.Zero(t, rep2.NewTraces, "the pool is incremental")
	require.Greater(t, e.m.fitted[1].Counts[ExReplay], 0)
	require.Equal(t, adapter.StatusCandidate, e.candidateStatus(t, rep2.Candidate))
	act, _, _ := e.c.Reg.Active(adapter.PrincipalRole(e.c.PID))
	require.Equal(t, rep.Candidate, act.ID, "the promoted version stays active")
}

func TestCycleRejectsAGuardRegressionAndKeepsOnInsufficientEvidence(t *testing.T) {
	// the candidate solves the tasks but forgets the call grammar for a third of the prompts: tool-schema validity is non-inferior no more
	e := newCycleEnv(t, 220)
	e.m.valid = func(stack string, i int) bool { return stack == "base" || i%3 != 0 }
	rep, err := e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "reject", rep.Verdict, "%v", rep.Reasons)
	require.Equal(t, adapter.StatusRejected, e.candidateStatus(t, rep.Candidate))
	act, _, ok := e.c.Reg.Active(adapter.PrincipalRole(e.c.PID))
	require.False(t, ok, "%v", act)

	// a gain that is not there: the candidate solves exactly what the base solves
	e = newCycleEnv(t, 220)
	e.m.solve = func(stack string, i int) bool { return i%5 < 2 }
	rep, err = e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "keep", rep.Verdict, "%v", rep.Reasons)
	require.Contains(t, strings.Join(rep.Reasons, ";"), "no task term")

	// only 60 verified tasks: no tool set can be frozen, so there is no task to show a gain on -- keep, never promote
	e = newCycleEnv(t, 60)
	rep, err = e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "keep", rep.Verdict)
	require.Empty(t, rep.Frozen["tools"])

	// too little real data to train at all
	e = newCycleEnv(t, 0)
	e.c.Units = func() ([]PrincipalUnit, error) {
		return []PrincipalUnit{{Ref: 1, Train: true, Text: "User: " + strings.Repeat("word ", 30)}}, nil
	}
	rep, err = e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "keep", rep.Verdict)
	require.Empty(t, rep.Candidate)
	require.Empty(t, e.m.fitted)
}

func TestCycleOverviewTermCanCarryAPromotion(t *testing.T) {
	e := newCycleEnv(t, 0) // no tool traces at all
	var items []TaskItem
	for i := 0; i < 100; i++ {
		items = append(items, TaskItem{Task: fmt.Sprintf("overview-%d", i), Accept: []string{fmt.Sprintf("needle-%d", i)}})
	}
	require.NoError(t, NewOverviewTasks("user:alice", 50, items).Save(e.c.Dir))
	e.m.over = func(stack string, i int) bool { return stack == "cand" || i%4 == 0 }
	rep, err := e.c.Run(context.Background())
	require.NoError(t, err)
	require.Equal(t, "promote", rep.Verdict, "%v", rep.Reasons)
	found := false
	for _, tr := range rep.Promotion.Terms {
		if strings.HasPrefix(tr.Name, "overview") && tr.Status == gate.TermPass {
			found = true
		}
	}
	require.True(t, found, "%+v", rep.Promotion.Terms)
}

// ---- the idle tick ----

type countTrainer struct{ n int }

func (c *countTrainer) Train(context.Context, string) error { c.n++; return nil }

func TestLearnWorkerTickCostDoesNotGrowWithTheLog(t *testing.T) {
	_, g, refs := globalEnv(t, 12)
	ol := g.OutcomeLog()
	stateDir := t.TempDir()
	tr := &countTrainer{}
	now := time.Now()
	w := &LearnWorker{User: "alice", Policy: SchedulePolicy{MinIdle: time.Minute, MinNew: 5, MinInterval: time.Hour, MaxPerDay: 3},
		Memories: func() []*store.Memory { return []*store.Memory{g} },
		Pool:     func(string) *TracePool { return &TracePool{Dir: filepath.Join(stateDir, "monitor"), Log: ol} },
		StateDir: func(string) string { return stateDir }, LastActive: func() time.Time { return now.Add(-time.Hour) },
		Trainer: tr, Now: func() time.Time { return now }}
	appendBatch := func(n int) {
		for i := 0; i < n; i++ {
			_, err := ol.Append(models.Outcome{Kind: models.OutcomeRecall, Refs: []uint64{uint64(refs[i%6]), uint64(refs[6+i%6])}, Ground: []uint64{uint64(refs[i%6])}})
			require.NoError(t, err)
			_, err = ol.CreateOutcome(fmt.Sprintf("task %d", i), fmt.Sprintf("tool run-%d", i), models.ClassOK, nil, 1)
			require.NoError(t, err)
		}
	}
	appendBatch(3)
	rep, err := w.Tick(context.Background())
	require.NoError(t, err)
	require.Equal(t, 3, rep.NewTraces)
	require.False(t, rep.Decision.Run, rep.Decision.Reason)
	require.Zero(t, tr.n)
	appendBatch(3) // now 6 pending verified outcomes >= 5
	rep, err = w.Tick(context.Background())
	require.NoError(t, err)
	require.True(t, rep.Trained, rep.Decision.Reason)
	require.Equal(t, 1, tr.n)
	require.Equal(t, 6, rep.Affinity[""].Scanned, "3 recall + 3 tool records were new since the first tick")
	// a tick without news reads nothing and starts nothing; the cost does not depend on how much log lies behind the watermark
	appendBatch(400)
	rep, err = w.Tick(context.Background())
	require.NoError(t, err)
	require.Equal(t, 800, rep.Affinity[""].Scanned)
	big := rep.Took
	var quiet time.Duration
	for i := 0; i < 5; i++ {
		rep, err = w.Tick(context.Background())
		require.NoError(t, err)
		require.Zero(t, rep.Affinity[""].Scanned)
		require.Zero(t, rep.NewTraces)
		quiet = max(quiet, rep.Took)
	}
	t.Logf("tick over 800 new records: %v; quiet tick behind a log of %d records: %v", big, len(ol.All()), quiet)
	require.Less(t, quiet, big, "a tick without news is cheaper than one that learns")
	require.Equal(t, 1, tr.n, "min interval: the second job waits")
}

func TestScheduleDecisions(t *testing.T) {
	p := DefaultSchedule()
	now := time.Now()
	ok := ScopeState{PendingNew: 30}
	if d := p.Decide(ok, now.Add(-time.Hour), now, false); !d.Run {
		t.Fatalf("should run: %s", d.Reason)
	}
	for name, d := range map[string]Decision{
		"active": p.Decide(ok, now.Add(-time.Minute), now, false),
		"few":    p.Decide(ScopeState{PendingNew: 3}, now.Add(-time.Hour), now, false),
		"recent": p.Decide(ScopeState{PendingNew: 30, LastJob: now.Add(-time.Hour)}, now.Add(-time.Hour), now, false),
		"fail":   p.Decide(ScopeState{PendingNew: 30, LastFailure: now.Add(-time.Hour)}, now.Add(-time.Hour), now, false),
		"gpu":    p.Decide(ok, now.Add(-time.Hour), now, true),
		"daily":  p.Decide(ScopeState{PendingNew: 30, JobsToday: 2, DayStart: now.Add(-time.Hour), LastJob: now.Add(-10 * time.Hour)}, now.Add(-time.Hour), now, false),
	} {
		if d.Run {
			t.Errorf("%s: must not run", name)
		}
	}
}
