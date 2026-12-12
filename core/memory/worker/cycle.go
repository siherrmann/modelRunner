package worker

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/gpuer/core/stats"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// cycle.go (W6, P5b): ONE learning cycle of a principal -- build the real training set, train a candidate adapter version, measure it on the frozen real-data
// monitors against the previous version, the anchor and the base, and promote it only if the gate says so. It is model-free: the model-bound parts are the
// two interfaces below (the brain implements them with the trainer process and the loaded runner).
//
//	monitors (all REAL, frozen, held out of training):
//	  M1 tools        verified tool tasks of the outcome log              task term   (superiority)
//	  M2 accepted     the user's accepted answers (golden log)            task term   (superiority) and the replay check of Decide
//	  M3 groundedness claims of the answers supported by their excerpts   guard       (Decide)
//	  M4 cloze        masked continuations of real units                  guard       (Decide: previous, anchor, drift)
//	  M5 schema       tool answers that are valid calls of the grammar    guard       (non-inferiority)
//	  M6 overview     questions about the user's own project              task term   (superiority)
//
//	promotion: every guard holds (shown, not merely "not rejected") AND at least one task term is significantly better, on paired per-item outcomes with
//	exact one-sided tests (gpuer/core/learn/gate); too few items is "inconclusive" and keeps the current version.
//
// Incremental: the trace pool is refreshed from the log's watermark (O(new records)), the frozen sets and the cloze scores of earlier versions are
// cached, so a cycle costs the training and the measurement of the CANDIDATE (and of the base answers), not a rescan of anything.

// StackRef names an adapter stack to measure: a version of the principal's adapter, or the base model (Version "none").
type StackRef struct{ Name, Version string }

// StackBase is the model without any principal adapter.
var StackBase = StackRef{Name: "base", Version: "none"}

// Prompt is a question under presented excerpts (greedy, no history; nil excerpts: the question alone).
type Prompt struct {
	Excerpts []string
	Question string
}

// Measurer runs a stack of the model (the model-bound side, implemented by the brain).
type Measurer interface {
	// Cloze scores the frozen cloze set (mean nats per target token per item).
	Cloze(ctx context.Context, f *FrozenSet, st StackRef) (gate.ClozeScores, error)
	// Answer answers every prompt greedily with the stack and returns the answers (thinking removed).
	Answer(ctx context.Context, st StackRef, ps []Prompt) ([]string, error)
}

// Fitter trains one candidate version (the model-bound side: the trainer process).
type Fitter interface {
	// Fit trains on the set (continuing from prev when there is one), commits the candidate checkpoint with its manifest (training data hash, the
	// contributors of the set, the epoch, the parent) and returns it.
	Fit(ctx context.Context, set *TrainingSet, prev *adapter.Checkpoint, epoch uint64) (adapter.Checkpoint, error)
}

// CycleConfig holds the knobs of a cycle; zero fields take the defaults.
type CycleConfig struct {
	Gate         gate.GateConfig // thresholds of the continuous checks (cloze, groundedness, replay)
	Alpha        float64         // one-sided level of the task terms (0.05)
	MinN         int             // items a task term needs (100)
	SchemaMargin float64         // tolerated loss of tool-schema validity (0.05)
	TaskMargin   float64         // required gain of a task term (0 = any significant gain)
	FreezeTools  int             // items of the frozen tool set; fewer verified tasks: none is frozen (100)
	FreezeCloze  int             // items of the frozen cloze set (96)
	MaxTraces    int             // tool traces per cycle (400)
	MaxReplay    int             // accepted exchanges replayed per stack (40)
	ReplayFrac   float64         // replay examples as a share of the new real examples (0.25)
	Anchors      int             // self-distillation anchors (100)
	MinExamples  int             // fewer real examples than this: keep (8)
	Build        BuildOpts
	Valid        func(call string) bool // the tool grammar (M5); nil: any non-empty call is valid
	NoPromote    bool                   // stop after the gate: the candidate stays a candidate
	Seed         int64
}

func (c *CycleConfig) fill() {
	if c.Alpha <= 0 {
		c.Alpha = 0.05
	}
	if c.MinN <= 0 {
		c.MinN = 100
	}
	if c.SchemaMargin <= 0 {
		c.SchemaMargin = 0.05
	}
	if c.FreezeTools <= 0 {
		c.FreezeTools = 100
	}
	if c.FreezeCloze <= 0 {
		c.FreezeCloze = 96
	}
	if c.MaxTraces <= 0 {
		c.MaxTraces = 400
	}
	if c.MaxReplay <= 0 {
		c.MaxReplay = 40
	}
	if c.ReplayFrac <= 0 {
		c.ReplayFrac = 0.25
	}
	if c.Anchors <= 0 {
		c.Anchors = 100
	}
	if c.MinExamples <= 0 {
		c.MinExamples = 8
	}
	if c.Seed == 0 {
		c.Seed = 7
	}
}

// Cycle is the environment of one principal's learning cycle.
type Cycle struct {
	PID    string
	Mgr    *store.Manager
	Mem    *store.Memory    // the principal's memory (outcome log, epoch)
	Reg    *AdapterRegistry // the adapter registry
	Dir    string           // the principal's monitor directory
	Decode func([]int32) (string, error)
	Fit    Fitter
	Meas   Measurer
	Cfg    CycleConfig
	// Optional seams (tests, and callers that hold the data elsewhere): the real units of the principal, the training flag of a contributor, the
	// store epoch and the audit trail. The defaults read them from Mgr and Mem.
	Units    func() ([]PrincipalUnit, error)
	MayTrain func(member uint32) bool
	Epoch    func() uint64
	Audit    func(action, detail string)
}

// CycleReport says what a cycle did.
type CycleReport struct {
	Verdict    string                   // promote | reject | keep
	Reasons    []string                 //
	Candidate  string                   // the candidate checkpoint id ("" when nothing was trained)
	Promotion  gate.Promotion           // terms and checks of the decision
	Examples   map[ExampleKind]int      // the training set by source
	NewTraces  int                      // tool traces added to the pool by this cycle
	PoolTraces int                      // verified tool traces in the pool
	Frozen     map[string]string        // monitor -> frozen set id
	Took       map[string]time.Duration // phases
}

// measured is what one stack did on the monitors.
type measured struct {
	cloze  gate.ClozeScores
	agree  []bool
	ground []gate.Ground
	tools  []bool
	valid  []bool
	over   []bool
}

func (c *Cycle) valid(call string) bool {
	if c.Cfg.Valid != nil {
		return call != "" && c.Cfg.Valid(call)
	}
	return call != ""
}

// FreezeTools freezes the tool task set from the pool now (explicit action; returns nil when there are not enough verified tasks).
func (c *Cycle) FreezeTools(pool *TracePool) (*TaskSet, error) {
	c.Cfg.fill()
	ts, err := pool.Traces()
	if err != nil {
		return nil, err
	}
	s := BuildToolTasks(c.PID, ts, c.epoch(), c.Cfg.FreezeTools, 1)
	if len(s.Items) < c.Cfg.FreezeTools {
		return nil, nil
	}
	return s, s.Save(c.Dir)
}

// Run performs one cycle.
func (c *Cycle) Run(ctx context.Context) (CycleReport, error) {
	c.Cfg.fill()
	cfg := c.Cfg
	rep := CycleReport{Verdict: "keep", Examples: map[ExampleKind]int{}, Frozen: map[string]string{}, Took: map[string]time.Duration{}}
	phase := func(name string, t0 time.Time) { rep.Took[name] = time.Since(t0) }
	epoch := c.epoch()

	// ---- incremental inputs ----
	t0 := time.Now()
	pool := &TracePool{Dir: c.Dir, Log: c.Mem.OutcomeLog()}
	added, _, err := pool.Refresh()
	if err != nil {
		return rep, fmt.Errorf("trace pool: %w", err)
	}
	rep.NewTraces = added
	traces, err := pool.Traces()
	if err != nil {
		return rep, err
	}
	for _, t := range traces {
		if t.Class.Success() && !t.Bad {
			rep.PoolTraces++
		}
	}
	phase("pool", t0)

	// ---- frozen monitors (immutable; created once from real data, held out of training) ----
	t0 = time.Now()
	units, err := c.units()
	if err != nil {
		return rep, err
	}
	fz, err := LatestFrozen(c.Dir)
	if err != nil {
		return rep, err
	}
	if fz == nil {
		fz = BuildFrozen(c.PID, units, epoch, ClozeConfig{MaxItems: cfg.FreezeCloze, Seed: 1})
		if len(fz.Items) > 0 {
			if err := fz.Save(c.Dir); err != nil {
				return rep, err
			}
		} else {
			fz = nil
		}
	}
	tools, err := LatestTaskSet(c.Dir, TaskTools)
	if err != nil {
		return rep, err
	}
	if tools == nil {
		if tools, err = c.FreezeTools(pool); err != nil {
			return rep, err
		}
	}
	over, err := LatestTaskSet(c.Dir, TaskOverview)
	if err != nil {
		return rep, err
	}
	held := map[string]bool{}
	for _, s := range []*TaskSet{tools, over} {
		if s != nil {
			rep.Frozen[string(s.Kind)] = s.ID
			for id := range s.TaskIDs() {
				held[id] = true
			}
		}
	}
	if fz == nil {
		rep.Reasons = []string{"no real units to freeze a cloze reference set from yet"}
		return rep, nil
	}
	rep.Frozen["cloze"] = fz.ID
	phase("frozen", t0)

	// ---- the real training set ----
	t0 = time.Now()
	ms, err := OpenMonitorStore(c.Dir)
	if err != nil {
		return rep, err
	}
	role := adapter.PrincipalRole(c.PID)
	st, err := c.Reg.Store(role)
	if err != nil {
		return rep, err
	}
	prev, hasPrev := st.Active()
	opts := cfg.Build
	opts.Held = fz.UnitSet()
	if opts.Neighbors == nil && c.Decode != nil && c.Mgr != nil { // retrieval-supported next text: the principal's own related blocks as context
		if sc, serr := c.Mgr.PrincipalScope(c.PID); serr == nil {
			opts.Neighbors = ScopeNeighbors(sc, c.Decode, 2, 80)
		}
	}
	mayTrain := c.mayTrain
	set := &TrainingSet{}
	sel := SelectTraces(traces, SelectOpts{Exclude: held, MaxTraces: cfg.MaxTraces, Contribute: mayTrain})
	set.Examples = append(set.Examples, ToolExamples(sel, opts)...)
	if gl, gerr := OpenGoldenLog(c.Dir); gerr == nil {
		if es, aerr := gl.Accepted(false); aerr == nil {
			set.Examples = append(set.Examples, AnswerExamples(es, opts, mayTrain)...)
		}
	}
	set.Examples = append(set.Examples, UnitExamples(units, opts)...)
	nReal := len(set.Examples)
	if nReal < cfg.MinExamples {
		rep.Reasons = []string{fmt.Sprintf("insufficient real data to train: %d examples, need %d", nReal, cfg.MinExamples)}
		return rep, nil
	}
	set.Examples = append(set.Examples, ReplayExamples(LoadLastTraining(c.Dir), int(cfg.ReplayFrac*float64(nReal)), cfg.Seed)...)
	var anchorTasks []string
	for _, e := range sel {
		anchorTasks = append(anchorTasks, e.Task)
	}
	if an, aerr := AnchorExamples(ctx, c.Meas, anchorTasks, opts, c.valid, cfg.Anchors); aerr == nil {
		set.Examples = append(set.Examples, an...)
	} else {
		return rep, fmt.Errorf("self-distillation anchors: %w", aerr)
	}
	set.Shuffle(cfg.Seed)
	set.Seal()
	for k, n := range set.Counts {
		rep.Examples[k] = n
	}
	phase("build", t0)

	// ---- train the candidate ----
	t0 = time.Now()
	var prevPtr *adapter.Checkpoint
	if hasPrev {
		prevPtr = &prev
	}
	cand, err := c.Fit.Fit(ctx, set, prevPtr, epoch)
	if err != nil {
		return rep, fmt.Errorf("training: %w", err)
	}
	rep.Candidate = cand.ID
	_ = SaveLastTraining(c.Dir, set.Examples)
	phase("fit", t0)

	// ---- measure ----
	t0 = time.Now()
	anchor := ms.GetAnchor()
	stacks := []StackRef{{"current", cand.ID}, StackBase}
	if hasPrev {
		stacks = append(stacks, StackRef{"previous", prev.ID})
	}
	if anchor != nil && (!hasPrev || anchor.Version != prev.ID) {
		stacks = append(stacks, StackRef{"anchor", anchor.Version})
	}
	var golden []GoldenEntry
	if gl, gerr := OpenGoldenLog(c.Dir); gerr == nil {
		if es, aerr := gl.Accepted(false); aerr == nil {
			for i := len(es) - 1; i >= 0 && len(golden) < cfg.MaxReplay; i-- {
				if len(es[i].Excerpts) > 0 || es[i].Q != "" {
					golden = append(golden, es[i])
				}
			}
		}
	}
	var tp, op []Prompt
	if tools != nil {
		for _, it := range tools.Items {
			tp = append(tp, Prompt{Question: opts.ToolPromptOrDefault()(it.Task)})
		}
	}
	if over != nil {
		for _, it := range over.Items {
			op = append(op, Prompt{Question: it.Task})
		}
	}
	got := map[string]*measured{}
	for _, s := range stacks {
		m, err := c.measure(ctx, ms, fz, s, golden, tools, tp, over, op)
		if err != nil {
			return rep, fmt.Errorf("measuring %s: %w", s.Name, err)
		}
		got[s.Name] = m
	}
	phase("measure", t0)

	// ---- decide ----
	cur, base := got["current"], got[StackBase.Name]
	ref := base
	refName := "base"
	if p, ok := got["previous"]; ok {
		ref, refName = p, "previous version"
	}
	in := gate.GateInput{Cand: stackOf(cur, "current"), Base: stackOf(base, "base")}
	if p, ok := got["previous"]; ok {
		in.Prev = stackOf(p, "previous")
	}
	if a, ok := got["anchor"]; ok {
		in.Anchor = stackOf(a, "anchor")
	} else if hasPrev && anchor != nil && anchor.Version == prev.ID {
		in.Anchor = in.Prev
	}
	d := gate.Decide(cfg.Gate, in)
	var guards, tasks []gate.Term
	if len(cur.valid) > 0 {
		guards = append(guards, gate.Term{Name: "tool-schema validity vs " + refName, Cand: cur.valid, Ref: ref.valid, Margin: cfg.SchemaMargin, Alpha: cfg.Alpha, MinN: cfg.MinN})
	}
	if len(cur.tools) > 0 {
		tasks = append(tasks, gate.Term{Name: "verified tool tasks vs " + refName, Cand: cur.tools, Ref: ref.tools, Margin: cfg.TaskMargin, Alpha: cfg.Alpha, MinN: cfg.MinN})
	}
	if len(cur.agree) > 0 {
		tasks = append(tasks, gate.Term{Name: "accepted answers vs " + refName, Cand: cur.agree, Ref: ref.agree, Margin: cfg.TaskMargin, Alpha: cfg.Alpha, MinN: cfg.MinN})
	}
	if len(cur.over) > 0 {
		tasks = append(tasks, gate.Term{Name: "overview questions vs " + refName, Cand: cur.over, Ref: ref.over, Margin: cfg.TaskMargin, Alpha: cfg.Alpha, MinN: cfg.MinN})
	}
	rep.Promotion = gate.Combine(d, gate.DecideTerms(guards, tasks))
	rep.Verdict, rep.Reasons = rep.Promotion.Verdict, rep.Promotion.Reasons

	// ---- act ----
	metrics := map[string]float64{"cloze": stats.Mean(cur.cloze.Loss), "cloze_base": stats.Mean(base.cloze.Loss)}
	if len(cur.tools) > 0 {
		metrics["tools"], metrics["tools_ref"] = rate(cur.tools), rate(ref.tools)
	}
	if len(cur.agree) > 0 {
		metrics["agree"], metrics["agree_ref"] = rate(cur.agree), rate(ref.agree)
	}
	if len(cur.valid) > 0 {
		metrics["valid"], metrics["valid_ref"] = rate(cur.valid), rate(ref.valid)
	}
	switch rep.Verdict {
	case "promote":
		metrics["decision"] = 1
	case "reject":
		metrics["decision"] = -1
	}
	_ = ms.Append(MetricRecord{Kind: "gate", Version: cand.ID, Epoch: epoch, Frozen: fz.ID, Metrics: metrics, Note: rep.Verdict})
	reason := strings.Join(rep.Reasons, "; ")
	gateInfo := map[string]any{"promotion": rep.Promotion, "frozen": rep.Frozen, "time": time.Now().UTC().Format(time.RFC3339)}
	setGate := func(status string) {
		_ = c.Reg.UpdateManifest(role, cand.ID, func(m *adapter.Manifest) { m.Gate, m.Reason, m.Status = gateInfo, reason, status })
	}
	switch {
	case rep.Verdict == "promote" && !cfg.NoPromote:
		if err := c.Reg.ActivateCheckpoint(role, cand.ID, "real-data gate passed: "+reason); err != nil {
			return rep, err
		}
		_ = c.Reg.UpdateManifest(role, cand.ID, func(m *adapter.Manifest) { m.Gate, m.Reason = gateInfo, reason })
		if ms.GetAnchor() == nil {
			_ = ms.SetAnchor(Anchor{Version: cand.ID, Epoch: epoch, Frozen: fz.ID})
		}
		c.audit("promote-adapter", cand.ID+": "+reason)
	case rep.Verdict == "reject":
		_ = c.Reg.Reject(role, cand.ID, reason, nil)
		setGate(adapter.StatusRejected)
		c.audit("reject-adapter", cand.ID+": "+reason)
	default:
		setGate(adapter.StatusCandidate)
	}
	return rep, nil
}

// ToolPromptOrDefault returns the tool prompt function (the task itself when none is set).
func (o BuildOpts) ToolPromptOrDefault() func(string) string {
	if o.ToolPrompt != nil {
		return o.ToolPrompt
	}
	return func(t string) string { return t }
}

func rate(b []bool) float64 {
	if len(b) == 0 {
		return 0
	}
	n := 0
	for _, x := range b {
		if x {
			n++
		}
	}
	return float64(n) / float64(len(b))
}

func stackOf(m *measured, name string) *gate.Stack {
	if m == nil {
		return nil
	}
	return &gate.Stack{Name: name, Cloze: m.cloze, Ground: m.ground, Agree: m.agree}
}

// ClozeScores returns the cloze scores of a stack on the frozen set: from the cache of the monitor store when the stack was scored on this set before
// (an earlier version or the anchor is scored once, not at every gate run), otherwise measured and cached.
func ClozeScores(ctx context.Context, ms *MonitorStore, m Measurer, f *FrozenSet, st StackRef) (gate.ClozeScores, error) {
	if cs, ok := ms.GetScores(f.ID, st.Version); ok && len(cs.Loss) == len(f.Items) {
		return cs, nil
	}
	cs, err := m.Cloze(ctx, f, st)
	if err != nil {
		return cs, err
	}
	_ = ms.PutScores(f.ID, st.Version, cs)
	return cs, nil
}

// GoldenReplay replays the accepted exchanges of the golden log with a stack (the question under the excerpts that were presented back then, greedy, no
// history) and judges every answer against the accepted one (agreement) and against its excerpts (groundedness).
func GoldenReplay(ctx context.Context, m Measurer, st StackRef, golden []GoldenEntry) (agree []bool, ground []gate.Ground, err error) {
	if len(golden) == 0 {
		return nil, nil, nil
	}
	ps := make([]Prompt, len(golden))
	for i, e := range golden {
		ps[i] = Prompt{Excerpts: e.Excerpts, Question: e.Q}
	}
	ans, err := m.Answer(ctx, st, ps)
	if err != nil {
		return nil, nil, err
	}
	for i, e := range golden {
		if i >= len(ans) {
			break
		}
		agree = append(agree, Agree(ans[i], e.A, 0.6))
		if len(e.Excerpts) > 0 { // groundedness against presented excerpts only means something when there were some
			ground = append(ground, CheckAnswer(ans[i], e.Excerpts, nil))
		} else {
			ground = append(ground, gate.Ground{})
		}
	}
	return agree, ground, nil
}

// measure runs one stack over all monitors.
func (c *Cycle) measure(ctx context.Context, ms *MonitorStore, f *FrozenSet, s StackRef, golden []GoldenEntry, tools *TaskSet, tp []Prompt, over *TaskSet, op []Prompt) (*measured, error) {
	m := &measured{}
	var err error
	if m.cloze, err = ClozeScores(ctx, ms, c.Meas, f, s); err != nil {
		return nil, err
	}
	if m.agree, m.ground, err = GoldenReplay(ctx, c.Meas, s, golden); err != nil {
		return nil, err
	}
	if len(tp) > 0 {
		ans, err := c.Meas.Answer(ctx, s, tp)
		if err != nil {
			return nil, err
		}
		for i, it := range tools.Items {
			a := ""
			if i < len(ans) {
				a = ans[i]
			}
			m.tools = append(m.tools, tools.Solved(it, a))
			m.valid = append(m.valid, c.valid(ExtractCall(a)))
		}
	}
	if len(op) > 0 {
		ans, err := c.Meas.Answer(ctx, s, op)
		if err != nil {
			return nil, err
		}
		for i, it := range over.Items {
			a := ""
			if i < len(ans) {
				a = ans[i]
			}
			m.over = append(m.over, over.Solved(it, a))
		}
	}
	return m, nil
}

func (c *Cycle) epoch() uint64 {
	switch {
	case c.Epoch != nil:
		return c.Epoch()
	case c.Mem != nil && c.Mem.Scope != nil:
		return c.Mem.Scope.Epoch()
	}
	return 0
}

func (c *Cycle) units() ([]PrincipalUnit, error) {
	if c.Units != nil {
		return c.Units()
	}
	if c.Decode == nil {
		return nil, errors.New("worker: a cycle needs the tokenizer's decode (the units are stored as token ids)")
	}
	return PrincipalUnits(c.Mgr, c.PID, c.Decode)
}

func (c *Cycle) mayTrain(m uint32) bool {
	switch {
	case m == 0:
		return true
	case c.MayTrain != nil:
		return c.MayTrain(m)
	case c.Mgr != nil:
		return c.Mgr.MayTrain(c.Mgr.MemberName(m), c.PID)
	}
	return true
}

func (c *Cycle) audit(action, detail string) {
	switch {
	case c.Audit != nil:
		c.Audit(action, detail)
	case c.Mgr != nil:
		c.Mgr.Audit("learn", action, c.PID, detail)
	}
}
