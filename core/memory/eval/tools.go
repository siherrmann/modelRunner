package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// tools.go: the tools suite (R3 "ever more accurate answers / tool calls", formerly accept R3/tools) and the fixture it shares with the learn suite.
//
// Tasks are derived from the real repository with truth from go/ast and the file tree and answered as ONE tool call in the real tool grammar of the coder
// (coder/core/tools/miner/miner.tool + file.tool). Scored on (i) a schema-valid call, (ii) the right tool, (iii) the right first argument; the "knowledge" tasks
// are those whose path or symbol is not in the task text (only the memory can supply it). Arms: off (empty brain), on (the repository ingested as global
// documents). The tasks of all seeds are pooled (the thresholds need n >= 200). Fabricated: the task wording.

// toolFiles are the grammar files of the coder tools, relative to the repository root: coder is checked out next to modelrunner.
var toolFiles = []string{"../coder/core/tools/miner/miner.tool", "../coder/core/tools/file.tool"}

type toolFixture struct {
	repo  *Repo
	cmds  []*ToolCmd
	tasks []ToolTask // evaluation set (all seeds, de-duplicated)
	train []ToolTask // usage-phase tasks: a different seed, none shared with the evaluation set
	docs  []models.Document
}

// ToolSystem is the system line that lists the commands the model may use.
func ToolSystem(cmds []*ToolCmd) string {
	var sb strings.Builder
	sb.WriteString("You work on a code project and can use exactly these commands (a command is one line, arguments after the name):\n")
	for _, c := range cmds {
		sb.WriteString(c.Synopsis() + "\n")
	}
	sb.WriteString("\nReply with exactly ONE command line from the list above that does the task, and nothing else. Paths are relative to the project root. The user's message is the task.")
	return sb.String()
}

func countKnowledge(ts []ToolTask) int {
	n := 0
	for _, t := range ts {
		if t.Knowledge {
			n++
		}
	}
	return n
}

// loadToolFixture freezes the tool tasks, the grammar and the documents of the repository; the hash covers all of them.
func loadToolFixture(env *Env) (*toolFixture, string, error) {
	o := env.Opts
	r, err := loadRepo(env.path("."), RepoDirs)
	if err != nil {
		return nil, "", err
	}
	tf := &toolFixture{repo: r}
	var gram []string
	for _, f := range toolFiles {
		p := env.path(f)
		cs, err := ParseTool(p)
		if err != nil {
			return nil, "", skip("tool grammar %s not readable (%v)", f, err)
		}
		if b, err := os.ReadFile(p); err == nil { // #nosec G304 -- the evaluation reads the repository and files the user names
			gram = append(gram, HashOf(string(b)))
		}
		for _, c := range cs {
			if c.Tier == "listed" || strings.HasPrefix(c.Bin, "file") {
				tf.cmds = append(tf.cmds, c)
			}
		}
	}
	seen := map[string]bool{}
	for _, seed := range o.ToolSeeds {
		for _, t := range ToolTasks(r, o.ToolPerKind, seed) {
			if !seen[t.Text] {
				seen[t.Text] = true
				tf.tasks = append(tf.tasks, t)
			}
		}
	}
	for _, t := range ToolTasks(r, o.ToolPerKind, o.Seed+100) {
		if !seen[t.Text] {
			tf.train = append(tf.train, t)
		}
	}
	for _, f := range repoFilesWithTests(r) {
		tf.docs = append(tf.docs, models.Document{ID: f.rel, Version: 1, Text: f.text, Meta: map[string]string{"title": f.rel}})
	}
	b, _ := json.Marshal(tf.tasks)
	tb, _ := json.Marshal(tf.train)
	return tf, HashOf(append(gram, string(b), string(tb), fmt.Sprint(len(tf.docs)), fmt.Sprint(o.Seed, o.ToolSeeds, o.ToolPerKind))...), nil
}

// repoFilesWithTests are the files of repoFiles plus the _test files the tasks may refer to.
func repoFilesWithTests(r *Repo) []repoFile {
	fs := repoFiles(r)
	for rel := range r.TestFile {
		if b, err := os.ReadFile(filepath.Join(r.Root, rel)); err == nil { // #nosec G304 -- the evaluation reads the repository and files the user names
			fs = append(fs, repoFile{rel, string(b)})
		}
	}
	sort.Slice(fs, func(i, j int) bool { return fs[i].rel < fs[j].rel })
	return fs
}

// toolOutcome is the per-task outcome of one pass over a task set.
type toolOutcome struct {
	valid, tool, args, argsK []bool
	argsAll                  []bool // args per task (aligned with the task list, for pairing)
	ttft                     []float64
}

func countTrue(b []bool) int {
	n := 0
	for _, x := range b {
		if x {
			n++
		}
	}
	return n
}

// askTools asks every task as ONE tool call and scores it.
func askTools(ctx context.Context, env *Env, e *brain.Endless, cmds []*ToolCmd, ts []ToolTask, label string, res *Result, ephemeral bool) (*toolOutcome, error) {
	out := &toolOutcome{}
	for _, t := range ts {
		r0, err := e.Chat(ctx, "dev", "Task: "+t.Text, brain.ChatOptions{MaxTokens: 60, Ephemeral: ephemeral})
		if err != nil {
			return nil, err
		}
		ans := strings.TrimSpace(answerText(r0.Answer))
		call, ok, why := ParseCall(cmds, ans)
		v, tool, args := t.Score(call, ok)
		out.valid, out.tool, out.args, out.argsAll = append(out.valid, v), append(out.tool, tool), append(out.args, args), append(out.argsAll, args)
		if t.Knowledge {
			out.argsK = append(out.argsK, args)
		}
		out.ttft = append(out.ttft, ms(r0.TTFT))
		res.Row(map[string]any{"arm": label, "id": t.ID, "kind": t.Kind, "knowledge": t.Knowledge, "valid": v, "tool": tool, "args": args, "why": why, "answer": trunc(ans, 160), "ttft_ms": ms(r0.TTFT)})
	}
	return out, nil
}

// recordTools adds the rates of one arm to the result as metrics "<prefix>.valid|tool|args|args_knowledge" and prints the line of the arm.
func recordTools(res *Result, prefix, label string, o *toolOutcome) {
	res.AddRate(prefix+".valid", countTrue(o.valid), len(o.valid))
	res.AddRate(prefix+".tool", countTrue(o.tool), len(o.tool))
	res.AddRate(prefix+".args", countTrue(o.args), len(o.args))
	res.AddRate(prefix+".args_knowledge", countTrue(o.argsK), len(o.argsK))
	res.Add(Metric{Name: prefix + ".ttft_median_ms", Value: Median(o.ttft), Unit: "ms"})
	res.Print("== %s: valid %d/%d tool %d/%d args %d/%d args(knowledge tasks) %d/%d\n", label, countTrue(o.valid), len(o.valid), countTrue(o.tool), len(o.tool),
		countTrue(o.args), len(o.args), countTrue(o.argsK), len(o.argsK))
}

// ---- tools ----

type toolsSuite struct{}

func (toolsSuite) Name() string { return "tools" }
func (toolsSuite) Doc() string {
	return "R3: tool calls in the real grammar on tasks from the repository: valid / right tool / right argument (brain off vs on)"
}
func (toolsSuite) NeedsModel() bool { return true }

// Thresholds: plan 11.3: valid calls >= 89/90 (and never below the brain-off base minus one point: a check of the run), right arguments of the brain with the structure
// layer (learning off) >= 70/90, the knowledge subset >= 28/40; n >= 200 tasks (3 seeds), paired.
func (toolsSuite) Thresholds() []Threshold {
	const src = "plan 11.3"
	return []Threshold{
		{Metric: "tools.on.valid", Op: AtLeast, Bound: 89.0 / 90, MinN: 200, Source: src},
		{Metric: "tools.on.args", Op: AtLeast, Bound: 70.0 / 90, MinN: 200, Source: src},
		{Metric: "tools.on.args_knowledge", Op: AtLeast, Bound: 28.0 / 40, MinN: 100, Source: src},
	}
}

func (toolsSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	tf, hash, err := loadToolFixture(env)
	if err != nil {
		return Fixture{}, err
	}
	return Fixture{Hash: hash, Items: len(tf.tasks), Data: tf, Info: map[string]any{"tasks": len(tf.tasks), "knowledge": countKnowledge(tf.tasks), "train": len(tf.train),
		"commands": len(tf.cmds), "documents": len(tf.docs), "seeds": env.Opts.ToolSeeds}}, nil
}

func (toolsSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	tf := fx.Data.(*toolFixture)
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("tools")
	res.Params = map[string]any{"seeds": env.Opts.ToolSeeds, "perKind": env.Opts.ToolPerKind, "tasks": len(tf.tasks)}
	res.Note("%d test tasks (%d need repo knowledge), %d commands in the prompt", len(tf.tasks), countKnowledge(tf.tasks), len(tf.cmds))
	res.Print("%s\n", res.Notes[0])
	outs := map[string]*toolOutcome{}
	for _, arm := range []string{"off", "on"} {
		e, err := env.OpenBrain(pipe, env.FreshDir("tools-"+arm))
		if err != nil {
			return res, err
		}
		e.Instruction = ToolSystem(tf.cmds)
		if arm == "on" {
			st, err := e.IngestGlobal(ctx, tf.docs)
			if err != nil {
				_ = e.Close()
				return res, err
			}
			res.Print("corpus: %d files, %d tokens in %v\n", st.Docs, st.Tokens, st.Elapsed.Round(time.Millisecond))
			res.AddValue("tools.corpus_tokens", float64(st.Tokens), "tokens")
		}
		o, err := askTools(ctx, env, e, tf.cmds, tf.tasks, arm, res, true)
		_ = e.Close()
		if err != nil {
			return res, err
		}
		outs[arm] = o
		recordTools(res, "tools."+arm, arm, o)
	}
	// paired: the brain against the empty brain on the same tasks
	for _, k := range []struct {
		name string
		a, b []bool
	}{{"valid", outs["on"].valid, outs["off"].valid}, {"tool", outs["on"].tool, outs["off"].tool}, {"args", outs["on"].args, outs["off"].args}} {
		p := Paired(k.a, k.b)
		res.Row(map[string]any{"paired": "on vs off", "criterion": k.name, "n": p.N, "on": p.A, "off": p.B, "onlyOn": p.OnlyA, "onlyOff": p.OnlyB, "diff": p.Diff, "lo": p.Lo, "hi": p.Hi, "p": p.P})
		res.Print("paired on vs off (%s): %d vs %d of %d, only on %d / only off %d, diff %+.3f [%.3f, %.3f], p %.4g\n", k.name, p.A, p.B, p.N, p.OnlyA, p.OnlyB, p.Diff, p.Lo, p.Hi, p.P)
	}
	// valid calls never below the brain-off base minus one point
	on, off := outs["on"].valid, outs["off"].valid
	if len(on) > 0 {
		ron, roff := float64(countTrue(on))/float64(len(on)), float64(countTrue(off))/float64(len(off))
		v := Pass
		if ron < roff-0.01-tol {
			v = Fail
		}
		res.Checks = append(res.Checks, Check{Name: "tools.on.valid >= tools.off.valid - 0.01", Metric: "tools.on.valid", Op: AtLeast, Bound: roff - 0.01, Value: ron, N: len(on), Verdict: v, Source: "plan 11.3"})
	}
	return res, nil
}

// ---- learn ----

type learnSuite struct{}

func (learnSuite) Name() string { return "learn" }
func (learnSuite) Doc() string {
	return "R3/R5: learning from use against its control arms (Full / LearnOff / Seed2, AdapterOff when an adapter pool is attached), paired"
}
func (learnSuite) NeedsModel() bool { return true }

// Thresholds: plan 11.3 / 11.4: the learning arm beats the "learning off" control (same history in the context) by >= 5 tasks at p < .05 on a task set that was not
// part of the usage phase; n >= 100; the gain must exceed the flips between two seeds. The verdict itself is decided by evalx Arms (gpuer/core/learn/gate); the metrics
// below are the rates behind it.
func (learnSuite) Thresholds() []Threshold {
	return []Threshold{{Metric: "learn.gain_items", Op: AtLeast, Bound: 5, MinN: 100, Source: "plan 11.3 (R3 learning arm >= control + 5 tasks, p < .05)"}}
}

func (learnSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	tf, hash, err := loadToolFixture(env)
	if err != nil {
		return Fixture{}, err
	}
	if len(tf.train) == 0 {
		return Fixture{}, skip("no usage tasks could be derived")
	}
	return Fixture{Hash: HashOf(hash, fmt.Sprint(env.Opts.UsageN)), Items: len(tf.tasks), Data: tf,
		Info: map[string]any{"tasks": len(tf.tasks), "usage": min(env.Opts.UsageN, len(tf.train)), "train": len(tf.train)}}, nil
}

// adapterArm says which principal adapter an arm of the learn suite answers with: none configured (the command's own pool, if any), the trained adapter of
// Opts.AdapterFrom, or the pool without any adapter.
type adapterArm int

const (
	adapterDefault adapterArm = iota
	adapterOn
	adapterOffArm
)

// usageArm runs one arm: a fresh brain with the repository, UsageN real exchanges on other tasks (each writes an outcome of the log: the verified call), the
// outcome log applied to the affinity (unless learnOff), then the evaluation set. order shuffles the usage tasks (a second seed of the same arm).
func usageArm(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, tf *toolFixture, name string, learnOff bool, order int64, ad adapterArm) ([]bool, error) {
	env.AdapterDir, env.AdapterOff = "", false
	switch ad {
	case adapterOn:
		env.AdapterDir = env.Opts.AdapterFrom
	case adapterOffArm:
		env.AdapterOff = true
	}
	defer func() { env.AdapterDir, env.AdapterOff = "", false }()
	e, err := env.OpenBrain(pipe, env.FreshDir("learn-"+name))
	if err != nil {
		return nil, err
	}
	defer e.Close()
	e.Instruction = ToolSystem(tf.cmds)
	if _, err := e.IngestGlobal(ctx, tf.docs); err != nil {
		return nil, err
	}
	e.NoLearn = learnOff
	use := append([]ToolTask(nil), tf.train...)
	if order != 0 {
		rand.New(rand.NewSource(order)).Shuffle(len(use), func(i, j int) { use[i], use[j] = use[j], use[i] }) // #nosec G404 -- seeded so that a run can be repeated, not security
	}
	okTrain := 0
	for i, t := range use {
		if i >= env.Opts.UsageN {
			break
		}
		r0, err := e.Chat(ctx, "dev", "Task: "+t.Text, brain.ChatOptions{MaxTokens: 60})
		if err != nil {
			return nil, err
		}
		ans := strings.TrimSpace(answerText(r0.Answer))
		call, ok, _ := ParseCall(tf.cmds, ans)
		_, _, a := t.Score(call, ok)
		if a {
			okTrain++
		}
		class := models.ClassError // the verified result of the call is an outcome of the log: the arguments were right or they were not
		if a {
			class = models.ClassOK
		}
		if first := strings.SplitN(ans, "\n", 2)[0]; first != "" {
			_, _ = e.NoteOutcome("Task: "+t.Text, first, class, nil)
		}
	}
	// the worker applies the outcome log to the affinity (the idle worker does so in a long-running chat); the learning-off arm keeps the same exchanges in the context
	if _, err := e.ApplyLearning(); err != nil {
		return nil, err
	}
	res.Print("usage phase (%s): %d exchanges, %d correct\n", name, min(env.Opts.UsageN, len(use)), okTrain)
	o, err := askTools(ctx, env, e, tf.cmds, tf.tasks, name, res, true)
	if err != nil {
		return nil, err
	}
	recordTools(res, "learn."+name, name, o)
	return o.argsAll, nil
}

func (learnSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	tf := fx.Data.(*toolFixture)
	o := env.Opts
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("learn")
	res.Params = map[string]any{"usage": o.UsageN, "minGain": o.MinGain, "minN": o.MinN, "tasks": len(tf.tasks)}
	arms := Arms{Name: "tool arguments"}
	// with a trained principal adapter (--adapter-from, needs the pool --adapter-extra-rank) every arm answers with it except the AdapterOff arm, which runs the
	// same pool without any adapter: Full vs AdapterOff is what the adapter adds, Full vs LearnOff what the learning of the affinity adds on top of the history
	ad := adapterDefault
	if o.AdapterFrom != "" {
		ad = adapterOn
	}
	if arms.Full, err = usageArm(ctx, env, pipe, res, tf, "full", false, 0, ad); err != nil {
		return res, err
	}
	if arms.LearnOff, err = usageArm(ctx, env, pipe, res, tf, "learnoff", true, 0, ad); err != nil {
		return res, err
	}
	if arms.Seed2, err = usageArm(ctx, env, pipe, res, tf, "seed2", false, o.Seed+7, ad); err != nil {
		return res, err
	}
	if o.AdapterFrom != "" {
		if arms.AdapterOff, err = usageArm(ctx, env, pipe, res, tf, "adapteroff", false, 0, adapterOffArm); err != nil {
			return res, err
		}
	} else {
		res.Note("adapter-off arm not run: it needs a trained principal adapter (--adapter-from DIR, --adapter-extra-rank; train one with `memory learn cycle`)")
	}
	rep := arms.Evaluate(ArmsOptions{MinGain: o.MinGain, MinN: o.MinN})
	res.Print("%s", rep.String())
	res.AddRate("learn.full", countTrue(arms.Full), len(arms.Full))
	res.AddRate("learn.learnoff", countTrue(arms.LearnOff), len(arms.LearnOff))
	res.AddRate("learn.seed2", countTrue(arms.Seed2), len(arms.Seed2))
	if arms.AdapterOff != nil {
		res.AddRate("learn.adapteroff", countTrue(arms.AdapterOff), len(arms.AdapterOff))
		if rep.Adapter != nil {
			res.Add(Metric{Name: "learn.adapter_gain_items", Value: float64(rep.Adapter.Gain), Unit: "items", N: rep.Adapter.N})
			av := Fail
			switch {
			case rep.Adapter.N < o.MinN:
				av = Inconclusive
			case rep.Adapter.Pass:
				av = Pass
			}
			res.Decide("adapter gain beyond the adapter-off arm (paired sign test)", av, rep.Adapter.String())
		}
	}
	gain := countTrue(arms.Full) - countTrue(arms.LearnOff)
	res.Add(Metric{Name: "learn.gain_items", Value: float64(gain), Unit: "items", N: rep.N})
	if rep.Noise != nil {
		res.Add(Metric{Name: "learn.seed_flips", Value: float64(rep.Noise.Flips), Unit: "items", N: rep.Noise.N})
	}
	verdict := map[string]Verdict{"gain": Pass, "no gain": Fail, "inconclusive": Inconclusive}[rep.Verdict]
	res.Decide("learning gain beyond the learning-off control (paired sign test, seed noise)", verdict, strings.Join(rep.Reasons, "; "))
	res.Row(map[string]any{"verdict": rep.Verdict, "reasons": rep.Reasons, "n": rep.N})
	return res, nil
}
