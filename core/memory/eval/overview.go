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

// overview.go: the overview suite (R2 "ever-improving overview of the whole brain / a coding project"; formerly accept R2/curve and the diary part of
// endless-eval).
//
// Repository part: the real repository (its docs and the Go files of RepoDirs) is ingested as global documents in a fixed random order at 10 / 25 / 50 / 100 % of
// the files; the SAME questions (define, callers, deps, size, doc-of-title, term-doc; counting and directory questions, truth from go/ast, the import graph, the
// file tree and the markdown headings) are asked at every stage. Reported per stage: accuracy on all questions, on those answerable from the ingested files
// (coverage-controlled), on the "core" set answerable already at the first stage (dilution), per kind. Then two arms at the last stage: the orientation map
// (the mental map in front of the question) and the idle summaries.
//
// History part: a generated diary (a year of daily entries, planted patterns) lives in the user's endless stream; counting, aggregate and pattern questions
// with computed truth are asked after the idle summaries.
//
// Fabricated: question wording, the diary text. Truth is computed from the repository / the generator.

type overviewSuite struct{}

func (overviewSuite) Name() string { return "overview" }
func (overviewSuite) Doc() string {
	return "R2: counting / directory / structure questions on the real repository (growth curve) + diary history"
}
func (overviewSuite) NeedsModel() bool { return true }

// Thresholds: plan 11.1 / section 12 "P4b Caller AN" (live R2 after the structure layer): deps >= .5, size >= .8, doc-of-title >= .7, define >= .8, the core
// set does not dilute (10 % -> 100 % of the files: difference >= -.05), all answerable questions >= .55. The metrics are those of the last stage, base arm.
func (overviewSuite) Thresholds() []Threshold {
	const src = "plan 11.1/12 (P4b AN)"
	return []Threshold{
		{Metric: "overview.deps", Op: AtLeast, Bound: 0.5, MinN: 20, Source: src},
		{Metric: "overview.size", Op: AtLeast, Bound: 0.8, MinN: 20, Source: src},
		{Metric: "overview.doc-of-title", Op: AtLeast, Bound: 0.7, MinN: 20, Source: src},
		{Metric: "overview.define", Op: AtLeast, Bound: 0.8, MinN: 20, Source: src},
		{Metric: "overview.core_delta", Op: AtLeast, Bound: -0.05, MinN: 20, Source: src},
		{Metric: "overview.answerable", Op: AtLeast, Bound: 0.55, MinN: 100, Source: src},
	}
}

type repoFile struct{ rel, text string }

// repoFiles are the docs and Go files of the repository, sorted by path.
func repoFiles(r *Repo) []repoFile {
	var fs []repoFile
	for _, d := range r.Docs {
		fs = append(fs, repoFile{d.Rel, d.Text})
	}
	for _, g := range r.Go {
		b, err := os.ReadFile(filepath.Join(r.Root, g.Rel))
		if err == nil {
			fs = append(fs, repoFile{g.Rel, string(b)})
		}
	}
	sort.Slice(fs, func(i, j int) bool { return fs[i].rel < fs[j].rel })
	return fs
}

// RepoDirs are the directories of the repository (relative to RepoRoot) whose Go files the overview and tools suites read: the memory and the
// language model engine it serves.
var RepoDirs = []string{"core/memory", "core/modalities/llm"}

// RepoDocs are the markdown globs of the repository (relative to RepoRoot) every suite reads.
var RepoDocs = []string{"*.md", "core/memory/*.md", "core/memory/docs/*.md", "core/modalities/*/*.md", "tests/*.md"}

// loadRepo loads the repository material of the suites (the same document globs for all of them).
func loadRepo(root string, goDirs []string) (*Repo, error) {
	return LoadRepo(root, goDirs, RepoDocs)
}

// repoHash hashes the contents of the files and the questions: two runs with the same hash asked the same questions about the same material.
func repoHash(files []repoFile, qs []Q) string {
	parts := make([]string, 0, 2*len(files)+1)
	for _, f := range files {
		parts = append(parts, f.rel, HashOf(f.text))
	}
	b, _ := json.Marshal(qs)
	return HashOf(append(parts, string(b))...)
}

type overviewData struct {
	files []repoFile
	qs    []Q
	perm  []int
	diary *Diary
	dq    []DiaryQuestion
}

func (overviewSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	o := env.Opts
	r, err := loadRepo(env.path("."), RepoDirs)
	if err != nil {
		return Fixture{}, err
	}
	d := &overviewData{files: repoFiles(r)}
	if len(d.files) == 0 {
		return Fixture{}, skip("no repository material under --root %s", o.Root)
	}
	d.qs = OverviewQuestions(r, o.PerKind, o.Seed)
	d.perm = rand.New(rand.NewSource(o.Seed)).Perm(len(d.files)) // #nosec G404 -- seeded so that a run can be repeated, not security
	kinds := map[string]int{}
	for _, q := range d.qs {
		kinds[q.Kind]++
	}
	fx := Fixture{Items: len(d.qs), Data: d, Info: map[string]any{"files": len(d.files), "docs": len(r.Docs), "go": len(r.Go), "kinds": kinds}}
	parts := []string{repoHash(d.files, d.qs), fmt.Sprint(o.Seed, o.PerKind, o.Fractions)}
	if o.History {
		d.diary = GenerateDiary(o.Seed, 1)
		d.dq = HistoryQuestions(d.diary, o.DiaryPoints, o.DiaryMonths)
		b, _ := json.Marshal(d.dq)
		parts = append(parts, HashOf(string(b)), HashOf(strings.Join(d.diary.Turns(), "\n")))
		fx.Items += len(d.dq)
		fx.Info["history"] = len(d.dq)
	}
	fx.Hash = HashOf(parts...)
	return fx, nil
}

// answerable reports whether the files the truth of q lives in were ingested (callers/deps need the first file and one of the others).
func answerable(q Q, have map[string]bool) bool {
	if len(q.Need) == 0 {
		return true
	}
	switch q.Kind {
	case "callers":
		if !have[q.Need[0]] {
			return false
		}
		for _, n := range q.Need[1:] {
			if have[n] {
				return true
			}
		}
		return false
	case "deps":
		for _, n := range q.Need {
			if have[n] {
				return true
			}
		}
		return false
	}
	for _, n := range q.Need {
		if !have[n] {
			return false
		}
	}
	return true
}

func safeDiv(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}

func trunc(s string, n int) string {
	s = strings.ReplaceAll(s, "\n", " ")
	if len(s) > n {
		return s[:n]
	}
	return s
}

// askAnswer asks one question as user (ephemeral: leaves no trace) and returns the answer text and the turn result.
func askAnswer(ctx context.Context, e *brain.Endless, user, text string, maxNew int, groups []string) (string, brain.ChatResult, error) {
	r, err := e.Chat(ctx, user, text, brain.ChatOptions{MaxTokens: maxNew, Ephemeral: true, Groups: groups})
	return strings.TrimSpace(answerText(r.Answer)), r, err
}

// stageScore is the outcome of asking all questions once.
type stageScore struct {
	all, ans, core       agg
	byKindAns, byKindAll map[string]*agg
	ttft                 []float64
}

type agg struct{ s, n float64 }

func (a agg) mean() float64 { return safeDiv(a.s, a.n) }

func (overviewSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	d := fx.Data.(*overviewData)
	o := env.Opts
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("overview")
	res.Params = map[string]any{"seed": o.Seed, "perKind": o.PerKind, "fractions": o.Fractions, "maxNew": o.AnsNew, "mapWords": o.MapWords, "idle": o.IdleSummaries, "history": o.History}
	res.Note("%d files, %d questions %v", len(d.files), len(d.qs), fx.Info["kinds"])
	res.Print("%s\n", res.Notes[0])
	if err := overviewCurve(ctx, env, pipe, res, d); err != nil {
		return res, err
	}
	if o.History {
		if err := overviewHistory(ctx, env, pipe, res, d); err != nil {
			return res, err
		}
	}
	return res, nil
}

func overviewCurve(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, d *overviewData) error {
	o := env.Opts
	e, err := env.OpenBrain(pipe, env.FreshDir("overview"))
	if err != nil {
		return err
	}
	defer func() { _ = e.Close() }()
	have := map[string]bool{}
	var core []int // question indexes answerable at the first stage
	var coreFirst, coreLast float64
	var last *stageScore
	done := 0
	for si, frac := range o.Fractions {
		n := min(len(d.files), max(1, int(frac*float64(len(d.files)))))
		var docs []models.Document
		for ; done < n; done++ {
			f := d.files[d.perm[done]]
			have[f.rel] = true
			docs = append(docs, models.Document{ID: f.rel, Version: 1, Text: f.text, Meta: map[string]string{"title": f.rel}})
		}
		st, err := e.IngestGlobal(ctx, docs)
		if err != nil {
			return err
		}
		if si == 0 {
			for i, q := range d.qs {
				if answerable(q, have) {
					core = append(core, i)
				}
			}
		}
		res.Print("== stage %.0f%%: %d files, +%d tokens in %v; core set %d\n", frac*100, done, st.Tokens, st.Elapsed.Round(time.Millisecond), len(core))
		applyBasePolicy(e, env.Turn)
		sc, err := overviewAsk(ctx, env, e, res, "base", fmt.Sprintf("%.2f", frac), d.qs, have, core)
		if err != nil {
			return err
		}
		if si == 0 {
			coreFirst = sc.core.mean()
		}
		coreLast, last = sc.core.mean(), sc
		res.AddValue(fmt.Sprintf("overview.tokens@%.2f", frac), float64(st.Tokens), "tokens")
		res.AddValue(fmt.Sprintf("overview.answerable@%.2f", frac), sc.ans.mean(), "score")
	}
	if last == nil {
		return skip("no fractions given")
	}
	// the metrics of the thresholds: the last stage, base arm
	res.Add(Metric{Name: "overview.answerable", Value: last.ans.mean(), Unit: "score", N: int(last.ans.n)})
	res.Add(Metric{Name: "overview.all", Value: last.all.mean(), Unit: "score", N: int(last.all.n)})
	res.Add(Metric{Name: "overview.core", Value: coreLast, Unit: "score", N: int(last.core.n)})
	res.Add(Metric{Name: "overview.core_delta", Value: coreLast - coreFirst, Unit: "score", N: int(last.core.n)})
	for k, a := range last.byKindAns {
		res.Add(Metric{Name: "overview." + k, Value: a.mean(), Unit: "score", N: int(a.n)})
	}
	res.Add(Metric{Name: "overview.ttft_median_ms", Value: Median(last.ttft), Unit: "ms"})
	// arms at the last stage
	if o.MapWords > 0 {
		applyBasePolicy(e, env.Turn)
		e.Orientation = o.MapWords
		sc, err := overviewAsk(ctx, env, e, res, fmt.Sprintf("map%d", o.MapWords), "final", d.qs, have, core)
		if err != nil {
			return err
		}
		res.Add(Metric{Name: "overview.map.answerable", Value: sc.ans.mean(), Unit: "score", N: int(sc.ans.n)})
	}
	if o.IdleSummaries > 0 {
		t0 := time.Now()
		nw, err := e.Idle(ctx, true, o.IdleSummaries, 400)
		res.Print("idle: %d summaries in %v (err %v)\n", nw, time.Since(t0).Round(time.Second), err)
		res.AddValue("overview.idle_summaries", float64(nw), "summaries")
		applyBasePolicy(e, env.Turn)
		e.RecallSummaries = 3
		sc, err := overviewAsk(ctx, env, e, res, "sum3", "final", d.qs, have, core)
		if err != nil {
			return err
		}
		res.Add(Metric{Name: "overview.sum.answerable", Value: sc.ans.mean(), Unit: "score", N: int(sc.ans.n)})
	}
	return nil
}

// overviewAsk asks all questions under an arm and records per-kind and per-subset accuracy.
func overviewAsk(ctx context.Context, env *Env, e *brain.Endless, res *Result, arm, stage string, qs []Q, have map[string]bool, core []int) (*stageScore, error) {
	isCore := map[int]bool{}
	for _, i := range core {
		isCore[i] = true
	}
	sc := &stageScore{byKindAns: map[string]*agg{}, byKindAll: map[string]*agg{}}
	for i, q := range qs {
		a, r, err := askAnswer(ctx, e, "q", q.Text, env.Opts.AnsNew, nil)
		if err != nil {
			return nil, err
		}
		s := q.Score(a)
		avail := answerable(q, have)
		sc.all.s, sc.all.n = sc.all.s+s, sc.all.n+1
		if avail {
			sc.ans.s, sc.ans.n = sc.ans.s+s, sc.ans.n+1
		}
		if isCore[i] {
			sc.core.s, sc.core.n = sc.core.s+s, sc.core.n+1
		}
		if sc.byKindAll[q.Kind] == nil {
			sc.byKindAll[q.Kind], sc.byKindAns[q.Kind] = &agg{}, &agg{}
		}
		sc.byKindAll[q.Kind].s, sc.byKindAll[q.Kind].n = sc.byKindAll[q.Kind].s+s, sc.byKindAll[q.Kind].n+1
		if avail {
			sc.byKindAns[q.Kind].s, sc.byKindAns[q.Kind].n = sc.byKindAns[q.Kind].s+s, sc.byKindAns[q.Kind].n+1
		}
		sc.ttft = append(sc.ttft, ms(r.TTFT))
		res.Row(map[string]any{"stage": stage, "arm": arm, "qid": q.ID, "kind": q.Kind, "score": s, "answerable": avail, "core": isCore[i], "gold": q.Gold, "answer": trunc(a, 160), "ttft_ms": ms(r.TTFT)})
	}
	var kinds []string
	for k := range sc.byKindAns {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	t := Table{Title: "overview " + arm + " @ " + stage, Header: []string{"arm", "stage", "all", "answerable", "core"}}
	row := []string{arm, stage, fmt.Sprintf("%.2f (%.0f)", sc.all.mean(), sc.all.n), fmt.Sprintf("%.2f (%.0f)", sc.ans.mean(), sc.ans.n), fmt.Sprintf("%.2f (%.0f)", sc.core.mean(), sc.core.n)}
	for _, k := range kinds {
		t.Header = append(t.Header, k)
		row = append(row, fmt.Sprintf("%.2f (%.0f)", sc.byKindAns[k].mean(), sc.byKindAns[k].n))
	}
	t.Rows = [][]string{row}
	res.AddTable(t)
	return sc, nil
}

func overviewHistory(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, d *overviewData) error {
	o := env.Opts
	e, err := env.OpenBrain(pipe, env.FreshDir("overview-history"))
	if err != nil {
		return err
	}
	defer e.Close()
	var turns [][2]string
	for _, en := range d.diary.Entries {
		turns = append(turns, [2]string{en.Text, "Noted."})
	}
	t0 := time.Now()
	if err := e.AppendTurns("diary", turns); err != nil {
		return err
	}
	res.Print("diary: %d entries ingested in %v\n", len(turns), time.Since(t0).Round(time.Second))
	if o.DiaryIdle > 0 {
		e.IdleFactLines = true
		t0 = time.Now()
		n, err := e.Idle(ctx, false, o.DiaryIdle, 350)
		res.Print("idle time: %d summaries written in %v (err %v)\n", n, time.Since(t0).Round(time.Second), err)
	}
	if err := e.Activate("diary"); err != nil {
		return err
	}
	applyBasePolicy(e, env.Turn)
	by := map[string]*agg{}
	var all agg
	for _, q := range d.dq {
		res.Print("  truth %s: %s\n", q.ID, q.Truth)
		a, r, err := askAnswer(ctx, e, "diary", q.Text, o.AnsNew, nil)
		if err != nil {
			return err
		}
		s := DiaryScore(q, a)
		if by[q.Kind] == nil {
			by[q.Kind] = &agg{}
		}
		by[q.Kind].s, by[q.Kind].n = by[q.Kind].s+s, by[q.Kind].n+1
		all.s, all.n = all.s+s, all.n+1
		res.Row(map[string]any{"part": "history", "qid": q.ID, "kind": q.Kind, "score": s, "truth": q.Truth, "answer": trunc(a, 160), "ttft_ms": ms(r.TTFT)})
	}
	t := Table{Title: "overview history", Header: []string{"questions", "score"}}
	row := []string{fmt.Sprint(int(all.n)), fmt.Sprintf("%.2f", all.mean())}
	var kinds []string
	for k := range by {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	for _, k := range kinds {
		t.Header = append(t.Header, k)
		row = append(row, fmt.Sprintf("%.2f (%.0f)", by[k].mean(), by[k].n))
		res.Add(Metric{Name: "overview.history." + k, Value: by[k].mean(), Unit: "score", N: int(by[k].n)})
	}
	t.Rows = [][]string{row}
	res.AddTable(t)
	res.Add(Metric{Name: "overview.history", Value: all.mean(), Unit: "score", N: int(all.n)})
	return nil
}
