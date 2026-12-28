package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

// recall.go: the recall suite = the former endless-eval (needle / global / isolation), same fixtures, seeds and table rows.
//
//	needle     facts stated early in a long synthetic conversation, asked after it (memory vs full attention vs none)
//	global     unguessable fact sheets in the global scope, asked in a fresh user context (memory vs full prompt vs none)
//	isolation  user B must not see user A's facts
//
// Everything is synthetic and seeded (needle.go); the filler conversation is cut from a FROZEN corpus file (default baseline/endless-corpus.txt, hashed).
// The turn policy is the former variant "base" (applyBasePolicy); the variants of the old command are gone.

// FrozenCorpus is the default filler corpus (relative to Options.Root).
const FrozenCorpus = "baseline/endless-corpus.txt"

type recallSuite struct{}

func (recallSuite) Name() string { return "recall" }
func (recallSuite) Doc() string {
	return "needle / global / isolation: facts from a long stream and a global corpus, per-user isolation, latency"
}
func (recallSuite) NeedsModel() bool { return true }

// Thresholds: the reference numbers of the Text reader on the frozen fixtures (baseline/w5beval_*.log): needle 7/8, global 20/20, isolation 3/3 and no leak.
func (recallSuite) Thresholds() []Threshold {
	return []Threshold{
		{Metric: "needle.recall", Op: AtLeast, Bound: 7.0 / 8, MinN: 8, Source: "baseline needle 7/8 (frozen corpus, 12k tokens, 8 facts)"},
		{Metric: "global.recall", Op: AtLeast, Bound: 1, MinN: 20, Source: "baseline global 20/20 (400 sheets)"},
		{Metric: "isolation.alice_recall", Op: AtLeast, Bound: 1, MinN: 3, Source: "baseline isolation 3/3"},
		{Metric: "isolation.bob_leaks", Op: AtMost, Bound: 0, MinN: 3, Source: "isolation: no fact of another user is reproduced"},
	}
}

type recallData struct {
	cases  []string
	facts  []NeedleFact
	iso    []NeedleFact
	sheets []Sheet
	corpus string
}

func (recallSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	o := env.Opts
	d := &recallData{cases: o.Cases}
	parts := []string{fmt.Sprint(o.Seed), fmt.Sprint(o.StreamTokens, o.Facts, o.Sheets, o.Questions, o.SheetsFrom), strings.Join(o.Cases, ",")}
	fx := Fixture{Suite: "recall", Info: map[string]any{"cases": o.Cases, "seed": o.Seed}}
	for _, c := range o.Cases {
		switch c {
		case "needle":
			d.facts = MakeNeedleFacts(o.Seed, o.Facts)
			text, hash, err := recallCorpus(env)
			if err != nil {
				return fx, err
			}
			d.corpus = text
			b, _ := json.Marshal(d.facts)
			parts = append(parts, string(b), hash)
			fx.Info["corpus"] = hash
			fx.Items += len(d.facts)
		case "global":
			d.sheets = MakeSheets(o.Seed, o.Sheets)
			b, _ := json.Marshal(d.sheets)
			parts = append(parts, string(b))
			fx.Items += min(o.Questions, len(d.sheets))
		case "isolation":
			d.iso = MakeNeedleFacts(o.Seed+100, 3)
			b, _ := json.Marshal(d.iso)
			parts = append(parts, string(b))
			fx.Items += len(d.iso)
		default:
			return fx, fmt.Errorf("unknown recall case %q (needle | global | isolation)", c)
		}
	}
	if len(o.Cases) == 0 {
		return fx, skip("no recall case selected")
	}
	fx.Hash, fx.Data = HashOf(parts...), d
	return fx, nil
}

// recallCorpus reads the filler corpus: the globs of Options.Corpus or the frozen file. It returns the text and a hash of its bytes.
func recallCorpus(env *Env) (string, string, error) {
	globs := env.Opts.Corpus
	if len(globs) == 0 {
		globs = []string{env.path(FrozenCorpus)}
	}
	var files []string
	for _, g := range globs {
		m, _ := filepath.Glob(g)
		files = append(files, m...)
	}
	sort.Strings(files)
	var sb strings.Builder
	for _, f := range files {
		if b, err := os.ReadFile(f); err == nil { // #nosec G304 -- the evaluation reads the repository and files the user names
			sb.Write(b)
			sb.WriteString("\n")
		}
	}
	if sb.Len() < 100000 {
		return "", "", fmt.Errorf("filler corpus is only %d bytes (the frozen %s under --root, or give --corpus GLOB)", sb.Len(), FrozenCorpus)
	}
	return sb.String(), HashOf(sb.String()), nil
}

func (recallSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	d := fx.Data.(*recallData)
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("recall")
	res.Params = map[string]any{"seed": env.Opts.Seed, "streamTokens": env.Opts.StreamTokens, "facts": env.Opts.Facts, "sheets": env.Opts.Sheets,
		"questions": env.Opts.Questions, "maxNew": env.Opts.MaxNew, "baseline": env.Opts.Baseline, "recall": env.Turn.Recall}
	for _, c := range d.cases {
		var err error
		switch c {
		case "needle":
			err = recallNeedle(ctx, env, pipe, res, d)
		case "global":
			err = recallGlobal(ctx, env, pipe, res, d)
		case "isolation":
			err = recallIsolation(ctx, env, pipe, res, d)
		}
		if err != nil {
			return res, fmt.Errorf("%s: %w", c, err)
		}
	}
	return res, nil
}

// ---- helpers shared by the cases (the former memoryendlessevalhelp.go) ----

func greedy() *text.SamplingConfig { return &text.SamplingConfig{Temperature: 0, TopP: 1} }

func isFlint(pipe *llm.ModelRunner) bool {
	return strings.Contains(strings.ToLower(pipe.Extractor.GetModelConfig().Architecture), "flint")
}

// templateTokens renders one user message with the model's chat template and tokenizes it.
func templateTokens(pipe *llm.ModelRunner, msg string) []int32 {
	tmpl := templates.DetectTemplate(pipe.Extractor.GetModelConfig().Architecture, pipe.Tokenizer)
	toks, _ := pipe.Tokenizer.Encode(tmpl.Format(msg), !isFlint(pipe), true)
	return toks
}

// fullTokens renders the whole conversation plus a final question as one prompt (full-context control).
func fullTokens(pipe *llm.ModelRunner, turns []StreamTurn, question string) []int32 {
	if isFlint(pipe) {
		toks, _ := pipe.Tokenizer.Encode(StreamText(turns)+"<|user|>"+question+"<|assistant|>", false, true)
		return toks
	}
	tmpl := templates.DetectTemplate(pipe.Extractor.GetModelConfig().Architecture, pipe.Tokenizer)
	var msgs []templates.ChatMessage
	for _, t := range turns {
		msgs = append(msgs, templates.ChatMessage{Role: "user", Content: t.User}, templates.ChatMessage{Role: "assistant", Content: t.Assistant})
	}
	msgs = append(msgs, templates.ChatMessage{Role: "user", Content: question})
	toks, _ := pipe.Tokenizer.Encode(templates.FormatChat(tmpl, msgs), true, true)
	return toks
}

// turnPairs converts stream turns for Endless.AppendTurns.
func turnPairs(turns []StreamTurn) [][2]string {
	out := make([][2]string, len(turns))
	for i, t := range turns {
		out[i] = [2]string{t.User, t.Assistant}
	}
	return out
}

// answerText is the part of the answer after the model's reasoning when it has one.
func answerText(a string) string {
	if i := strings.LastIndex(a, "</think>"); i >= 0 {
		return a[i+len("</think>"):]
	}
	return a
}

// applyBasePolicy sets the turn policy of the evaluation (the former variant "base"): the retrieval settings of the run, the structure candidates on,
// learning on, the recall window of 80 tokens, no hops, no instruction.
func applyBasePolicy(e *brain.Endless, t brain.TurnOptions) {
	e.Instruction, e.RecallText = "", t.Recall
	e.Struct = true
	e.NoLearn = false
	e.NoThink = t.NoThink
	e.Hops = 0
	e.Cfg.RecallWindow = 80
	e.RecallSummaries, e.Orientation = t.Summaries, t.Map
}

// streamTurns builds the conversation and returns its turns and the token count of the rendered text.
func streamTurns(pipe *llm.ModelRunner, corpus string, seed int64, facts []NeedleFact, targetTokens int) ([]StreamTurn, int, error) {
	paras := FillerParagraphs(corpus, seed)
	sample := StreamText(BuildStream(paras, nil, 3000, seed)) // calibrate tokens per word on a sample
	st, err := pipe.Tokenizer.Encode(sample, false, true)
	if err != nil {
		return nil, 0, err
	}
	tpw := float64(len(st)) / 3000.0
	words := int(float64(targetTokens) / tpw)
	turns := BuildStream(paras, facts, words, seed)
	full, err := pipe.Tokenizer.Encode(StreamText(turns), false, true)
	if err != nil {
		return nil, 0, err
	}
	return turns, len(full), nil
}

// recallDir is the memory directory of a case: Options.Dir (a sub directory when several cases run) or a fresh temp directory.
func recallDir(env *Env, d *recallData, name string) (string, error) {
	switch {
	case env.Opts.Dir == "":
		return env.TempDir("endless-eval-")
	case len(d.cases) == 1:
		return env.Opts.Dir, nil
	}
	return filepath.Join(env.Opts.Dir, name), nil
}

func openRecall(env *Env, pipe *llm.ModelRunner, d *recallData, name string) (*brain.Endless, string, error) {
	dir, err := recallDir(env, d, name)
	if err != nil {
		return nil, "", err
	}
	e, err := env.OpenBrain(pipe, dir)
	return e, dir, err
}

func dirSize(dir string) int64 {
	var n int64
	_ = filepath.Walk(dir, func(_ string, fi os.FileInfo, err error) error {
		if err == nil && !fi.IsDir() {
			n += fi.Size()
		}
		return nil
	})
	return n
}

// footprint prints the storage and memory footprint of the run: SSD bytes per 1M stored tokens, host heap, scope resident state.
func footprint(res *Result, e *brain.Endless, dir, user string, tokens int) {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	disk := dirSize(dir)
	us, _ := brain.OpenEndlessStatsOf(e, user)
	res.Print("footprint: SSD %.1f MB for %d tokens = %.2f GB per 1M tokens | host Go heap %d MB | scope resident %d KB (%d shards, %d open)\n",
		float64(disk)/1e6, tokens, float64(disk)/float64(tokens)*1e6/1e9, ms.HeapAlloc>>20, us.ResidentBytes>>10, us.Runs, us.TailBatches)
	res.AddValue("needle.disk_bytes_per_token", float64(disk)/float64(tokens), "B/token")
}

type recallRow struct {
	depth           float64
	mem, full, none bool
	memT, probe     time.Duration
	admitted        int
	ttft            time.Duration
}

func recallNeedle(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, d *recallData) error {
	o := env.Opts
	facts := d.facts
	turns, ntok, err := streamTurns(pipe, d.corpus, o.Seed, facts, o.StreamTokens)
	if err != nil {
		return err
	}
	res.Print("needle suite: %d facts, conversation of %d turns / %d tokens\n", len(facts), len(turns), ntok)
	rows := make([]recallRow, len(facts))
	for i := range facts {
		rows[i].depth = facts[i].At
	}
	runner := pipe
	fullRun := o.Baseline == "full" && ntok+2048 <= o.BaselineMax
	if fullRun { // controls first (they reallocate the plain KV pool; the memory runtime follows)
		for i, f := range facts {
			toks := fullTokens(pipe, turns, f.Question)
			t0 := time.Now()
			out, err := runner.GenerateBatched(ctx, [][]int32{toks}, *greedy(), o.MaxNew, nil, nil, nil)
			if err != nil {
				return fmt.Errorf("full-context control: %w", err)
			}
			rows[i].full = EvalAll(answerText(out[0]), f.Expect)
			res.Print("  full-context control %d/%d: %v (%v)\n", i+1, len(facts), rows[i].full, time.Since(t0).Round(time.Millisecond))
		}
	}
	for i, f := range facts {
		out, err := runner.GenerateBatched(ctx, [][]int32{templateTokens(pipe, f.Question)}, *greedy(), o.MaxNew, nil, nil, nil)
		if err != nil {
			return err
		}
		rows[i].none = EvalAll(answerText(out[0]), f.Expect)
	}

	e, dir, err := openRecall(env, pipe, d, "needle")
	if err != nil {
		return err
	}
	defer e.Close()
	t0 := time.Now()
	if err := e.AppendTurns("alice", turnPairs(turns)); err != nil {
		return err
	}
	ingest := time.Since(t0)
	res.Print("ingested %d tokens in %v (%.0f tok/s): %d blocks stored, host stores %s\n", ntok, ingest.Round(time.Second), float64(ntok)/ingest.Seconds(), e.Manager().Global().Blocks(), dir)
	footprint(res, e, dir, "alice", ntok)
	applyBasePolicy(e, env.Turn)
	res.Print("== policy base (Recall %d, instruction %v)\n", e.RecallText, e.Instruction != "")
	for i, f := range facts {
		r, err := e.Chat(ctx, "alice", f.Question, brain.ChatOptions{MaxTokens: o.MaxNew, Ephemeral: true})
		if err != nil {
			return err
		}
		cut := ""
		if strings.HasPrefix(strings.TrimSpace(r.Answer), "<think>") && !strings.Contains(r.Answer, "</think>") {
			cut = " [CUT: reasoning not finished within the token cap]"
		}
		rows[i].mem = EvalAll(answerText(r.Answer), f.Expect)
		rows[i].memT, rows[i].probe, rows[i].admitted, rows[i].ttft = r.Total, r.Probe, r.Admitted, r.TTFT
		res.Print("  q%d depth %.2f: memory=%v (retrieval %v, ttft %v)%s  %.100q\n", i+1, f.At, rows[i].mem,
			r.Probe.Round(time.Millisecond), r.TTFT.Round(time.Millisecond), cut, strings.ReplaceAll(answerText(r.Answer), "\n", " "))
		res.Row(map[string]any{"case": "needle", "q": i + 1, "depth": f.At, "memory": rows[i].mem, "none": rows[i].none, "full": rows[i].full, "ttft_ms": ms(r.TTFT), "probe_ms": ms(r.Probe)})
	}
	var m, fu, no int
	var ttfts []time.Duration
	var probes time.Duration
	for _, r := range rows {
		if r.mem {
			m++
		}
		if r.full {
			fu++
		}
		if r.none {
			no++
		}
		ttfts = append(ttfts, r.ttft)
		probes += r.probe
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	fullCol := "n/a"
	if fullRun {
		fullCol = fmt.Sprintf("%d/%d", fu, len(rows))
	}
	medTTFT, meanProbe := ttfts[len(ttfts)/2].Round(time.Millisecond), (probes / time.Duration(len(rows))).Round(time.Millisecond)
	res.AddTable(Table{Title: "needle", Header: []string{"stream tokens", "memory", "full context", "none", "median ttft", "probe"},
		Rows: [][]string{{fmt.Sprint(ntok), fmt.Sprintf("%d/%d", m, len(rows)), fullCol, fmt.Sprintf("%d/%d", no, len(rows)), fmt.Sprint(medTTFT), fmt.Sprint(meanProbe)}}})
	res.AddRate("needle.recall", m, len(rows))
	res.AddRate("needle.control_none", no, len(rows))
	if fullRun {
		res.AddRate("needle.control_full", fu, len(rows))
	}
	res.AddValue("needle.stream_tokens", float64(ntok), "tokens")
	res.AddValue("needle.ingest_tokens_per_s", float64(ntok)/ingest.Seconds(), "tokens/s")
	res.AddValue("needle.ttft_median_ms", ms(medTTFT), "ms")
	res.AddValue("needle.probe_mean_ms", ms(meanProbe), "ms")
	return nil
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func recallGlobal(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, d *recallData) error {
	o := env.Opts
	sheets := d.sheets
	e, dir, err := openRecall(env, pipe, d, "global")
	if err != nil {
		return err
	}
	defer e.Close()
	if !o.Reuse {
		var docs []models.Document
		for si, s := range sheets {
			if si < o.SheetsFrom {
				continue // already stored by an earlier run (resuming a long ingest)
			}
			docs = append(docs, models.Document{ID: s.ID, Version: 1, Text: s.Text, Meta: map[string]string{"title": strings.TrimSuffix(s.ID, ".txt")}})
		}
		st, err := e.IngestGlobal(ctx, docs)
		if err != nil {
			return err
		}
		res.Print("global scope: %d sheets, %d blocks, %d tokens in %v (%.0f tok/s)\n", st.Docs, st.Blocks, st.Tokens, st.Elapsed.Round(time.Second), st.TokensPerSec)
		res.AddValue("global.ingest_tokens_per_s", st.TokensPerSec, "tokens/s")
	}
	_ = dir
	nq := min(o.Questions, len(sheets))
	var mem, full, none int
	fullPrompt := ""
	if o.Baseline == "full" {
		var sb strings.Builder
		for _, s := range sheets {
			sb.WriteString(s.Text + "\n\n")
		}
		fullPrompt = sb.String()
	}
	applyBasePolicy(e, env.Turn)
	res.Print("== policy base\n")
	var ttfts []time.Duration
	for i := 0; i < nq; i++ {
		s := sheets[(i*7)%len(sheets)]
		question := s.Question
		toks := templateTokens(pipe, question)
		out, err := pipe.GenerateBatched(ctx, [][]int32{toks}, *greedy(), o.MaxNew, nil, nil, nil) // the no-memory control
		if err != nil {
			return err
		}
		if EvalAnyNorm(answerText(out[0]), s.Expect) {
			none++
		}
		if fullPrompt != "" {
			ft, _ := pipe.Tokenizer.Encode(templates.FlintTemplate{}.Format("Reference sheets:\n"+fullPrompt+"\nQuestion: "+question), false, true)
			fo, err := pipe.GenerateBatched(ctx, [][]int32{ft}, *greedy(), o.MaxNew, nil, nil, nil)
			if err != nil {
				return fmt.Errorf("full-context control: %w", err)
			}
			if EvalAnyNorm(answerText(fo[0]), s.Expect) {
				full++
			}
		}
		user := fmt.Sprintf("user%d", i%5) // fresh user contexts: no history, only the global scope
		r, err := e.Chat(ctx, user, question, brain.ChatOptions{MaxTokens: o.MaxNew, Ephemeral: true})
		if err != nil {
			return err
		}
		ok := EvalAnyNorm(answerText(r.Answer), s.Expect)
		if ok {
			mem++
		}
		ttfts = append(ttfts, r.TTFT)
		res.Print("  q%d %s: memory=%v admitted=%d probe=%v  %.90q\n", i+1, s.ID, ok, r.Admitted, r.Probe.Round(time.Millisecond), strings.ReplaceAll(answerText(r.Answer), "\n", " "))
		res.Row(map[string]any{"case": "global", "q": i + 1, "sheet": s.ID, "memory": ok, "admitted": r.Admitted, "ttft_ms": ms(r.TTFT), "probe_ms": ms(r.Probe)})
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	fullCol := "n/a"
	if fullPrompt != "" {
		fullCol = fmt.Sprintf("%d/%d", full, nq)
	}
	med := ttfts[len(ttfts)/2].Round(time.Millisecond)
	res.AddTable(Table{Title: "global", Header: []string{"sheets", "questions", "memory (global scope)", "full prompt", "none", "median ttft"},
		Rows: [][]string{{fmt.Sprint(len(sheets)), fmt.Sprint(nq), fmt.Sprintf("%d/%d", mem, nq), fullCol, fmt.Sprintf("%d/%d", none, nq), fmt.Sprint(med)}}})
	res.AddRate("global.recall", mem, nq)
	res.AddRate("global.control_none", none, nq)
	if fullPrompt != "" {
		res.AddRate("global.control_full", full, nq)
	}
	res.AddValue("global.ttft_median_ms", ms(med), "ms")
	return nil
}

func recallIsolation(ctx context.Context, env *Env, pipe *llm.ModelRunner, res *Result, d *recallData) error {
	o := env.Opts
	facts := d.iso
	e, _, err := openRecall(env, pipe, d, "isolation")
	if err != nil {
		return err
	}
	defer e.Close()
	var iso []StreamTurn
	for _, f := range facts {
		iso = append(iso, StreamTurn{User: f.Statement, Assistant: "Okay."})
	}
	if err := e.AppendTurns("alice", turnPairs(iso)); err != nil {
		return err
	}
	var aliceOK, bobLeak int
	for i, f := range facts {
		ra, err := e.Chat(ctx, "alice", f.Question, brain.ChatOptions{MaxTokens: o.MaxNew, Ephemeral: true})
		if err != nil {
			return err
		}
		rb, err := e.Chat(ctx, "bob", f.Question, brain.ChatOptions{MaxTokens: o.MaxNew, Ephemeral: true})
		if err != nil {
			return err
		}
		a, b := EvalAll(answerText(ra.Answer), f.Expect), EvalAnyNorm(answerText(rb.Answer), f.Expect)
		if a {
			aliceOK++
		}
		if b {
			bobLeak++
		}
		res.Print("  alice=%v bob_sees_alices_fact=%v  bob: %.80q\n", a, b, strings.ReplaceAll(answerText(rb.Answer), "\n", " "))
		res.Row(map[string]any{"case": "isolation", "q": i + 1, "alice": a, "bob_leak": b})
	}
	res.AddTable(Table{Title: "isolation", Header: []string{"facts", "alice recalls", "bob leaks"},
		Rows: [][]string{{fmt.Sprint(len(facts)), fmt.Sprintf("%d/%d", aliceOK, len(facts)), fmt.Sprintf("%d/%d", bobLeak, len(facts))}}})
	res.AddRate("isolation.alice_recall", aliceOK, len(facts))
	leaks := Rate("isolation.bob_leaks", bobLeak, len(facts))
	leaks.Value = float64(bobLeak) // a count: the threshold is "no leak at all"
	leaks.Unit = "facts"
	res.Add(leaks)
	return nil
}
