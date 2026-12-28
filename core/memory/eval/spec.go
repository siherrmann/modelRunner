package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// spec.go: the spec suite (X, "speculative brain draft"; formerly accept X/spec). The SAME turns are decoded plainly (`off`) and with the brain draft
// (`brain`: gpuer/core/spec/draftindex over the stored streams of the user and the global scope + the prompt, verified by gpuer/core/spec/tree) on one memory (global
// documents + a user stream of real notes). Lossless means: the greedy answers of `brain` are byte-identical to `off`. Reported: acceptance rate (accepted /
// drafted tokens), tokens per verification round, decode tokens/s with and without the draft index and their ratio, the engine default for reference.
// Questions: real facts and "repeat the stored note word for word" requests on real paragraphs (quote turns are where drafting helps).

type specSuite struct{}

func (specSuite) Name() string { return "spec" }
func (specSuite) Doc() string {
	return "X: speculative brain draft: acceptance rate, tokens/s with and without the draft index, byte-identical to plain decoding"
}
func (specSuite) NeedsModel() bool { return true }

// Thresholds: the draft is lossless (all answers identical to plain decoding, baseline 12/12) and not slower than plain decoding.
func (specSuite) Thresholds() []Threshold {
	return []Threshold{
		{Metric: "spec.identical", Op: AtLeast, Bound: 1, MinN: 12, Source: "baseline X: 12/12 identical (plan 12)"},
		{Metric: "spec.speedup", Op: AtLeast, Bound: 1, MinN: 12, Source: "the draft must not slow decoding down"},
	}
}

// specMaterial is the real text the spec suite stores: fact paragraphs (they hold the asked sentences), filler chunks and the questions.
type specMaterial struct {
	qs     []Q
	facts  []Para
	filler []string
}

func loadSpecMaterial(env *Env) (*specMaterial, string, error) {
	o := env.Opts
	r, err := loadRepo(env.path("."), []string{"core/memory"})
	if err != nil {
		return nil, "", err
	}
	if len(r.Docs) == 0 {
		return nil, "", skip("no documents under --root %s", o.Root)
	}
	paras := Paragraphs(r.Docs, 12, 220)
	m := &specMaterial{qs: FactQuestions(paras, paras, 24, o.Seed)}
	asked := map[string]bool{}
	for _, q := range m.qs {
		asked[q.Meta["sentence"]] = true
	}
	for _, p := range paras {
		holds := false
		for _, s := range Sentences(p.Text) {
			if asked[s] {
				holds = true
			}
		}
		if holds {
			m.facts = append(m.facts, p)
		} else {
			m.filler = append(m.filler, p.Text)
		}
	}
	rng := rand.New(rand.NewSource(o.Seed + 7)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rng.Shuffle(len(m.filler), func(i, j int) { m.filler[i], m.filler[j] = m.filler[j], m.filler[i] })
	for _, f := range r.Go { // real Go source chunks (60 lines) as additional distinct filler
		b, err := os.ReadFile(filepath.Join(r.Root, f.Rel))
		if err != nil {
			continue
		}
		ls := strings.Split(string(b), "\n")
		for i, n := 0, 0; i < len(ls) && n < 4; i, n = i+60, n+1 {
			m.filler = append(m.filler, "// "+f.Rel+"\n"+strings.Join(ls[i:min(i+60, len(ls))], "\n"))
		}
	}
	b, _ := json.Marshal(m.qs)
	return m, HashOf(string(b), fmt.Sprint(len(m.facts), len(m.filler)), fmt.Sprint(o.Seed)), nil
}

// items returns real text chunks of a ~target-token corpus: all fact paragraphs among filler chunks, in a seeded order.
func (m *specMaterial) items(pipe *llm.ModelRunner, target int, seed int64) []string {
	tokCount := func(s string) int {
		t, err := pipe.Tokenizer.Encode(s, false, true)
		if err != nil {
			return len(s) / 4
		}
		return len(t)
	}
	var items []string
	tok := 0
	for _, f := range m.facts {
		items = append(items, f.Text)
		tok += tokCount(f.Text) + 12
	}
	for _, s := range m.filler {
		if tok >= target {
			break
		}
		items = append(items, s)
		tok += tokCount(s) + 12
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rng.Shuffle(len(items), func(i, j int) { items[i], items[j] = items[j], items[i] })
	return items
}

func (specSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	m, hash, err := loadSpecMaterial(env)
	if err != nil {
		return Fixture{}, err
	}
	return Fixture{Hash: hash, Items: len(m.qs), Data: m, Info: map[string]any{"questions": len(m.qs), "factParagraphs": len(m.facts), "filler": len(m.filler)}}, nil
}

func (specSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	m := fx.Data.(*specMaterial)
	o := env.Opts
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("spec")
	res.Params = map[string]any{"seed": o.Seed, "maxNew": 120, "draftTokens": 8}
	e, err := env.OpenBrain(pipe, env.FreshDir("spec"))
	if err != nil {
		return res, err
	}
	defer e.Close()
	items := m.items(pipe, 60000, o.Seed)
	var docs []models.Document
	for i := 0; i < len(items); i += 25 {
		id := fmt.Sprintf("notes-%03d", i/25)
		docs = append(docs, models.Document{ID: id, Version: 1, Text: strings.Join(items[i:min(i+25, len(items))], "\n\n"), Meta: map[string]string{"title": id}})
	}
	if _, err := e.IngestGlobal(ctx, docs); err != nil {
		return res, err
	}
	var turns [][2]string
	for i, s := range m.items(pipe, 12000, o.Seed) {
		turns = append(turns, [2]string{fmt.Sprintf("Note %d for later: %s", i+1, s), "Noted."})
	}
	if err := e.AppendTurns("u1", turns); err != nil {
		return res, err
	}
	if err := e.EnableDrafting(); err != nil {
		return res, err
	}
	qs := append([]Q(nil), m.qs[:min(6, len(m.qs))]...)
	for i, p := range m.facts {
		if i >= 6 {
			break
		}
		w := strings.Fields(p.Text)
		if len(w) > 8 {
			qs = append(qs, Q{ID: fmt.Sprintf("quote-%d", i), Kind: "quote", Text: "Repeat the stored note that begins with \"" + strings.Join(w[:6], " ") + "\" word for word.", Mode: "any", Gold: []string{strings.Join(w[6:9], " ")}})
		}
	}
	type armStat struct {
		answers                        []string
		dec, rounds, drafted, accepted int
		tps                            []float64
	}
	arms := map[string]*armStat{}
	for _, name := range []string{"default", "off", "brain"} {
		e.Speculative, e.DraftTokens = nil, 0
		if name != "default" {
			e.Speculative = []string{name}
		}
		if name == "brain" {
			e.DraftTokens = 8
		}
		a := &armStat{}
		arms[name] = a
		for _, q := range qs {
			e.LastStats = llm.BatchedStats{}
			ans, r, err := askAnswer(ctx, e, "u1", q.Text, 120, nil)
			if err != nil {
				return res, err
			}
			a.answers = append(a.answers, ans)
			a.dec += e.LastStats.DecodeTokens
			a.rounds += e.LastStats.SpecRounds
			a.drafted += e.LastStats.SpecDrafted
			a.accepted += e.LastStats.SpecAccepted
			a.tps = append(a.tps, e.LastStats.DecodeTokPerSec())
			res.Row(map[string]any{"strategy": name, "qid": q.ID, "answer": trunc(ans, 200), "decode_tokens": e.LastStats.DecodeTokens, "spec_rounds": e.LastStats.SpecRounds,
				"drafted": e.LastStats.SpecDrafted, "accepted": e.LastStats.SpecAccepted, "decode_tok_s": e.LastStats.DecodeTokPerSec(), "ttft_ms": ms(r.TTFT)})
		}
		res.Print("== spec %s: decode tokens %d, rounds %d, drafted %d, accepted %d, median %.1f tok/s\n", name, a.dec, a.rounds, a.drafted, a.accepted, Median(a.tps))
	}
	ident := 0
	for i := range qs {
		if arms["brain"].answers[i] == arms["off"].answers[i] {
			ident++
		}
	}
	b, off := arms["brain"], arms["off"]
	res.AddRate("spec.identical", ident, len(qs))
	if b.drafted > 0 {
		res.AddRate("spec.acceptance_rate", b.accepted, b.drafted)
	}
	if b.rounds > 0 {
		res.AddValue("spec.tokens_per_round", float64(b.dec)/float64(b.rounds), "tokens")
	}
	tpsOff, tpsBrain := Median(off.tps), Median(b.tps)
	res.AddValue("spec.tok_s_off", tpsOff, "tokens/s")
	res.AddValue("spec.tok_s_brain", tpsBrain, "tokens/s")
	res.AddValue("spec.tok_s_default", Median(arms["default"].tps), "tokens/s")
	if tpsOff > 0 {
		res.Add(Metric{Name: "spec.speedup", Value: tpsBrain / tpsOff, Unit: "x", N: len(qs)})
	}
	res.AddTable(Table{Title: "spec", Header: []string{"strategy", "decode tokens", "rounds", "drafted", "accepted", "median tok/s"}, Rows: [][]string{
		{"off", fmt.Sprint(off.dec), fmt.Sprint(off.rounds), fmt.Sprint(off.drafted), fmt.Sprint(off.accepted), fmt.Sprintf("%.1f", tpsOff)},
		{"brain", fmt.Sprint(b.dec), fmt.Sprint(b.rounds), fmt.Sprint(b.drafted), fmt.Sprint(b.accepted), fmt.Sprintf("%.1f", tpsBrain)}}})
	return res, nil
}
