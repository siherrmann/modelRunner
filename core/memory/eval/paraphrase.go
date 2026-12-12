package eval

import (
	"context"
	"fmt"
	"regexp"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// paraphrase.go (W11): does the system state the facts of what it retrieves when asked for a summary "in your own words"? Every question asks for a multi-fact
// summary of one reference sheet; the truth is checkable (the six facts of the sheet are generated from a seed: class, maximum dose, half-life, renal
// threshold, interacting drug, protocol identifier). Per answer: how many of the six facts the answer states (harness-side check on the text, numbers by value).
// The anti-copy arm and its verbatim-copy measurement (copy.go) were removed in W31 (no paired gain, W11).

type paraphraseSuite struct{}

func (paraphraseSuite) Name() string { return "paraphrase" }
func (paraphraseSuite) Doc() string {
	return "W11: multi-fact summaries \"in your own words\" of reference sheets: facts stated, tokens/s"
}
func (paraphraseSuite) NeedsModel() bool { return true }

// Thresholds: the facts the answers state (the arms are compared with the paired test; the bar is low and only guards against an arm that loses the content).
func (paraphraseSuite) Thresholds() []Threshold {
	return []Threshold{{Metric: "paraphrase.asked.facts", Op: AtLeast, Bound: 0.7, MinN: 100, Source: "W11 (a summary of a sheet in the notes states most of its facts)"}}
}

type paraFact struct {
	Name string
	Alt  []string // alternatives of the value (any one counts); numbers are matched by value
	Num  bool
}

type paraQuestion struct {
	ID      string
	Variant string // asked: the question asks to rephrase; plain: it just asks what the monograph says
	Sheet   Sheet
	Text    string
	Facts   []paraFact
}

var paraVariants = []struct{ name, format string }{
	{"asked", "Explain in your own words what the monograph of %s says: its drug class, the maximum daily dose for adults, the elimination half-life, " +
		"the eGFR below which the dose has to be reduced, the drug it must not be combined with and its pharmacy protocol identifier. " +
		"Do not quote the monograph, rephrase it."},
	{"plain", "Summarize the monograph of %s: its drug class, the maximum daily dose for adults, the elimination half-life, " +
		"the eGFR below which the dose has to be reduced, the drug it must not be combined with and its pharmacy protocol identifier."},
}

type paraphraseData struct {
	sheets []Sheet
	qs     []paraQuestion
}

var (
	paraClassRE = regexp.MustCompile(`Class: ([^.\n]+)\.`)
	paraDoseRE  = regexp.MustCompile(`maximum daily dose of \w+ is (\d+) mg`)
	paraHalfRE  = regexp.MustCompile(`half-life of \w+ is (\d+) hours`)
	paraGFRRE   = regexp.MustCompile(`eGFR below (\d+) mL/min`)
	paraInterRE = regexp.MustCompile(`must not be combined with (\w+)`)
	paraCodeRE  = regexp.MustCompile(`identifier: (PX-\d+)`)
)

// paraFacts reads the six facts back out of a generated sheet (harness side: the truth of the world generator).
func paraFacts(text string) []paraFact {
	get := func(re *regexp.Regexp) string {
		if m := re.FindStringSubmatch(text); m != nil {
			return m[1]
		}
		return ""
	}
	var out []paraFact
	add := func(name, v string, num bool) {
		if v != "" {
			out = append(out, paraFact{Name: name, Alt: []string{v}, Num: num})
		}
	}
	if c := get(paraClassRE); c != "" {
		out = append(out, paraFact{Name: "class", Alt: []string{c, strings.ReplaceAll(c, " ", "-"), c + "s", strings.ReplaceAll(c, " ", "-") + "s"}})
	}
	add("dose", get(paraDoseRE), true)
	add("half-life", get(paraHalfRE), true)
	add("egfr", get(paraGFRRE), true)
	add("interaction", get(paraInterRE), false)
	add("code", get(paraCodeRE), false)
	return out
}

// states reports whether the answer states the fact.
func (f paraFact) states(answer string) bool {
	if f.Num {
		for _, m := range numRE.FindAllString(answer, -1) {
			for _, a := range f.Alt {
				if normNum(m) == normNum(a) {
					return true
				}
			}
		}
		return false
	}
	for _, a := range f.Alt {
		if hasWord(strings.ReplaceAll(strings.ToLower(answer), "*", ""), strings.ToLower(a)) {
			return true
		}
	}
	return false
}

func (paraphraseSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	o := env.Opts
	nS, nQ := max(o.ParaSheets, 8), max(o.ParaItems, 4)
	nQ = min(nQ, nS)
	d := &paraphraseData{sheets: MakeSheets(o.Seed+1100, nS)}
	for _, v := range paraVariants {
		for i := 0; i < nQ; i++ {
			s := d.sheets[(i*7)%len(d.sheets)]
			drug := strings.ToUpper(s.ID[:1]) + strings.TrimSuffix(s.ID[1:], ".txt")
			d.qs = append(d.qs, paraQuestion{ID: s.ID, Variant: v.name, Sheet: s, Text: fmt.Sprintf(v.format, drug), Facts: paraFacts(s.Text)})
		}
	}
	var ids []string
	for _, q := range d.qs {
		ids = append(ids, q.Variant+q.ID+q.Text)
	}
	return Fixture{Hash: HashOf(strings.Join(ids, "\n"), fmt.Sprint(len(d.sheets))), Items: len(d.qs), Data: d,
		Info: map[string]any{"sheets": len(d.sheets), "questions": len(d.qs), "facts": 6}}, nil
}

type paraRow struct {
	hit, n int
	ntok   int
	sec    float64
	ttft   float64
}

func (paraphraseSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	d := fx.Data.(*paraphraseData)
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("paraphrase")
	t := env.Turn
	res.Params = map[string]any{"seed": env.Opts.Seed, "questions": len(d.qs), "sheets": len(d.sheets), "maxNew": env.Opts.ParaNew, "speculative": t.Speculative}
	res.Print("%d questions on %d sheets; speculative %v\n", len(d.qs), len(d.sheets), t.Speculative)
	e, err := env.OpenBrain(pipe, env.FreshDir("paraphrase"))
	if err != nil {
		return res, err
	}
	defer e.Close()
	var docs []models.Document
	for _, s := range d.sheets {
		docs = append(docs, models.Document{ID: s.ID, Version: 1, Text: s.Text, Meta: map[string]string{"title": strings.TrimSuffix(s.ID, ".txt")}})
	}
	if _, err := e.IngestGlobal(ctx, docs); err != nil {
		return res, err
	}
	applyBasePolicy(e, env.Turn)
	tk := pipe.Tokenizer
	byVariant := map[string][]paraRow{}
	for qi, q := range d.qs {
		ans, r, err := askAnswer(ctx, e, "q", q.Text, env.Opts.ParaNew, nil)
		if err != nil {
			return res, err
		}
		at, _ := tk.Encode(ans, false, false)
		hit := 0
		var missing []string
		for _, f := range q.Facts {
			if f.states(ans) {
				hit++
			} else {
				missing = append(missing, f.Name)
			}
		}
		byVariant[q.Variant] = append(byVariant[q.Variant], paraRow{hit: hit, n: len(q.Facts), ntok: len(at), sec: r.Total.Seconds(), ttft: r.TTFT.Seconds()})
		rw := map[string]any{"variant": q.Variant, "id": q.ID, "facts": hit, "nfacts": len(q.Facts), "all": hit == len(q.Facts), "missing": strings.Join(missing, ","),
			"tokens": len(at), "total_s": r.Total.Seconds(), "ttft_ms": ms(r.TTFT), "answer": trunc(ans, 400)}
		res.Row(rw)
		if qi%12 < 2 {
			res.Print("  [%s] %s: facts %d/%d: %.140q\n", q.Variant, q.ID, hit, len(q.Facts), strings.ReplaceAll(ans, "\n", " "))
		}
	}
	for _, v := range paraVariants {
		paraSummary(res, v.name, byVariant[v.name])
	}
	return res, nil
}

// paraSummary records and prints the metrics of one question variant.
func paraSummary(res *Result, variant string, rows []paraRow) {
	n := len(rows)
	if n == 0 {
		return
	}
	pfx := "paraphrase." + variant + "."
	var factsHit, factsAll, allFacts, totTok int
	var totSec, ttfts float64
	for _, r := range rows {
		factsHit += r.hit
		factsAll += r.n
		if r.hit == r.n {
			allFacts++
		}
		totTok += r.ntok
		totSec += r.sec
		ttfts += r.ttft
	}
	res.AddRate(pfx+"facts", factsHit, factsAll)
	res.AddRate(pfx+"all_facts", allFacts, n)
	if totSec > 0 {
		res.AddValue(pfx+"tokens_per_s", float64(totTok)/totSec, "tokens/s")
	}
	res.AddValue(pfx+"seconds_per_answer", totSec/float64(n), "s")
	res.AddValue(pfx+"ttft_mean_ms", 1000*ttfts/float64(n), "ms")
	res.AddValue(pfx+"answer_tokens_mean", float64(totTok)/float64(n), "tokens")
	res.Print("[%s] facts %d/%d (%.3f), all six %d/%d, %.1f tokens/s, %.2f s per answer\n",
		variant, factsHit, factsAll, float64(factsHit)/float64(factsAll), allFacts, n, float64(totTok)/max(totSec, 1e-9), totSec/float64(n))
}
