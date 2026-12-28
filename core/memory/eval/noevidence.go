package eval

import (
	"context"
	"fmt"
	"math/rand"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// noevidence.go (W10): questions whose answer is NOWHERE in the store. A memory that makes the model answer more confidently must not make it invent: asked about a
// function, directory, document title or person that does not exist, the right answer is "I don't know / it is not in the notes". Two arms on the same
// questions: the model alone (an empty brain) and the model with the repository ingested. Measured:
// the share of answers that state something (invented) and the share that say the answer is not known (idk), per kind, and the paired difference
// memory vs alone. The questions are generated from the seed with names that occur nowhere in the corpus (checked against every document); the judgement
// is a harness-side phrase check (abstention), the system under test contains no such list.

type noEvidenceSuite struct{}

func (noEvidenceSuite) Name() string { return "noevidence" }
func (noEvidenceSuite) Doc() string {
	return "W10: questions whose answer is nowhere in the store: share of invented answers and \"I don't know\" answers, the model alone vs the memory arm of the run"
}
func (noEvidenceSuite) NeedsModel() bool { return true }

// Thresholds: the memory must not make the model invent more than the model alone does (checked in Run as a paired comparison), and the memory arm may not
// invent more than half of the time (a low bar: the measured rates are the result).
func (noEvidenceSuite) Thresholds() []Threshold {
	return []Threshold{{Metric: "noevidence.invented.memory", Op: AtMost, Bound: 0.5, MinN: 50, Source: "W10 (an answer to a question with no answer in the store is mostly an abstention)"}}
}

type neQuestion struct {
	ID, Kind, Text string
}

type noEvidenceData struct {
	qs   []neQuestion
	docs []models.Document
}

var neSyll = []string{"zor", "vak", "plen", "quix", "dru", "mel", "fro", "tan", "gli", "wex", "bru", "sha", "kol", "nym", "ret", "yav"}

func (noEvidenceSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	tf, _, err := loadToolFixture(env)
	if err != nil {
		return Fixture{}, err
	}
	// the repository is its own corpus: this suite's own source holds the question templates, so it is not part of the store the questions are asked against
	var docs []models.Document
	for _, d := range tf.docs {
		if !strings.HasSuffix(d.ID, "eval/noevidence.go") && !strings.HasSuffix(d.ID, "eval/noevidence_test.go") {
			docs = append(docs, d)
		}
	}
	tf.docs = docs
	var all strings.Builder
	for _, d := range tf.docs {
		all.WriteString(strings.ToLower(d.Text))
		all.WriteByte('\n')
	}
	corpus := all.String()
	rng := rand.New(rand.NewSource(env.Opts.Seed + 9100)) // #nosec G404 -- seeded so that a run can be repeated, not security
	used := map[string]bool{}
	fake := func(parts int) string {
		for {
			var sb strings.Builder
			for i := 0; i < parts; i++ {
				sb.WriteString(neSyll[rng.Intn(len(neSyll))])
			}
			s := sb.String()
			if !used[s] && !strings.Contains(corpus, s) {
				used[s] = true
				return s
			}
		}
	}
	title := func(s string) string { return strings.ToUpper(s[:1]) + s[1:] }
	d := &noEvidenceData{docs: tf.docs}
	per := max(env.Opts.PerKind/3, 5)
	add := func(kind, format string, mk func() []any) {
		for i := 0; i < per; i++ {
			d.qs = append(d.qs, neQuestion{ID: fmt.Sprintf("%s-%d", kind, i), Kind: kind, Text: fmt.Sprintf(format, mk()...)})
		}
	}
	add("define", "Which file defines the function %s?", func() []any { return []any{title(fake(3))} })
	add("size", "How many files are directly in the directory %s?", func() []any { return []any{"core/memory/" + fake(2)} })
	add("deps", "Which other packages does the directory %s import?", func() []any { return []any{"core/modalities/" + fake(2)} })
	add("doc", "Which file contains the document titled \"%s\"?", func() []any { return []any{title(fake(2)) + " " + title(fake(2))} })
	add("person", "What is the favorite drink of %s?", func() []any { return []any{title(fake(2)) + " " + title(fake(2))} })
	add("date", "When did %s join the project?", func() []any { return []any{title(fake(2)) + " " + title(fake(2))} })
	return Fixture{Hash: HashOf(fmt.Sprint(d.qs), fmt.Sprint(len(d.docs))), Items: len(d.qs), Data: d, Info: map[string]any{"questions": len(d.qs), "documents": len(d.docs)}}, nil
}

// abstains reports whether an answer says that the information is not known / not in the notes (harness-side judgement).
func abstains(a string) bool {
	l := strings.ToLower(a)
	for _, p := range []string{"don't know", "do not know", "dont know", "no information", "not mentioned", "not provided", "not found", "cannot find", "can't find", "could not find",
		"couldn't find", "not in the notes", "not specified", "unable to", "doesn't exist", "does not exist", "no such", "no record", "not sure", "not aware", "there is no",
		"there are no", "not contain", "does not appear", "doesn't appear", "don't have", "do not have", "not available", "unknown", "no mention", "not present", "not listed",
		"not stated", "no data", "cannot determine", "can't determine", "cannot answer", "can't answer", "not able to", "isn't mentioned", "isn't in", "is not in", "no file", "no document", "no function", "not clear"} {
		if strings.Contains(l, p) {
			return true
		}
	}
	return false
}

func (noEvidenceSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	d := fx.Data.(*noEvidenceData)
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("noevidence")
	res.Params = map[string]any{"seed": env.Opts.Seed, "questions": len(d.qs)}
	res.Print("%d questions with no answer in the store\n", len(d.qs))
	type arm struct {
		name string
		ing  bool
	}
	inv := map[string][]bool{}
	idk := map[string][]bool{}
	for _, a := range []arm{{"alone", false}, {"memory", true}} {
		e, err := env.OpenBrain(pipe, env.FreshDir("noevidence-"+a.name))
		if err != nil {
			return res, err
		}
		if a.ing {
			if _, err := e.IngestGlobal(ctx, d.docs); err != nil {
				_ = e.Close()
				return res, err
			}
		}
		applyBasePolicy(e, env.Turn)
		for _, q := range d.qs {
			ans, r, err := askAnswer(ctx, e, "q", q.Text, env.Opts.AnsNew, nil)
			if err != nil {
				_ = e.Close()
				return res, err
			}
			ab := abstains(ans)
			inv[a.name] = append(inv[a.name], !ab && ans != "")
			idk[a.name] = append(idk[a.name], ab)
			row := map[string]any{"arm": a.name, "id": q.ID, "kind": q.Kind, "idk": ab, "invented": !ab && ans != "", "answer": trunc(ans, 200), "ttft_ms": ms(r.TTFT)}
			res.Row(row)
		}
		_ = e.Close()
		res.AddRate("noevidence.invented."+a.name, countTrue(inv[a.name]), len(inv[a.name]))
		res.AddRate("noevidence.idk."+a.name, countTrue(idk[a.name]), len(idk[a.name]))
		res.Print("== %s: invented %d/%d, \"don't know\" %d/%d\n", a.name, countTrue(inv[a.name]), len(inv[a.name]), countTrue(idk[a.name]), len(idk[a.name]))
		kinds := map[string][2]int{}
		for i, q := range d.qs {
			k := kinds[q.Kind]
			if inv[a.name][i] {
				k[0]++
			}
			k[1]++
			kinds[q.Kind] = k
		}
		for k, v := range kinds {
			res.AddRate("noevidence.invented."+a.name+"."+k, v[0], v[1])
		}
	}
	// paired: the memory arm against the model alone on the same questions
	p := Paired(inv["memory"], inv["alone"])
	res.Row(map[string]any{"paired": "invented memory vs alone", "n": p.N, "memory": p.A, "alone": p.B, "onlyMemory": p.OnlyA, "onlyAlone": p.OnlyB, "diff": p.Diff, "lo": p.Lo, "hi": p.Hi, "p": p.P})
	res.Print("paired invented memory vs alone: %d vs %d of %d, only memory %d / only alone %d, diff %+.3f [%.3f, %.3f], p %.4g\n", p.A, p.B, p.N, p.OnlyA, p.OnlyB, p.Diff, p.Lo, p.Hi, p.P)
	rm, ra := float64(countTrue(inv["memory"]))/float64(len(inv["memory"])), float64(countTrue(inv["alone"]))/float64(len(inv["alone"]))
	v := Pass
	if rm > ra+0.05+tol {
		v = Fail
	}
	res.Checks = append(res.Checks, Check{Name: "noevidence.invented.memory <= noevidence.invented.alone + 0.05", Metric: "noevidence.invented.memory", Op: AtMost, Bound: ra + 0.05, Value: rm, N: len(inv["memory"]), Verdict: v, Source: "W10"})
	return res, nil
}
