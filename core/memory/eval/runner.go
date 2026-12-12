package eval

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// runner.go: the ONE runner (Run over the suites Select names; the facade's EvaluateMemory runs one suite).

// Suites is the registry in the order of `--suite all`: the model-free suite first, then the ones that load a model.
func Suites() []Suite {
	return []Suite{scaleSuite{}, recallSuite{}, overviewSuite{}, generalSuite{}, noEvidenceSuite{}, paraphraseSuite{}, toolsSuite{}, learnSuite{}, specSuite{}, fluencySuite{}}
}

// Names are the suite names.
func Names() []string {
	var n []string
	for _, s := range Suites() {
		n = append(n, s.Name())
	}
	return n
}

// Select resolves a comma separated list of suite names ("all" = every suite) in registry order.
func Select(list string) ([]Suite, error) {
	want := map[string]bool{}
	for _, n := range strings.Split(list, ",") {
		if n = strings.TrimSpace(n); n != "" {
			want[n] = true
		}
	}
	if len(want) == 0 {
		return nil, fmt.Errorf("--suite is required: %s | all", strings.Join(Names(), " | "))
	}
	var out []Suite
	for _, s := range Suites() {
		if want["all"] || want[s.Name()] {
			out = append(out, s)
			delete(want, s.Name())
		}
	}
	delete(want, "all")
	if len(want) > 0 {
		var bad []string
		for n := range want {
			bad = append(bad, n)
		}
		sort.Strings(bad)
		return nil, fmt.Errorf("unknown suite %s (have %s | all)", strings.Join(bad, ","), strings.Join(Names(), " | "))
	}
	return out, nil
}

// Report is the result of a run: the JSON file.
type Report struct {
	Started string    `json:"started"`
	Model   string    `json:"model,omitempty"`
	Options Options   `json:"options"`
	Verdict Verdict   `json:"verdict"`
	Results []*Result `json:"results"`
	Elapsed float64   `json:"elapsedSeconds"`
}

// Overall folds the verdicts of the results: any fail / error = fail; else any inconclusive = inconclusive; else pass (skipped suites do not count; a run of
// skipped suites only is skipped).
func Overall(rs []*Result) Verdict {
	v, seen := Pass, false
	for _, r := range rs {
		switch r.Verdict {
		case Fail, Error:
			return Fail
		case Inconclusive:
			v, seen = Inconclusive, true
		case Pass:
			seen = true
		}
	}
	if !seen {
		return Skipped
	}
	return v
}

// Judge fills the verdict of a result from its checks: the thresholds are applied to the metrics, the checks the suite decided itself stay.
func (r *Result) Judge(ts []Threshold) {
	for _, t := range ts {
		r.Checks = append(r.Checks, t.Apply(r.Metrics))
	}
	v := Pass
	for _, c := range r.Checks {
		switch c.Verdict {
		case Fail:
			r.Verdict = Fail
			return
		case Inconclusive:
			v = Inconclusive
		}
	}
	if len(r.Checks) == 0 {
		v = Inconclusive
	}
	r.Verdict = v
}

// skipError is returned by Setup / Run when the suite cannot run for a reason that is not a failure (an option or an input is missing).
type skipError struct{ why string }

func (e *skipError) Error() string { return "skipped: " + e.why }

func skip(format string, a ...any) error { return &skipError{why: fmt.Sprintf(format, a...)} }

// RunSuite sets up and runs one suite and judges it.
func RunSuite(ctx context.Context, env *Env, s Suite) *Result {
	t0 := time.Now()
	elapsed := func(r *Result) *Result { r.Elapsed = time.Since(t0).Seconds(); return r }
	if s.NeedsModel() && !env.HasModel() {
		return &Result{Suite: s.Name(), Verdict: Skipped, Skip: "skipped: needs model (--model)"}
	}
	fx, err := s.Setup(ctx, env)
	var sk *skipError
	switch {
	case errors.As(err, &sk):
		return elapsed(&Result{Suite: s.Name(), Verdict: Skipped, Skip: "skipped: " + sk.why, Fixture: fx})
	case err != nil:
		return elapsed(&Result{Suite: s.Name(), Verdict: Error, Error: "setup: " + err.Error()})
	}
	fx.Suite = s.Name()
	r, err := func() (r *Result, err error) {
		defer func() {
			if p := recover(); p != nil {
				err = fmt.Errorf("panic: %v", p)
			}
		}()
		return s.Run(ctx, env, fx)
	}()
	if r == nil {
		r = &Result{}
		if err == nil {
			err = fmt.Errorf("the suite returned no result")
		}
	}
	r.Suite, r.Fixture = s.Name(), fx
	switch {
	case errors.As(err, &sk):
		r.Verdict, r.Skip = Skipped, "skipped: "+sk.why
	case err != nil:
		r.Error = err.Error()
		r.Judge(s.Thresholds())
		r.Verdict = Error
	default:
		r.Judge(s.Thresholds())
	}
	return elapsed(r)
}

// Run runs the suites in order and returns the report. A failing suite does not stop the others.
func Run(ctx context.Context, env *Env, suites []Suite) *Report {
	rep := &Report{Started: time.Now().Format(time.RFC3339), Model: filepath.Base(env.Model), Options: env.Opts}
	t0 := time.Now()
	for _, s := range suites {
		env.Printf("=== suite %s: %s\n", s.Name(), s.Doc())
		r := RunSuite(ctx, env, s)
		rep.Results = append(rep.Results, r)
		env.Printf("=== suite %s: %s (%.1fs)\n", s.Name(), verdictLine(r), r.Elapsed)
		if ctx.Err() != nil {
			break
		}
	}
	rep.Verdict = Overall(rep.Results)
	rep.Elapsed = time.Since(t0).Seconds()
	return rep
}

func verdictLine(r *Result) string {
	switch r.Verdict {
	case Skipped:
		return r.Skip
	case Error:
		return "error: " + r.Error
	}
	return string(r.Verdict)
}

// Summary renders the end of the run: every suite with its checks.
func (rep *Report) Summary() string {
	t := Table{Title: "eval summary", Header: []string{"suite", "check", "value", "n", "verdict", "note"}}
	for _, r := range rep.Results {
		if r.Verdict == Skipped || r.Verdict == Error || len(r.Checks) == 0 {
			t.Rows = append(t.Rows, []string{r.Suite, "-", "-", "-", string(r.Verdict), strings.TrimSpace(r.Skip + r.Error)})
			continue
		}
		for _, c := range r.Checks {
			t.Rows = append(t.Rows, []string{r.Suite, c.Name, trimFloat(c.Value), fmt.Sprint(c.N), string(c.Verdict), c.Note})
		}
	}
	return t.Format() + fmt.Sprintf("overall: %s (%.1fs)\n", rep.Verdict, rep.Elapsed)
}

// WriteJSON writes the report to path.
func (rep *Report) WriteJSON(path string) error {
	if dir := filepath.Dir(path); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	b, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}
