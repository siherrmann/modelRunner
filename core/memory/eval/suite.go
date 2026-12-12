package eval

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// suite.go: the interface every suite implements and the data it exchanges with the runner.

// Verdict is the outcome of a check, a suite or a whole run.
type Verdict string

const (
	Pass         Verdict = "pass"
	Fail         Verdict = "fail"
	Inconclusive Verdict = "inconclusive" // too few items (MinN) or the metric was not measured: never a pass
	Skipped      Verdict = "skipped"      // the suite did not run (needs a model, an option, ...)
	Error        Verdict = "error"        // the suite could not run to its end
)

// Metric is one measured number. N is the number of items behind it (0: not a sample statistic); Lo/Hi is the Wilson interval of a rate.
type Metric struct {
	Name   string  `json:"name"`
	Value  float64 `json:"value"`
	Unit   string  `json:"unit,omitempty"`
	N      int     `json:"n,omitempty"`
	Lo     float64 `json:"lo,omitempty"`
	Hi     float64 `json:"hi,omitempty"`
	Detail string  `json:"detail,omitempty"`
}

// Op compares a metric with a bound.
type Op string

const (
	AtLeast Op = ">="
	AtMost  Op = "<="
)

// Threshold is an acceptance threshold as DATA: the metric named Metric must be >= / <= Bound. It is only judged when the metric rests on at least MinN
// items (below: inconclusive, never a pass). Source names where the number comes from (plan section or baseline).
type Threshold struct {
	Metric string  `json:"metric"`
	Op     Op      `json:"op"`
	Bound  float64 `json:"bound"`
	MinN   int     `json:"minN,omitempty"`
	Source string  `json:"source,omitempty"`
}

// Check is a threshold applied to a result (or a verdict a suite reached itself, e.g. the paired learning gain).
type Check struct {
	Name    string  `json:"name"`
	Metric  string  `json:"metric,omitempty"`
	Op      Op      `json:"op,omitempty"`
	Bound   float64 `json:"bound,omitempty"`
	MinN    int     `json:"minN,omitempty"`
	Value   float64 `json:"value"`
	N       int     `json:"n,omitempty"`
	Verdict Verdict `json:"verdict"`
	Note    string  `json:"note,omitempty"`
	Source  string  `json:"source,omitempty"`
}

const tol = 1e-9

// Apply judges the threshold on the metrics (a missing metric is inconclusive).
func (t Threshold) Apply(ms []Metric) Check {
	c := Check{Name: t.Metric + " " + string(t.Op) + " " + trimFloat(t.Bound), Metric: t.Metric, Op: t.Op, Bound: t.Bound, MinN: t.MinN, Source: t.Source}
	var m *Metric
	for i := range ms {
		if ms[i].Name == t.Metric {
			m = &ms[i]
			break
		}
	}
	switch {
	case m == nil:
		c.Verdict, c.Note = Inconclusive, "metric not measured"
		return c
	case math.IsNaN(m.Value):
		c.Verdict, c.Note = Inconclusive, "metric is not a number"
		return c
	}
	c.Value, c.N = m.Value, m.N
	switch {
	case t.MinN > 0 && m.N < t.MinN:
		c.Verdict, c.Note = Inconclusive, fmt.Sprintf("%d items < %d needed", m.N, t.MinN)
	case t.Op == AtLeast && m.Value+tol >= t.Bound, t.Op == AtMost && m.Value-tol <= t.Bound:
		c.Verdict = Pass
	default:
		c.Verdict = Fail
	}
	return c
}

func trimFloat(f float64) string {
	s := fmt.Sprintf("%.4f", f)
	s = strings.TrimRight(strings.TrimRight(s, "0"), ".")
	if s == "" {
		return "0"
	}
	return s
}

// Table is a result table; Format renders it as the markdown table the suites print.
type Table struct {
	Title  string     `json:"title,omitempty"`
	Header []string   `json:"header"`
	Rows   [][]string `json:"rows"`
}

// Format renders the table: "| h | h |", "|---|---|", one "| c | c |" line per row.
func (t Table) Format() string {
	var sb strings.Builder
	sb.WriteString("| " + strings.Join(t.Header, " | ") + " |\n|")
	for range t.Header {
		sb.WriteString("---|")
	}
	sb.WriteString("\n")
	for _, r := range t.Rows {
		sb.WriteString("| " + strings.Join(r, " | ") + " |\n")
	}
	return sb.String()
}

// Fixture is the frozen data of a suite: what it asks and against what truth, identified by a hash over every input (parameters, seeds, file contents), so
// that two runs with the same hash measured the same items.
type Fixture struct {
	Suite string         `json:"suite"`
	Hash  string         `json:"hash"`
	Items int            `json:"items"`
	Info  map[string]any `json:"info,omitempty"`
	Data  any            `json:"-"` // the suite's private frozen data (passed from Setup to Run)
}

// HashOf hashes the parts in order (length-prefixed, so ("ab","c") and ("a","bc") differ) and returns the first 16 hex digits of the SHA-256.
func HashOf(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		fmt.Fprintf(h, "%d:", len(p))
		h.Write([]byte(p))
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// Result is what a suite returns. Verdict, Checks and Elapsed are filled by the runner.
type Result struct {
	Suite   string           `json:"suite"`
	Verdict Verdict          `json:"verdict"`
	Skip    string           `json:"skip,omitempty"`
	Error   string           `json:"error,omitempty"`
	Fixture Fixture          `json:"fixture"`
	Params  map[string]any   `json:"params,omitempty"`
	Metrics []Metric         `json:"metrics"`
	Checks  []Check          `json:"checks"`
	Tables  []Table          `json:"tables,omitempty"`
	Rows    []map[string]any `json:"rows,omitempty"` // per item / per arm details
	Notes   []string         `json:"notes,omitempty"`
	Elapsed float64          `json:"elapsedSeconds"`
	envOut  func(string)     // set by the runner: prints while the suite runs
}

// Add records a metric.
func (r *Result) Add(m Metric) { r.Metrics = append(r.Metrics, m) }

// AddRate records a proportion with its Wilson interval.
func (r *Result) AddRate(name string, k, n int) { r.Add(Rate(name, k, n)) }

// AddValue records a plain number.
func (r *Result) AddValue(name string, v float64, unit string) {
	r.Add(Metric{Name: name, Value: v, Unit: unit})
}

// Row records one detail row (a question, an arm, a size).
func (r *Result) Row(m map[string]any) { r.Rows = append(r.Rows, m) }

// Note records a remark that belongs in the report.
func (r *Result) Note(format string, a ...any) { r.Notes = append(r.Notes, fmt.Sprintf(format, a...)) }

// Print writes a line to the run output (live progress).
func (r *Result) Print(format string, a ...any) {
	if r.envOut != nil {
		r.envOut(fmt.Sprintf(format, a...))
	}
}

// AddTable records a table and prints it.
func (r *Result) AddTable(t Table) {
	r.Tables = append(r.Tables, t)
	r.Print("%s", t.Format())
}

// Decide stores a verdict the suite reached itself (e.g. the paired learning gain) as a check.
func (r *Result) Decide(name string, v Verdict, note string) {
	r.Checks = append(r.Checks, Check{Name: name, Verdict: v, Note: note})
}

// Suite is one measurement of the frame.
type Suite interface {
	// Name is the --suite name.
	Name() string
	// Doc is the one-line description.
	Doc() string
	// NeedsModel reports whether Run needs a loaded model (without --model the suite is skipped).
	NeedsModel() bool
	// Thresholds are the acceptance thresholds as data.
	Thresholds() []Threshold
	// Setup freezes the data of the run (questions, facts, corpus hashes) from the options and returns it with its hash. It loads no model.
	Setup(ctx context.Context, env *Env) (Fixture, error)
	// Run measures. Metrics must carry the names the thresholds refer to.
	Run(ctx context.Context, env *Env, fx Fixture) (*Result, error)
}
