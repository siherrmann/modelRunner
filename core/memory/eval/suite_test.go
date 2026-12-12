package eval

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The frame itself (no model): thresholds as data, the table format of the old endless-eval, the runner with fake suites, the report.

func TestThresholdApply(t *testing.T) {
	ms := []Metric{{Name: "rate", Value: 0.875, N: 8}, {Name: "few", Value: 1, N: 3}, {Name: "nan", Value: math.NaN(), N: 50}, {Name: "cnt", Value: 0, N: 8}}
	cases := []struct {
		th   Threshold
		want Verdict
	}{
		{Threshold{Metric: "rate", Op: AtLeast, Bound: 7.0 / 8, MinN: 8}, Pass},
		{Threshold{Metric: "rate", Op: AtLeast, Bound: 0.9, MinN: 8}, Fail},
		{Threshold{Metric: "rate", Op: AtLeast, Bound: 0.5, MinN: 100}, Inconclusive}, // 8 items < 100: never a pass, even far above the bound
		{Threshold{Metric: "few", Op: AtLeast, Bound: 0.5, MinN: 30}, Inconclusive},   // 3 of 3 is not evidence
		{Threshold{Metric: "missing", Op: AtLeast, Bound: 0}, Inconclusive},
		{Threshold{Metric: "nan", Op: AtMost, Bound: 1}, Inconclusive},
		{Threshold{Metric: "cnt", Op: AtMost, Bound: 0, MinN: 8}, Pass},
		{Threshold{Metric: "rate", Op: AtMost, Bound: 0.5}, Fail},
	}
	for _, c := range cases {
		got := c.th.Apply(ms)
		require.Equal(t, c.want, got.Verdict, "%+v -> %+v", c.th, got)
	}
}

func TestResultJudgeFoldsChecks(t *testing.T) {
	r := &Result{Metrics: []Metric{{Name: "a", Value: 1, N: 10}}}
	r.Judge([]Threshold{{Metric: "a", Op: AtLeast, Bound: 1, MinN: 5}})
	require.Equal(t, Pass, r.Verdict)
	r = &Result{Metrics: []Metric{{Name: "a", Value: 1, N: 10}}}
	r.Decide("own verdict", Inconclusive, "too few")
	r.Judge([]Threshold{{Metric: "a", Op: AtLeast, Bound: 1}})
	require.Equal(t, Inconclusive, r.Verdict)
	r.Decide("own failure", Fail, "")
	r.Judge(nil)
	require.Equal(t, Fail, r.Verdict)
	r = &Result{}
	r.Judge(nil)
	require.Equal(t, Inconclusive, r.Verdict, "a result without any check proves nothing")
	r = &Result{}
	r.Decide("skipped part", Skipped, "no llama")
	r.Decide("ok", Pass, "")
	r.Judge(nil)
	require.Equal(t, Pass, r.Verdict, "a skipped check does not spoil the others")
}

func TestOverall(t *testing.T) {
	mk := func(vs ...Verdict) []*Result {
		var out []*Result
		for _, v := range vs {
			out = append(out, &Result{Verdict: v})
		}
		return out
	}
	require.Equal(t, Pass, Overall(mk(Pass, Skipped)))
	require.Equal(t, Inconclusive, Overall(mk(Pass, Inconclusive, Skipped)))
	require.Equal(t, Fail, Overall(mk(Pass, Inconclusive, Fail)))
	require.Equal(t, Fail, Overall(mk(Pass, Error)))
	require.Equal(t, Skipped, Overall(mk(Skipped, Skipped)))
}

// TestTableFormatIsTheOldEndlessEvalLine: the rows the baselines are compared on ("| 12228 | 7/8 | n/a | 0/8 | 1.045s | 1ms |") keep their exact shape.
func TestTableFormatIsTheOldEndlessEvalLine(t *testing.T) {
	tb := Table{Header: []string{"stream tokens", "memory", "full context", "none", "median ttft", "probe"}, Rows: [][]string{{"12228", "7/8", "n/a", "0/8", "1.045s", "1ms"}}}
	want := "| stream tokens | memory | full context | none | median ttft | probe |\n|---|---|---|---|---|---|\n| 12228 | 7/8 | n/a | 0/8 | 1.045s | 1ms |\n"
	require.Equal(t, want, tb.Format())
	g := Table{Header: []string{"sheets", "questions", "memory (global scope)", "full prompt", "none", "median ttft"}, Rows: [][]string{{"400", "20", "20/20", "n/a", "0/20", "153ms"}}}
	require.Equal(t, "| sheets | questions | memory (global scope) | full prompt | none | median ttft |\n|---|---|---|---|---|---|\n| 400 | 20 | 20/20 | n/a | 0/20 | 153ms |\n", g.Format())
}

func TestHashOfIsLengthPrefixed(t *testing.T) {
	require.NotEqual(t, HashOf("ab", "c"), HashOf("a", "bc"))
	require.Equal(t, HashOf("x", "y"), HashOf("x", "y"))
	require.Len(t, HashOf("x"), 16)
}

func TestSelect(t *testing.T) {
	all, err := Select("all")
	require.NoError(t, err)
	require.Equal(t, Names(), namesOf(all))
	one, err := Select("recall, scale")
	require.NoError(t, err)
	require.Equal(t, []string{"scale", "recall"}, namesOf(one), "registry order, not argument order")
	_, err = Select("nope")
	require.ErrorContains(t, err, "unknown suite nope")
	_, err = Select("")
	require.ErrorContains(t, err, "--suite is required")
	require.ElementsMatch(t, []string{"recall", "overview", "general", "noevidence", "paraphrase", "tools", "learn", "scale", "spec", "fluency"}, Names())
}

func namesOf(ss []Suite) []string {
	var n []string
	for _, s := range ss {
		n = append(n, s.Name())
	}
	return n
}

func TestEverySuiteHasThresholdsOnItsOwnMetricsAndAHashedFixture(t *testing.T) {
	for _, s := range Suites() {
		require.NotEmpty(t, s.Doc(), s.Name())
		require.NotEmpty(t, s.Thresholds(), s.Name())
		for _, th := range s.Thresholds() {
			prefix := s.Name() + "."
			if s.Name() == "recall" { // the cases of the recall suite name their metrics
				prefix = strings.SplitN(th.Metric, ".", 2)[0] + "."
				require.Contains(t, []string{"needle.", "global.", "isolation."}, prefix)
			}
			require.True(t, strings.HasPrefix(th.Metric, prefix), "%s: metric %s", s.Name(), th.Metric)
			require.True(t, th.Op == AtLeast || th.Op == AtMost)
			require.NotEmpty(t, th.Source, "%s %s: the source of the number", s.Name(), th.Metric)
		}
	}
}

// fakeSuite is a suite whose behaviour the test scripts.
type fakeSuite struct {
	name       string
	needsModel bool
	setupErr   error
	runErr     error
	panics     bool
	metrics    []Metric
	th         []Threshold
}

func (f fakeSuite) Name() string            { return f.name }
func (f fakeSuite) Doc() string             { return "fake " + f.name }
func (f fakeSuite) NeedsModel() bool        { return f.needsModel }
func (f fakeSuite) Thresholds() []Threshold { return f.th }
func (f fakeSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	return Fixture{Hash: HashOf(f.name), Items: 3}, f.setupErr
}
func (f fakeSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	if f.panics {
		panic("boom")
	}
	r := env.NewResult(f.name)
	r.Print("progress of %s\n", f.name)
	for _, m := range f.metrics {
		r.Add(m)
	}
	r.AddTable(Table{Header: []string{"a"}, Rows: [][]string{{"1"}}})
	return r, f.runErr
}

func TestRunnerVerdictsSkipsAndErrors(t *testing.T) {
	var out bytes.Buffer
	env := NewEnv(&out)
	m := func(name string, v float64) []Metric { return []Metric{{Name: name, Value: v, N: 10}} }
	suites := []Suite{
		fakeSuite{name: "good", metrics: m("good.x", 1), th: []Threshold{{Metric: "good.x", Op: AtLeast, Bound: 1}}},
		fakeSuite{name: "bad", metrics: m("bad.x", 0), th: []Threshold{{Metric: "bad.x", Op: AtLeast, Bound: 1}}},
		fakeSuite{name: "needs", needsModel: true},
		fakeSuite{name: "skips", setupErr: skip("input missing")},
		fakeSuite{name: "broken", setupErr: fmt.Errorf("no data")},
		fakeSuite{name: "panic", panics: true},
		fakeSuite{name: "late", runErr: skip("late reason")},
		fakeSuite{name: "weak", metrics: []Metric{{Name: "weak.x", Value: 1, N: 2}}, th: []Threshold{{Metric: "weak.x", Op: AtLeast, Bound: 1, MinN: 10}}},
	}
	rep := Run(context.Background(), env, suites)
	by := map[string]*Result{}
	for _, r := range rep.Results {
		by[r.Suite] = r
	}
	require.Equal(t, Pass, by["good"].Verdict)
	require.Equal(t, Fail, by["bad"].Verdict)
	require.Equal(t, Skipped, by["needs"].Verdict)
	require.Equal(t, "skipped: needs model (--model)", by["needs"].Skip, "without --model a model suite says so")
	require.Equal(t, Skipped, by["skips"].Verdict)
	require.Contains(t, by["skips"].Skip, "input missing")
	require.Equal(t, Error, by["broken"].Verdict)
	require.Contains(t, by["broken"].Error, "no data")
	require.Equal(t, Error, by["panic"].Verdict)
	require.Contains(t, by["panic"].Error, "boom")
	require.Equal(t, Skipped, by["late"].Verdict)
	require.Equal(t, Inconclusive, by["weak"].Verdict, "2 items < 10: not a pass")
	require.Equal(t, Fail, rep.Verdict)
	require.Contains(t, out.String(), "progress of good\n")
	require.Contains(t, out.String(), "| a |\n|---|\n| 1 |\n")
	sum := rep.Summary()
	require.Contains(t, sum, "| good | good.x >= 1 | 1 | 10 | pass |")
	require.Contains(t, sum, "| weak | weak.x >= 1 | 1 | 2 | inconclusive | 2 items < 10 needed |")
	require.Contains(t, sum, "overall: fail")

	// the JSON report round trips
	path := filepath.Join(t.TempDir(), "sub", "out.json")
	require.NoError(t, rep.WriteJSON(path))
	b, err := os.ReadFile(path)
	require.NoError(t, err)
	var back Report
	require.NoError(t, json.Unmarshal(b, &back))
	require.Equal(t, Fail, back.Verdict)
	require.Len(t, back.Results, len(suites))
	require.Equal(t, HashOf("good"), back.Results[0].Fixture.Hash)
	require.Equal(t, "good", back.Results[0].Fixture.Suite)
}

func TestSkipWithModelButNoLoader(t *testing.T) {
	env := NewEnv(nil)
	env.Model = "m.gguf" // a path without a loader cannot be loaded: still "needs model"
	r := RunSuite(context.Background(), env, fakeSuite{name: "x", needsModel: true})
	require.Equal(t, Skipped, r.Verdict)
}

func TestFluent(t *testing.T) {
	ok, _ := Fluent("The capital of France is **Paris**.")
	require.True(t, ok)
	ok, _ = Fluent("The capital of France is Paris. It is the largest city in France and the largest city in Europe.")
	require.True(t, ok)
	for _, bad := range []string{"", "Paris", "the the the the the", "is is is is is is is is is is", "��� words words words", "aaaa bbbb aaaa aaaa aaaa aaaa aaaa cccc aaaa", "12345 67890 11111 22222"} {
		ok, why := Fluent(bad)
		require.False(t, ok, "%q", bad)
		require.NotEmpty(t, why)
	}
	for bad, why := range map[string]string{
		"abcdefgh ijklmnop 東京":   "non-English or control characters",
		"one\x01\x02 two three":  "non-English or control characters",
		"go a go b go c go d go": "degenerate repetition of \"go\"",
	} {
		ok, got := Fluent(bad)
		require.False(t, ok, "%q", bad)
		require.Equal(t, why, got, "%q", bad)
	}
}

func TestStatsWrappers(t *testing.T) {
	lo, hi := Wilson(8, 16)
	require.Less(t, lo, 0.29)
	require.Greater(t, hi, 0.71)
	lo, hi = Wilson(0, 0)
	require.Equal(t, [2]float64{0, 1}, [2]float64{lo, hi})
	require.Equal(t, 3.0, Median([]float64{5, 1, 3}))
	require.Equal(t, 3.0, Median([]float64{1, 3, 5, 3}), "upper middle element after sorting: 1 3 3 5 -> index 2")
	require.Equal(t, 9.0, Percentile([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 0.9))
	p := Paired([]bool{true, true, true, false}, []bool{true, false, false, false})
	require.Equal(t, 2, p.OnlyA)
	require.Equal(t, 0, p.OnlyB)
	require.Equal(t, []int64{4, 5, 6}, Seeds(4, 3))
	r := Rate("x", 3, 4)
	require.InDelta(t, 0.75, r.Value, 1e-9)
	require.Equal(t, 4, r.N)
	require.Less(t, r.Lo, 0.75)
}

func Test_trimFloat(t *testing.T) {
	for _, c := range []struct {
		in   float64
		want string
	}{{1.5, "1.5"}, {2, "2"}, {0, "0"}, {0.12345, "0.1235"}, {-0.00001, "-0"}} {
		t.Run(c.want, func(t *testing.T) {
			assert.Equal(t, c.want, trimFloat(c.in))
		})
	}
}

func TestTable_Format(t *testing.T) {
	t.Run("header, rule and rows", func(t *testing.T) {
		assert.Equal(t, "| a | b |\n|---|---|\n| 1 | 2 |\n", Table{Header: []string{"a", "b"}, Rows: [][]string{{"1", "2"}}}.Format())
	})
	t.Run("no rows", func(t *testing.T) {
		assert.Equal(t, "| a |\n|---|\n", Table{Header: []string{"a"}}.Format())
	})
}

func TestHashOf(t *testing.T) {
	t.Run("sixteen hex digits, length prefixed", func(t *testing.T) {
		assert.Regexp(t, `^[0-9a-f]{16}$`, HashOf("x"))
		assert.NotEqual(t, HashOf("ab", "c"), HashOf("a", "bc"))
		assert.Equal(t, HashOf(), HashOf())
	})
}

func TestResult_Add(t *testing.T) {
	t.Run("appends the metric", func(t *testing.T) {
		r := &Result{}
		r.Add(Metric{Name: "a"})
		r.Add(Metric{Name: "b"})
		assert.Equal(t, []Metric{{Name: "a"}, {Name: "b"}}, r.Metrics)
	})
}

func TestResult_AddRate(t *testing.T) {
	t.Run("a rate metric", func(t *testing.T) {
		r := &Result{}
		r.AddRate("x", 1, 2)
		assert.Equal(t, Rate("x", 1, 2), r.Metrics[0])
	})
}

func TestResult_AddValue(t *testing.T) {
	t.Run("a plain value with its unit", func(t *testing.T) {
		r := &Result{}
		r.AddValue("x", 2.5, "s")
		assert.Equal(t, Metric{Name: "x", Value: 2.5, Unit: "s"}, r.Metrics[0])
	})
}

func TestResult_Row(t *testing.T) {
	t.Run("appends the row", func(t *testing.T) {
		r := &Result{}
		r.Row(map[string]any{"a": 1})
		assert.Equal(t, []map[string]any{{"a": 1}}, r.Rows)
	})
}

func TestResult_Note(t *testing.T) {
	t.Run("a formatted note", func(t *testing.T) {
		r := &Result{}
		r.Note("%d files", 3)
		assert.Equal(t, []string{"3 files"}, r.Notes)
	})
}

func TestResult_Print(t *testing.T) {
	t.Run("to the run output", func(t *testing.T) {
		var out bytes.Buffer
		NewEnv(&out).NewResult("s").Print("n=%d\n", 4)
		assert.Equal(t, "n=4\n", out.String())
	})
	t.Run("nowhere without a runner", func(t *testing.T) {
		assert.NotPanics(t, func() { (&Result{}).Print("x") })
	})
}

func TestResult_AddTable(t *testing.T) {
	t.Run("recorded and printed", func(t *testing.T) {
		var out bytes.Buffer
		r := NewEnv(&out).NewResult("s")
		tb := Table{Header: []string{"h"}, Rows: [][]string{{"v"}}}
		r.AddTable(tb)
		assert.Equal(t, []Table{tb}, r.Tables)
		assert.Equal(t, tb.Format(), out.String())
	})
}

func TestResult_Decide(t *testing.T) {
	t.Run("an own check", func(t *testing.T) {
		r := &Result{}
		r.Decide("gain", Fail, "why")
		assert.Equal(t, []Check{{Name: "gain", Verdict: Fail, Note: "why"}}, r.Checks)
	})
}
