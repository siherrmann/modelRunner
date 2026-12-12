package eval

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSuites(t *testing.T) {
	t.Run("the model-free suite first", func(t *testing.T) {
		ss := Suites()
		require.Len(t, ss, 10)
		assert.False(t, ss[0].NeedsModel())
		for _, s := range ss[1:] {
			assert.True(t, s.NeedsModel(), s.Name())
		}
	})
}

func TestNames(t *testing.T) {
	t.Run("in registry order", func(t *testing.T) {
		assert.Equal(t, []string{"scale", "recall", "overview", "general", "noevidence", "paraphrase", "tools", "learn", "spec", "fluency"}, Names())
	})
}

func TestResult_Judge(t *testing.T) {
	for _, c := range []struct {
		name   string
		checks []Check
		th     []Threshold
		want   Verdict
	}{
		{"a passed threshold", nil, []Threshold{{Metric: "a", Op: AtLeast, Bound: 1}}, Pass},
		{"a failed threshold", nil, []Threshold{{Metric: "a", Op: AtLeast, Bound: 2}}, Fail},
		{"an inconclusive own check", []Check{{Verdict: Inconclusive}}, []Threshold{{Metric: "a", Op: AtLeast, Bound: 1}}, Inconclusive},
		{"no check at all", nil, nil, Inconclusive},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := &Result{Metrics: []Metric{{Name: "a", Value: 1}}, Checks: c.checks}
			r.Judge(c.th)
			assert.Equal(t, c.want, r.Verdict)
			assert.Len(t, r.Checks, len(c.checks)+len(c.th))
		})
	}
}

func Test_skipError_Error(t *testing.T) {
	t.Run("the reason after skipped", func(t *testing.T) {
		assert.Equal(t, "skipped: why", (&skipError{why: "why"}).Error())
	})
}

func Test_skip(t *testing.T) {
	t.Run("a formatted skip error", func(t *testing.T) {
		var sk *skipError
		require.ErrorAs(t, skip("no %d", 3), &sk)
		assert.Equal(t, "no 3", sk.why)
	})
}

func TestRunSuite(t *testing.T) {
	ctx := context.Background()
	t.Run("a pass with the fixture of the setup", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), fakeSuite{name: "ok", metrics: []Metric{{Name: "ok.x", Value: 1}}, th: []Threshold{{Metric: "ok.x", Op: AtLeast, Bound: 1}}})
		assert.Equal(t, Pass, r.Verdict)
		assert.Equal(t, "ok", r.Fixture.Suite)
		assert.Equal(t, HashOf("ok"), r.Fixture.Hash)
		assert.GreaterOrEqual(t, r.Elapsed, 0.0)
	})
	t.Run("a model suite without a model", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), fakeSuite{name: "m", needsModel: true})
		assert.Equal(t, Skipped, r.Verdict)
	})
	t.Run("a skipped and a failed setup", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), fakeSuite{name: "s", setupErr: skip("no input")})
		assert.Equal(t, Skipped, r.Verdict)
		assert.Equal(t, "skipped: no input", r.Skip)
		r = RunSuite(ctx, NewEnv(nil), fakeSuite{name: "e", setupErr: errors.New("broken")})
		assert.Equal(t, Error, r.Verdict)
		assert.Equal(t, "setup: broken", r.Error)
	})
	t.Run("a panic is an error", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), fakeSuite{name: "p", panics: true})
		assert.Equal(t, Error, r.Verdict)
		assert.Equal(t, "panic: boom", r.Error)
	})
	t.Run("a run error keeps the checks", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), fakeSuite{name: "r", runErr: errors.New("late"), metrics: []Metric{{Name: "r.x", Value: 1}}, th: []Threshold{{Metric: "r.x", Op: AtLeast, Bound: 1}}})
		assert.Equal(t, Error, r.Verdict)
		assert.Len(t, r.Checks, 1)
	})
	t.Run("no result", func(t *testing.T) {
		r := RunSuite(ctx, NewEnv(nil), nilSuite{})
		assert.Equal(t, Error, r.Verdict)
		assert.Equal(t, "the suite returned no result", r.Error)
		r = RunSuite(ctx, NewEnv(nil), nilSuite{err: skip("later")})
		assert.Equal(t, Skipped, r.Verdict)
		assert.Equal(t, "nil", r.Suite)
	})
}

func TestRun(t *testing.T) {
	t.Run("every suite, the overall verdict and the progress lines", func(t *testing.T) {
		var out strings.Builder
		env := NewEnv(&out)
		env.Model = "/models/m.gguf"
		rep := Run(context.Background(), env, []Suite{fakeSuite{name: "a", metrics: []Metric{{Name: "a.x", Value: 1}}, th: []Threshold{{Metric: "a.x", Op: AtLeast, Bound: 1}}}, fakeSuite{name: "b", needsModel: true}})
		assert.Equal(t, "m.gguf", rep.Model)
		require.Len(t, rep.Results, 2)
		assert.Equal(t, Pass, rep.Verdict)
		assert.Contains(t, out.String(), "=== suite a: fake a\n")
		assert.Contains(t, out.String(), "=== suite a: pass (")
	})
	t.Run("a canceled run stops after the current suite", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		rep := Run(ctx, NewEnv(nil), []Suite{fakeSuite{name: "a"}, fakeSuite{name: "b"}})
		assert.Len(t, rep.Results, 1)
	})
}

func Test_verdictLine(t *testing.T) {
	for _, c := range []struct {
		r    *Result
		want string
	}{
		{&Result{Verdict: Skipped, Skip: "skipped: x"}, "skipped: x"},
		{&Result{Verdict: Error, Error: "boom"}, "error: boom"},
		{&Result{Verdict: Pass}, "pass"},
	} {
		t.Run(c.want, func(t *testing.T) {
			assert.Equal(t, c.want, verdictLine(c.r))
		})
	}
}

func TestReport_Summary(t *testing.T) {
	t.Run("one row per check, one per suite without checks", func(t *testing.T) {
		rep := &Report{Verdict: Fail, Elapsed: 1.5, Results: []*Result{
			{Suite: "a", Verdict: Pass, Checks: []Check{{Name: "a.x >= 1", Value: 1.5, N: 3, Verdict: Pass}}},
			{Suite: "b", Verdict: Skipped, Skip: "skipped: no model"},
			{Suite: "c", Verdict: Error, Error: "boom", Checks: []Check{{Name: "hidden"}}},
		}}
		s := rep.Summary()
		assert.Contains(t, s, "| a | a.x >= 1 | 1.5 | 3 | pass |  |\n")
		assert.Contains(t, s, "| b | - | - | - | skipped | skipped: no model |\n")
		assert.Contains(t, s, "| c | - | - | - | error | boom |\n")
		assert.NotContains(t, s, "hidden")
		assert.True(t, strings.HasSuffix(s, "overall: fail (1.5s)\n"))
	})
}

func TestReport_WriteJSON(t *testing.T) {
	t.Run("into a new directory", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "a", "b", "r.json")
		require.NoError(t, (&Report{Verdict: Pass}).WriteJSON(p))
		b, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Contains(t, string(b), `"verdict": "pass"`)
	})
	t.Run("the directory cannot be made", func(t *testing.T) {
		assert.Error(t, (&Report{}).WriteJSON(filepath.Join(fileAt(t), "d", "r.json")))
	})
	t.Run("a value JSON cannot hold", func(t *testing.T) {
		rep := &Report{Results: []*Result{{Metrics: []Metric{{Name: "x", Value: math.NaN()}}}}}
		assert.Error(t, rep.WriteJSON(filepath.Join(t.TempDir(), "r.json")))
	})
}
