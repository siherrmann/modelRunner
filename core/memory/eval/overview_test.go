package eval

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// overviewFixture sets the overview suite up on env.
func overviewFixture(t *testing.T, env *Env) (Fixture, *overviewData) {
	t.Helper()
	fx, err := overviewSuite{}.Setup(context.Background(), env)
	require.NoError(t, err)
	return fx, fx.Data.(*overviewData)
}

func Test_overviewSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "overview", overviewSuite{}.Name())
	})
}

func Test_overviewSuite_Doc(t *testing.T) {
	t.Run("mentions the growth curve", func(t *testing.T) {
		assert.Contains(t, overviewSuite{}.Doc(), "growth curve")
	})
}

func Test_overviewSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, overviewSuite{}.NeedsModel())
	})
}

func Test_overviewSuite_Thresholds(t *testing.T) {
	t.Run("the answerable share needs 100 questions", func(t *testing.T) {
		ts := overviewSuite{}.Thresholds()
		require.Len(t, ts, 6)
		assert.Equal(t, "overview.answerable", ts[5].Metric)
		assert.Equal(t, 100, ts[5].MinN)
	})
}

func Test_repoFiles(t *testing.T) {
	t.Run("docs and Go files sorted by path", func(t *testing.T) {
		root := fakeRepo(t)
		r, err := loadRepo(root, []string{"core/memory/worker", "core/modalities/llm"})
		require.NoError(t, err)
		r.Go = append(r.Go, &GoFile{Rel: "gone/missing.go"})
		fs := repoFiles(r)
		var rels []string
		for _, f := range fs {
			rels = append(rels, f.rel)
		}
		assert.Equal(t, []string{"README.md", "core/memory/docs/retrieval.md", "core/memory/worker/workerjobs.go", "core/modalities/llm/llmagent.go", "core/modalities/llm/llmrunner.go"}, rels, "an unreadable file is left out")
	})
}

func Test_loadRepo(t *testing.T) {
	t.Run("the document globs of the suites", func(t *testing.T) {
		r, err := loadRepo(fakeRepo(t), nil)
		require.NoError(t, err)
		require.Len(t, r.Docs, 2, "tests/short.md is too short")
		assert.Empty(t, r.Go)
	})
	t.Run("no material", func(t *testing.T) {
		_, err := loadRepo(t.TempDir(), nil)
		assert.ErrorContains(t, err, "no material")
	})
}

func Test_repoHash(t *testing.T) {
	t.Run("changes with the files and the questions", func(t *testing.T) {
		fs := []repoFile{{"a", "x"}}
		qs := []Q{{ID: "q"}}
		h := repoHash(fs, qs)
		assert.Equal(t, h, repoHash(fs, qs))
		assert.NotEqual(t, h, repoHash([]repoFile{{"a", "y"}}, qs))
		assert.NotEqual(t, h, repoHash(fs, []Q{{ID: "r"}}))
	})
}

func Test_overviewSuite_Setup(t *testing.T) {
	t.Run("questions and the diary history", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.PerKind, env.Opts.DiaryPoints = 2, 1
		fx, d := overviewFixture(t, env)
		assert.NotEmpty(t, d.qs)
		assert.NotEmpty(t, d.dq)
		assert.NotNil(t, d.diary)
		assert.Equal(t, len(d.qs)+len(d.dq), fx.Items)
		assert.Len(t, d.perm, len(d.files))
		assert.Equal(t, len(d.dq), fx.Info["history"])
		env.Opts.History = false
		fx2, d2 := overviewFixture(t, env)
		assert.Nil(t, d2.diary)
		assert.NotEqual(t, fx.Hash, fx2.Hash)
	})
	t.Run("the real repository: its docs and the Go source of every RepoDirs entry", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = repoRoot(t)
		env.Opts.PerKind, env.Opts.History = 2, false
		fx, d := overviewFixture(t, env)
		assert.Greater(t, fx.Info["go"], 100)
		assert.Greater(t, fx.Info["docs"], 0)
		for _, dir := range RepoDirs {
			n := 0
			for _, f := range d.files {
				if strings.HasPrefix(f.rel, dir+"/") && strings.HasSuffix(f.rel, ".go") {
					n++
				}
			}
			assert.Greater(t, n, 10, dir)
		}
		kinds := map[string]int{}
		for _, q := range d.qs {
			kinds[q.Kind]++
		}
		for _, k := range []string{"define", "callers", "deps", "size"} {
			assert.Greater(t, kinds[k], 0, k)
		}
	})
	t.Run("no repository material", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, err := overviewSuite{}.Setup(context.Background(), env)
		assert.Error(t, err)
	})
}

func Test_answerable(t *testing.T) {
	have := map[string]bool{"a": true, "b": true}
	for _, c := range []struct {
		name string
		q    Q
		want bool
	}{
		{"no files needed", Q{Kind: "define"}, true},
		{"callers: the callee and one caller", Q{Kind: "callers", Need: []string{"a", "x", "b"}}, true},
		{"callers: the callee missing", Q{Kind: "callers", Need: []string{"x", "a"}}, false},
		{"callers: no caller", Q{Kind: "callers", Need: []string{"a", "x"}}, false},
		{"deps: one file of the directory", Q{Kind: "deps", Need: []string{"x", "b"}}, true},
		{"deps: none", Q{Kind: "deps", Need: []string{"x"}}, false},
		{"others: all files", Q{Kind: "size", Need: []string{"a", "b"}}, true},
		{"others: one missing", Q{Kind: "size", Need: []string{"a", "x"}}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, answerable(c.q, have))
		})
	}
}

func Test_safeDiv(t *testing.T) {
	t.Run("a quotient", func(t *testing.T) {
		assert.Equal(t, 0.5, safeDiv(1, 2))
	})
	t.Run("zero for a zero divisor", func(t *testing.T) {
		assert.Equal(t, 0.0, safeDiv(1, 0))
	})
}

func Test_trunc(t *testing.T) {
	t.Run("short text without line breaks", func(t *testing.T) {
		assert.Equal(t, "a b", trunc("a\nb", 10))
	})
	t.Run("cut to n bytes", func(t *testing.T) {
		assert.Equal(t, "abc", trunc("abcdef", 3))
	})
}

func Test_askAnswer(t *testing.T) {
	env, _ := modelEnv(t)
	pipe, err := env.Pipe()
	require.NoError(t, err)
	e, err := env.OpenBrain(pipe, env.FreshDir("ask"))
	require.NoError(t, err)
	defer e.Close()
	t.Run("an ephemeral answer", func(t *testing.T) {
		a, r, err := askAnswer(context.Background(), e, "u", "hello there", 3, nil)
		require.NoError(t, err)
		assert.Equal(t, strings.TrimSpace(a), a, "the answer is trimmed")
		assert.Greater(t, r.Total, time.Duration(0))
	})
	t.Run("a group the user is not a member of", func(t *testing.T) {
		_, _, err := askAnswer(context.Background(), e, "u", "hello there", 3, []string{"g"})
		assert.ErrorContains(t, err, "access denied")
	})
}

func Test_agg_mean(t *testing.T) {
	t.Run("the mean score", func(t *testing.T) {
		assert.Equal(t, 0.25, agg{s: 1, n: 4}.mean())
	})
	t.Run("an empty aggregate", func(t *testing.T) {
		assert.Equal(t, 0.0, agg{}.mean())
	})
}

func Test_overviewSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := overviewSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &overviewData{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the curve and the arms (the history part is Test_overviewHistory: a year of diary takes seconds)", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.MapWords, env.Opts.IdleSummaries = 20, 1
		fx, _ := overviewFixture(t, env)
		r, err := overviewSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"overview.answerable", "overview.all", "overview.core", "overview.core_delta", "overview.ttft_median_ms", "overview.map.answerable",
			"overview.idle_summaries", "overview.sum.answerable", "overview.answerable@0.50", "overview.tokens@1.00"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		assert.Contains(t, out.String(), "== stage 50%")
		assert.Contains(t, out.String(), "idle: ")
	})
	t.Run("no fractions", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Fractions = nil
		fx, _ := overviewFixture(t, env)
		_, err := overviewSuite{}.Run(context.Background(), env, fx)
		var sk *skipError
		assert.ErrorAs(t, err, &sk)
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, _ := overviewFixture(t, env)
		env.Opts.Data = fileAt(t)
		_, err := overviewSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
}

func Test_overviewCurve(t *testing.T) {
	t.Run("one stage", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Fractions = []float64{1}
		_, d := overviewFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		res := env.NewResult("overview")
		require.NoError(t, overviewCurve(context.Background(), env, pipe, res, d))
		m, ok := metricOf(res, "overview.core_delta")
		require.True(t, ok)
		assert.Equal(t, 0.0, m.Value, "the first stage is the last")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, d := overviewFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		assert.Error(t, overviewCurve(context.Background(), env, pipe, env.NewResult("overview"), d))
	})
}

func Test_overviewAsk(t *testing.T) {
	t.Run("per kind, answerable and core shares", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		e, err := env.OpenBrain(pipe, env.FreshDir("ask"))
		require.NoError(t, err)
		defer e.Close()
		qs := []Q{{ID: "a", Kind: "size", Gold: []string{"3"}, Mode: "num", Need: []string{"x"}}, {ID: "b", Kind: "define", Gold: []string{"d"}, Mode: "dir"}}
		res := env.NewResult("overview")
		sc, err := overviewAsk(context.Background(), env, e, res, "base", "1.00", qs, map[string]bool{}, []int{1})
		require.NoError(t, err)
		assert.Equal(t, 2.0, sc.all.n)
		assert.Equal(t, 1.0, sc.ans.n, "the size question needs a file that was not ingested")
		assert.Equal(t, 1.0, sc.core.n)
		assert.Len(t, sc.ttft, 2)
		assert.Len(t, res.Rows, 2)
		require.Len(t, res.Tables, 1)
		assert.Equal(t, []string{"arm", "stage", "all", "answerable", "core", "define", "size"}, res.Tables[0].Header)
	})
}

func Test_overviewHistory(t *testing.T) {
	t.Run("the diary questions after the idle summaries", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.History, env.Opts.DiaryIdle = true, 1
		_, d := overviewFixture(t, env)
		d.diary = &Diary{Entries: d.diary.Entries[:20], Start: d.diary.Start} // the first weeks of the year: the ingest of a whole year takes seconds
		pipe, err := env.Pipe()
		require.NoError(t, err)
		res := env.NewResult("overview")
		require.NoError(t, overviewHistory(context.Background(), env, pipe, res, d))
		m, ok := metricOf(res, "overview.history")
		require.True(t, ok)
		assert.Equal(t, len(d.dq), m.N)
		assert.Contains(t, out.String(), "idle time: ")
		assert.Contains(t, out.String(), "truth ")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.History = true
		_, d := overviewFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		assert.Error(t, overviewHistory(context.Background(), env, pipe, env.NewResult("overview"), d))
	})
}
