package eval

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/brain"
)

// recallFixture sets the recall suite up on env with the given cases.
func recallFixture(t *testing.T, env *Env, cases ...string) (Fixture, *recallData) {
	t.Helper()
	env.Opts.Cases = cases
	fx, err := recallSuite{}.Setup(context.Background(), env)
	require.NoError(t, err)
	return fx, fx.Data.(*recallData)
}

func Test_recallSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "recall", recallSuite{}.Name())
	})
}

func Test_recallSuite_Doc(t *testing.T) {
	t.Run("names the cases", func(t *testing.T) {
		assert.Contains(t, recallSuite{}.Doc(), "needle")
	})
}

func Test_recallSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, recallSuite{}.NeedsModel())
	})
}

func Test_recallSuite_Thresholds(t *testing.T) {
	t.Run("one threshold per headline metric", func(t *testing.T) {
		var names []string
		for _, th := range (recallSuite{}).Thresholds() {
			names = append(names, th.Metric)
		}
		assert.Equal(t, []string{"needle.recall", "global.recall", "isolation.alice_recall", "isolation.bob_leaks"}, names)
	})
}

func Test_recallSuite_Setup(t *testing.T) {
	root := fakeRepo(t)
	newEnv := func() *Env {
		env := NewEnv(nil)
		env.Opts.Root = root
		env.Opts.Facts, env.Opts.Sheets, env.Opts.Questions = 3, 5, 9
		return env
	}
	t.Run("all cases from the frozen corpus", func(t *testing.T) {
		env := newEnv()
		fx, err := recallSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		d := fx.Data.(*recallData)
		assert.Len(t, d.facts, 3)
		assert.Len(t, d.sheets, 5)
		assert.Len(t, d.iso, 3)
		assert.NotEmpty(t, d.corpus)
		assert.Equal(t, 3+5+3, fx.Items, "the global questions are capped at the sheets")
		fx2, err := recallSuite{}.Setup(context.Background(), newEnv())
		require.NoError(t, err)
		assert.Equal(t, fx.Hash, fx2.Hash)
	})
	t.Run("no case is skipped", func(t *testing.T) {
		env := newEnv()
		env.Opts.Cases = nil
		_, err := recallSuite{}.Setup(context.Background(), env)
		var sk *skipError
		require.ErrorAs(t, err, &sk)
	})
	t.Run("unknown case", func(t *testing.T) {
		env := newEnv()
		env.Opts.Cases = []string{"bogus"}
		_, err := recallSuite{}.Setup(context.Background(), env)
		assert.ErrorContains(t, err, "unknown recall case")
	})
	t.Run("missing filler corpus", func(t *testing.T) {
		env := newEnv()
		env.Opts.Root = t.TempDir()
		env.Opts.Cases = []string{"needle"}
		_, err := recallSuite{}.Setup(context.Background(), env)
		assert.ErrorContains(t, err, FrozenCorpus)
	})
}

func Test_recallCorpus(t *testing.T) {
	t.Run("the frozen corpus below the root", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		text, hash, err := recallCorpus(env)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, len(text), 100000)
		assert.Equal(t, HashOf(text), hash)
	})
	t.Run("the globs of the options", func(t *testing.T) {
		dir := t.TempDir()
		big := strings.Repeat("word ", 30000)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "b.txt"), []byte(big), 0o644))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "a.txt"), []byte("first"), 0o644))
		env := NewEnv(nil)
		env.Opts.Corpus = []string{filepath.Join(dir, "*.txt")}
		text, _, err := recallCorpus(env)
		require.NoError(t, err)
		assert.True(t, strings.HasPrefix(text, "first\n"), "the files are read in sorted order")
	})
	t.Run("too small", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, _, err := recallCorpus(env)
		assert.ErrorContains(t, err, "filler corpus is only 0 bytes")
	})
}

func Test_recallSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		env := NewEnv(nil)
		fx := Fixture{Data: &recallData{cases: []string{"isolation"}}}
		_, err := recallSuite{}.Run(context.Background(), env, fx)
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("all cases with the full-context controls in one memory directory", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.Baseline, env.Opts.BaselineMax, env.Opts.Sheets = "full", 1<<20, 2
		env.Opts.Dir = filepath.Join(t.TempDir(), "mem")
		fx, _ := recallFixture(t, env, "needle", "global", "isolation")
		r, err := recallSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"needle.recall", "needle.control_none", "needle.control_full", "global.recall", "global.control_full", "isolation.alice_recall", "isolation.bob_leaks"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		assert.DirExists(t, filepath.Join(env.Opts.Dir, "needle"))
		assert.DirExists(t, filepath.Join(env.Opts.Dir, "global"))
		assert.Contains(t, out.String(), "full-context control 1/2")
	})
	t.Run("a case that cannot open its memory", func(t *testing.T) {
		env, _ := modelEnv(t)
		file := fileAt(t)
		env.Opts.Dir = file
		fx, _ := recallFixture(t, env, "isolation")
		_, err := recallSuite{}.Run(context.Background(), env, fx)
		assert.ErrorContains(t, err, "isolation: ")
	})
}

func Test_greedy(t *testing.T) {
	t.Run("temperature zero", func(t *testing.T) {
		c := greedy()
		assert.Equal(t, float32(0), float32(c.Temperature))
		assert.Equal(t, float32(1), float32(c.TopP))
	})
}

func Test_isFlint(t *testing.T) {
	t.Run("the tiny checkpoint is a Flint model", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		assert.True(t, isFlint(pipe))
	})
}

func Test_templateTokens(t *testing.T) {
	t.Run("a rendered message is longer than the message", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		plain, err := pipe.Tokenizer.Encode("hello", false, true)
		require.NoError(t, err)
		assert.Greater(t, len(templateTokens(pipe, "hello")), len(plain))
	})
}

func Test_fullTokens(t *testing.T) {
	t.Run("the conversation and the question in one prompt", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		turns := []StreamTurn{{User: "abc", Assistant: "def"}}
		short := fullTokens(pipe, nil, "q")
		long := fullTokens(pipe, turns, "q")
		assert.NotEmpty(t, short)
		assert.Greater(t, len(long), len(short))
	})
}

func Test_turnPairs(t *testing.T) {
	t.Run("user and assistant in order", func(t *testing.T) {
		assert.Equal(t, [][2]string{{"u1", "a1"}, {"u2", "a2"}}, turnPairs([]StreamTurn{{"u1", "a1"}, {"u2", "a2"}}))
		assert.Empty(t, turnPairs(nil))
	})
}

func Test_answerText(t *testing.T) {
	for _, c := range []struct{ name, in, want string }{
		{"no reasoning", "Paris", "Paris"},
		{"after the reasoning", "<think>hmm</think>Paris", "Paris"},
		{"after the last reasoning block", "<think>a</think>x<think>b</think> y", " y"},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, answerText(c.in))
		})
	}
}

func Test_applyBasePolicy(t *testing.T) {
	t.Run("the base turn policy", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		e, err := env.OpenBrain(pipe, env.FreshDir("policy"))
		require.NoError(t, err)
		defer e.Close()
		e.Instruction, e.Hops, e.NoLearn = "x", 3, true
		applyBasePolicy(e, brain.TurnOptions{Recall: 2, NoThink: true, Summaries: 4, Map: 5})
		assert.Equal(t, "", e.Instruction)
		assert.Equal(t, 2, e.RecallText)
		assert.True(t, e.Struct)
		assert.False(t, e.NoLearn)
		assert.True(t, e.NoThink)
		assert.Equal(t, 0, e.Hops)
		assert.Equal(t, 80, e.Cfg.RecallWindow)
		assert.Equal(t, 4, e.RecallSummaries)
		assert.Equal(t, 5, e.Orientation)
	})
}

func Test_streamTurns(t *testing.T) {
	t.Run("a stream of about the requested size with the facts", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		corpus := strings.Repeat("alpha beta gamma delta epsilon zeta eta theta ", 400)
		facts := MakeNeedleFacts(1, 2)
		turns, n, err := streamTurns(pipe, corpus, 1, facts, 500)
		require.NoError(t, err)
		assert.Greater(t, n, 0)
		text := StreamText(turns)
		for _, f := range facts {
			assert.Contains(t, text, f.Statement)
		}
	})
}

func Test_recallDir(t *testing.T) {
	t.Run("a fresh temp directory without a memory directory", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = t.TempDir()
		d, err := recallDir(env, &recallData{cases: []string{"needle"}}, "needle")
		require.NoError(t, err)
		assert.True(t, strings.HasPrefix(d, env.Opts.Data))
		assert.DirExists(t, d)
	})
	t.Run("the memory directory itself for one case", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Dir = "/m"
		d, err := recallDir(env, &recallData{cases: []string{"needle"}}, "needle")
		require.NoError(t, err)
		assert.Equal(t, "/m", d)
	})
	t.Run("a sub directory per case for several cases", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Dir = "/m"
		d, err := recallDir(env, &recallData{cases: []string{"needle", "global"}}, "global")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join("/m", "global"), d)
	})
	t.Run("the scratch root cannot hold a directory", func(t *testing.T) {
		file := fileAt(t)
		env := NewEnv(nil)
		env.Opts.Data = file
		_, err := recallDir(env, &recallData{}, "x")
		assert.Error(t, err)
	})
}

func Test_openRecall(t *testing.T) {
	t.Run("opens the memory of the case", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		env.Opts.Dir = filepath.Join(t.TempDir(), "m")
		e, dir, err := openRecall(env, pipe, &recallData{cases: []string{"global"}}, "global")
		require.NoError(t, err)
		defer e.Close()
		assert.Equal(t, env.Opts.Dir, dir)
	})
	t.Run("the directory cannot be made", func(t *testing.T) {
		file := fileAt(t)
		env := NewEnv(nil)
		env.Opts.Data = file
		_, _, err := openRecall(env, nil, &recallData{}, "x")
		assert.Error(t, err)
	})
}

func Test_dirSize(t *testing.T) {
	t.Run("the bytes of all files below", func(t *testing.T) {
		d := t.TempDir()
		putFile(t, d, "a", "12345")
		putFile(t, d, "s/b", "123")
		assert.Equal(t, int64(8), dirSize(d))
	})
	t.Run("a missing directory", func(t *testing.T) {
		assert.Equal(t, int64(0), dirSize(filepath.Join(t.TempDir(), "none")))
	})
}

func Test_footprint(t *testing.T) {
	t.Run("records the disk bytes per token", func(t *testing.T) {
		env, out := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		dir := env.FreshDir("fp")
		e, err := env.OpenBrain(pipe, dir)
		require.NoError(t, err)
		defer e.Close()
		putFile(t, dir, "extra.bin", strings.Repeat("x", 1000))
		res := env.NewResult("recall")
		footprint(res, e, dir, "alice", 10)
		m, ok := metricOf(res, "needle.disk_bytes_per_token")
		require.True(t, ok)
		assert.GreaterOrEqual(t, m.Value, 100.0)
		assert.Contains(t, out.String(), "footprint: SSD")
	})
}

func Test_recallNeedle(t *testing.T) {
	t.Run("memory and the none control without the full-context control", func(t *testing.T) {
		env, out := modelEnv(t)
		_, d := recallFixture(t, env, "needle")
		res := env.NewResult("recall")
		pipe, err := env.Pipe()
		require.NoError(t, err)
		require.NoError(t, recallNeedle(context.Background(), env, pipe, res, d))
		m, ok := metricOf(res, "needle.recall")
		require.True(t, ok)
		assert.Equal(t, 2, m.N)
		_, ok = metricOf(res, "needle.control_full")
		assert.False(t, ok, "the full-context control is off by default")
		assert.Len(t, res.Rows, 2)
		assert.Contains(t, out.String(), "| n/a |")
	})
	t.Run("the full-context control is skipped above its largest stream", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Baseline, env.Opts.BaselineMax = "full", 10
		_, d := recallFixture(t, env, "needle")
		res := env.NewResult("recall")
		pipe, err := env.Pipe()
		require.NoError(t, err)
		require.NoError(t, recallNeedle(context.Background(), env, pipe, res, d))
		_, ok := metricOf(res, "needle.control_full")
		assert.False(t, ok)
	})
	t.Run("the memory directory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, d := recallFixture(t, env, "needle")
		file := fileAt(t)
		env.Opts.Dir = file
		pipe, err := env.Pipe()
		require.NoError(t, err)
		assert.Error(t, recallNeedle(context.Background(), env, pipe, env.NewResult("recall"), d))
	})
}

func Test_ms(t *testing.T) {
	t.Run("milliseconds with microsecond resolution", func(t *testing.T) {
		assert.Equal(t, 1.5, ms(1500*time.Microsecond))
		assert.Equal(t, 0.0, ms(0))
	})
}

func Test_recallGlobal(t *testing.T) {
	t.Run("ingest, the none control and the memory answer", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.SheetsFrom = 1
		_, d := recallFixture(t, env, "global")
		res := env.NewResult("recall")
		pipe, err := env.Pipe()
		require.NoError(t, err)
		require.NoError(t, recallGlobal(context.Background(), env, pipe, res, d))
		m, ok := metricOf(res, "global.recall")
		require.True(t, ok)
		assert.Equal(t, 2, m.N)
		_, ok = metricOf(res, "global.ingest_tokens_per_s")
		assert.True(t, ok)
		assert.Contains(t, out.String(), "global scope: 3 sheets", "the first sheet was stored by an earlier run")
	})
	t.Run("reuse of a stored memory", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Reuse = true
		_, d := recallFixture(t, env, "global")
		res := env.NewResult("recall")
		pipe, err := env.Pipe()
		require.NoError(t, err)
		require.NoError(t, recallGlobal(context.Background(), env, pipe, res, d))
		_, ok := metricOf(res, "global.ingest_tokens_per_s")
		assert.False(t, ok, "nothing is ingested")
	})
	t.Run("the memory directory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, d := recallFixture(t, env, "global")
		file := fileAt(t)
		env.Opts.Dir = file
		pipe, err := env.Pipe()
		require.NoError(t, err)
		assert.Error(t, recallGlobal(context.Background(), env, pipe, env.NewResult("recall"), d))
	})
}

func Test_recallIsolation(t *testing.T) {
	t.Run("bob never sees alice's facts", func(t *testing.T) {
		env, out := modelEnv(t)
		_, d := recallFixture(t, env, "isolation")
		res := env.NewResult("recall")
		pipe, err := env.Pipe()
		require.NoError(t, err)
		require.NoError(t, recallIsolation(context.Background(), env, pipe, res, d))
		m, ok := metricOf(res, "isolation.bob_leaks")
		require.True(t, ok)
		assert.Equal(t, "facts", m.Unit)
		assert.Equal(t, 0.0, m.Value)
		assert.Len(t, res.Rows, 3)
		assert.Contains(t, out.String(), "| facts | alice recalls | bob leaks |")
	})
	t.Run("the memory directory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, d := recallFixture(t, env, "isolation")
		file := fileAt(t)
		env.Opts.Dir = file
		pipe, err := env.Pipe()
		require.NoError(t, err)
		assert.Error(t, recallIsolation(context.Background(), env, pipe, env.NewResult("recall"), d))
	})
}
