package eval

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// toolsFixture sets the tools suite up on env.
func toolsFixture(t *testing.T, env *Env) (Fixture, *toolFixture) {
	t.Helper()
	fx, err := toolsSuite{}.Setup(context.Background(), env)
	require.NoError(t, err)
	return fx, fx.Data.(*toolFixture)
}

func Test_ToolSystem(t *testing.T) {
	t.Run("one synopsis line per command", func(t *testing.T) {
		cmds := []*ToolCmd{{Bin: "file", Path: "open", Doc: "open it", Args: []ToolArg{{Name: "path", Type: "path", Req: true, Pos: true}}}}
		s := ToolSystem(cmds)
		assert.Contains(t, s, "file open <path>  -- open it\n")
		assert.True(t, strings.HasPrefix(s, "You work on a code project"))
		assert.Contains(t, s, "exactly ONE command line")
	})
}

func Test_countKnowledge(t *testing.T) {
	t.Run("the knowledge tasks", func(t *testing.T) {
		assert.Equal(t, 2, countKnowledge([]ToolTask{{Knowledge: true}, {}, {Knowledge: true}}))
		assert.Equal(t, 0, countKnowledge(nil))
	})
}

func Test_loadToolFixture(t *testing.T) {
	t.Run("commands, tasks, usage tasks and documents of the repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.ToolSeeds, env.Opts.ToolPerKind = []int64{1, 2}, 2
		tf, hash, err := loadToolFixture(env)
		require.NoError(t, err)
		var paths []string
		for _, c := range tf.cmds {
			paths = append(paths, c.Bin+" "+c.Path)
		}
		assert.Contains(t, paths, "file open")
		assert.Contains(t, paths, "go tool miner query file")
		assert.NotContains(t, paths, "go tool miner hidden", "only listed miner commands are offered")
		assert.NotEmpty(t, tf.tasks)
		assert.NotEmpty(t, tf.train)
		seen := map[string]bool{}
		for _, x := range tf.tasks {
			assert.False(t, seen[x.Text], "the seeds are de-duplicated")
			seen[x.Text] = true
		}
		for _, x := range tf.train {
			assert.False(t, seen[x.Text], "no usage task is an evaluation task")
		}
		var ids []string
		for _, d := range tf.docs {
			ids = append(ids, d.ID)
		}
		assert.Contains(t, ids, "core/memory/store/storeengine_test.go")
		_, hash2, err := loadToolFixture(env)
		require.NoError(t, err)
		assert.Equal(t, hash, hash2)
	})
	t.Run("the real repository and the tool grammar of coder next to it", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = acceptRoot(t)
		env.Opts.ToolSeeds, env.Opts.ToolPerKind = []int64{1}, 2
		tf, _, err := loadToolFixture(env)
		require.NoError(t, err)
		assert.Greater(t, len(tf.repo.Go), 100)
		assert.NotEmpty(t, tf.cmds)
		assert.NotEmpty(t, tf.tasks)
		var ids []string
		for _, d := range tf.docs {
			ids = append(ids, d.ID)
		}
		assert.Contains(t, ids, "core/memory/eval/tools.go")
		assert.Contains(t, ids, "core/modalities/llm/batched.go")
	})
	t.Run("no repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, _, err := loadToolFixture(env)
		assert.Error(t, err)
	})
	t.Run("no tool grammar", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		require.NoError(t, os.Remove(env.path(toolFiles[1])))
		_, _, err := loadToolFixture(env)
		var sk *skipError
		require.ErrorAs(t, err, &sk)
		assert.Contains(t, sk.why, "file.tool")
	})
}

func Test_repoFilesWithTests(t *testing.T) {
	t.Run("the files plus the readable test files, sorted", func(t *testing.T) {
		r, err := loadRepo(fakeRepo(t), []string{"core/memory/store"})
		require.NoError(t, err)
		r.TestFile["gone_test.go"] = &GoFile{Rel: "gone_test.go"}
		var rels []string
		for _, f := range repoFilesWithTests(r) {
			rels = append(rels, f.rel)
		}
		assert.Contains(t, rels, "core/memory/store/storeengine_test.go")
		assert.NotContains(t, rels, "gone_test.go")
		assert.IsNonDecreasing(t, rels)
	})
}

func Test_countTrue(t *testing.T) {
	t.Run("the true items", func(t *testing.T) {
		assert.Equal(t, 2, countTrue([]bool{true, false, true}))
		assert.Equal(t, 0, countTrue(nil))
	})
}

func Test_askTools(t *testing.T) {
	t.Run("one scored row per task", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, tf := toolsFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		e, err := env.OpenBrain(pipe, env.FreshDir("ask"))
		require.NoError(t, err)
		defer e.Close()
		tasks := append([]ToolTask{{ID: "k", Kind: "x", Text: "Open it", Knowledge: true}}, tf.tasks[:2]...)
		res := env.NewResult("tools")
		o, err := askTools(context.Background(), env, e, tf.cmds, tasks, "on", res, true)
		require.NoError(t, err)
		assert.Len(t, o.valid, 3)
		assert.Len(t, o.argsAll, 3)
		assert.Len(t, o.argsK, 1)
		assert.Len(t, o.ttft, 3)
		assert.Len(t, res.Rows, 3)
		assert.Equal(t, "on", res.Rows[0]["arm"])
	})
	t.Run("a failing turn", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		e, err := env.OpenBrain(pipe, env.FreshDir("ask"))
		require.NoError(t, err)
		e.Close()
		_, err = askTools(context.Background(), env, e, nil, []ToolTask{{Text: "x"}}, "on", env.NewResult("tools"), true)
		assert.Error(t, err)
	})
}

func Test_recordTools(t *testing.T) {
	t.Run("the rates of an arm", func(t *testing.T) {
		var out strings.Builder
		env := NewEnv(&out)
		res := env.NewResult("tools")
		recordTools(res, "tools.on", "on", &toolOutcome{valid: []bool{true, true}, tool: []bool{true, false}, args: []bool{false, false}, argsK: []bool{true}, ttft: []float64{1, 3}})
		m, ok := metricOf(res, "tools.on.valid")
		require.True(t, ok)
		assert.Equal(t, 1.0, m.Value)
		m, _ = metricOf(res, "tools.on.tool")
		assert.Equal(t, 0.5, m.Value)
		m, _ = metricOf(res, "tools.on.args_knowledge")
		assert.Equal(t, 1, m.N)
		m, _ = metricOf(res, "tools.on.ttft_median_ms")
		assert.Equal(t, 3.0, m.Value, "the upper middle element")
		assert.Contains(t, out.String(), "== on: valid 2/2 tool 1/2 args 0/2 args(knowledge tasks) 1/1")
	})
}

func Test_toolsSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "tools", toolsSuite{}.Name())
	})
}

func Test_toolsSuite_Doc(t *testing.T) {
	t.Run("mentions the grammar", func(t *testing.T) {
		assert.Contains(t, toolsSuite{}.Doc(), "grammar")
	})
}

func Test_toolsSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, toolsSuite{}.NeedsModel())
	})
}

func Test_toolsSuite_Thresholds(t *testing.T) {
	t.Run("judged at n >= 200", func(t *testing.T) {
		ts := toolsSuite{}.Thresholds()
		require.Len(t, ts, 3)
		assert.Equal(t, 200, ts[0].MinN)
	})
}

func Test_toolsSuite_Setup(t *testing.T) {
	t.Run("the frozen tasks", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.ToolPerKind = 1
		fx, tf := toolsFixture(t, env)
		assert.Equal(t, len(tf.tasks), fx.Items)
		assert.Equal(t, len(tf.cmds), fx.Info["commands"])
		assert.NotEmpty(t, fx.Hash)
	})
	t.Run("no repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, err := toolsSuite{}.Setup(context.Background(), env)
		assert.Error(t, err)
	})
}

func Test_toolsSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := toolsSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &toolFixture{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the arms off and on, paired", func(t *testing.T) {
		env, out := modelEnv(t)
		fx, _ := toolsFixture(t, env)
		r, err := toolsSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"tools.off.valid", "tools.on.valid", "tools.on.args", "tools.corpus_tokens"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		var paired int
		for _, row := range r.Rows {
			if row["paired"] == "on vs off" {
				paired++
			}
		}
		assert.Equal(t, 3, paired)
		require.Len(t, r.Checks, 1)
		assert.Equal(t, "tools.on.valid >= tools.off.valid - 0.01", r.Checks[0].Name)
		assert.Contains(t, out.String(), "corpus: ")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, _ := toolsFixture(t, env)
		env.Opts.Data = fileAt(t)
		_, err := toolsSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, _ := toolsFixture(t, env)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := toolsSuite{}.Run(ctx, env, fx)
		assert.Error(t, err)
	})
}

func Test_learnSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "learn", learnSuite{}.Name())
	})
}

func Test_learnSuite_Doc(t *testing.T) {
	t.Run("names the control arms", func(t *testing.T) {
		assert.Contains(t, learnSuite{}.Doc(), "LearnOff")
	})
}

func Test_learnSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, learnSuite{}.NeedsModel())
	})
}

func Test_learnSuite_Thresholds(t *testing.T) {
	t.Run("the gain in items", func(t *testing.T) {
		ts := learnSuite{}.Thresholds()
		require.Len(t, ts, 1)
		assert.Equal(t, "learn.gain_items", ts[0].Metric)
	})
}

func Test_learnSuite_Setup(t *testing.T) {
	t.Run("the tool fixture with the usage phase", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.ToolPerKind, env.Opts.UsageN = 1, 3
		fx, err := learnSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		tf := fx.Data.(*toolFixture)
		assert.Equal(t, min(3, len(tf.train)), fx.Info["usage"])
	})
	t.Run("no repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, err := learnSuite{}.Setup(context.Background(), env)
		assert.Error(t, err)
	})
	t.Run("no usage tasks", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.ToolPerKind = 0
		_, err := learnSuite{}.Setup(context.Background(), env)
		var sk *skipError
		assert.ErrorAs(t, err, &sk)
	})
}

func Test_usageArm(t *testing.T) {
	t.Run("the usage phase and the evaluation of one arm", func(t *testing.T) {
		env, out := modelEnv(t)
		_, tf := toolsFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		res := env.NewResult("learn")
		args, err := usageArm(context.Background(), env, pipe, res, tf, "seed2", false, 9, adapterOn)
		require.NoError(t, err)
		assert.Len(t, args, len(tf.tasks))
		_, ok := metricOf(res, "learn.seed2.args")
		assert.True(t, ok)
		assert.Contains(t, out.String(), "usage phase (seed2): 1 exchanges")
		assert.Equal(t, "", env.AdapterDir, "the adapter settings are reset")
		assert.False(t, env.AdapterOff)
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, tf := toolsFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		_, err = usageArm(context.Background(), env, pipe, env.NewResult("learn"), tf, "full", false, 0, adapterOffArm)
		assert.Error(t, err)
		assert.False(t, env.AdapterOff)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, tf := toolsFixture(t, env)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = usageArm(ctx, env, pipe, env.NewResult("learn"), tf, "full", false, 0, adapterDefault)
		assert.Error(t, err)
	})
}

func Test_learnSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := learnSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &toolFixture{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the arms with an adapter", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.AdapterFrom = t.TempDir()
		fx, _ := toolsFixture(t, env)
		r, err := learnSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"learn.full", "learn.learnoff", "learn.seed2", "learn.adapteroff", "learn.adapter_gain_items", "learn.gain_items", "learn.seed_flips"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		var names []string
		for _, c := range r.Checks {
			names = append(names, c.Name)
			assert.Equal(t, Inconclusive, c.Verdict, "a handful of tasks is below MinN")
		}
		assert.Len(t, names, 2)
	})
	t.Run("without an adapter", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, _ := toolsFixture(t, env)
		r, err := learnSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		_, ok := metricOf(r, "learn.adapteroff")
		assert.False(t, ok)
		assert.Contains(t, strings.Join(r.Notes, " "), "adapter-off arm not run")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, _ := toolsFixture(t, env)
		env.Opts.Data = fileAt(t)
		_, err := learnSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
}
