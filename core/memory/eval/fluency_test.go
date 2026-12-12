package eval

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func Test_fluencySuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "fluency", fluencySuite{}.Name())
	})
}

func Test_fluencySuite_Doc(t *testing.T) {
	t.Run("mentions Paris", func(t *testing.T) {
		assert.Contains(t, fluencySuite{}.Doc(), "Paris")
	})
}

func Test_fluencySuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, fluencySuite{}.NeedsModel())
	})
}

func Test_fluencySuite_Thresholds(t *testing.T) {
	t.Run("Paris and fluent from one answer", func(t *testing.T) {
		ts := fluencySuite{}.Thresholds()
		require.Len(t, ts, 2)
		assert.Equal(t, "fluency.main_paris", ts[0].Metric)
		assert.Equal(t, "fluency.main_fluent", ts[1].Metric)
	})
}

func Test_fluencySuite_Setup(t *testing.T) {
	t.Run("one item, the LLaMA model in the info", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Llama = "x.gguf"
		fx, err := fluencySuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, 1, fx.Items)
		assert.Equal(t, "x.gguf", fx.Info["llama"])
		assert.Equal(t, HashOf("fluency", fluencyPrompt, "16", "greedy"), fx.Hash)
	})
}

func Test_fluencyAsk(t *testing.T) {
	t.Run("a greedy completion", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		a, err := fluencyAsk(context.Background(), pipe)
		require.NoError(t, err)
		b, err := fluencyAsk(context.Background(), pipe)
		require.NoError(t, err)
		assert.Equal(t, a, b, "greedy decoding is deterministic")
	})
	t.Run("a canceled context", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = fluencyAsk(ctx, pipe)
		assert.Error(t, err)
	})
}

// checkOf returns the check called name of r.
func checkOf(t *testing.T, r *Result, name string) Check {
	t.Helper()
	for _, c := range r.Checks {
		if c.Name == name {
			return c
		}
	}
	require.Failf(t, "check missing", "%s not in %v", name, r.Checks)
	return Check{}
}

func Test_fluencySuite_Run(t *testing.T) {
	const llama = "LLaMA-family text smoke test"
	t.Run("without a model", func(t *testing.T) {
		_, err := fluencySuite{}.Run(context.Background(), NewEnv(nil), Fixture{})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("no LLaMA model", func(t *testing.T) {
		env, _ := modelEnv(t)
		r, err := fluencySuite{}.Run(context.Background(), env, Fixture{})
		require.NoError(t, err)
		_, ok := metricOf(r, "fluency.main_paris")
		assert.True(t, ok)
		assert.Equal(t, Skipped, checkOf(t, r, llama).Verdict)
		assert.Contains(t, checkOf(t, r, llama).Note, "no --llama")
	})
	t.Run("the LLaMA model below the root is missing", func(t *testing.T) {
		env, _ := modelEnv(t)
		env.Opts.Llama = "models/llama.gguf"
		r, err := fluencySuite{}.Run(context.Background(), env, Fixture{})
		require.NoError(t, err)
		assert.Contains(t, checkOf(t, r, llama).Note, filepath.Join(env.Opts.Root, "models/llama.gguf")+" not found")
	})
	t.Run("no loader for the LLaMA model", func(t *testing.T) {
		env, _ := modelEnv(t)
		_, err := env.Pipe()
		require.NoError(t, err)
		env.Load = nil
		env.Opts.Llama = env.Model
		r, err := fluencySuite{}.Run(context.Background(), env, Fixture{})
		require.NoError(t, err)
		assert.Contains(t, checkOf(t, r, llama).Note, "no model loader")
	})
	t.Run("the LLaMA model answers", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.Llama = env.Model
		r, err := fluencySuite{}.Run(context.Background(), env, Fixture{})
		require.NoError(t, err)
		_, ok := metricOf(r, "fluency.llama_fluent")
		assert.True(t, ok)
		_, ok = metricOf(r, "fluency.llama_paris")
		assert.True(t, ok)
		assert.Contains(t, []Verdict{Pass, Fail}, checkOf(t, r, llama+": fluent English answer").Verdict)
		assert.Len(t, r.Rows, 2)
		assert.Contains(t, out.String(), "LLaMA-family model: ")
	})
	t.Run("the LLaMA model cannot be loaded", func(t *testing.T) {
		env, _ := modelEnv(t)
		load := env.Load
		env.Load = func(p string, slots int) (*llm.ModelRunner, error) {
			if slots == 512 {
				return nil, errors.New("no such model")
			}
			return load(p, slots)
		}
		env.Opts.Llama = env.Model
		_, err := fluencySuite{}.Run(context.Background(), env, Fixture{})
		assert.ErrorContains(t, err, "no such model")
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := fluencySuite{}.Run(ctx, env, Fixture{})
		assert.Error(t, err)
	})
}

func Test_b2i(t *testing.T) {
	t.Run("true is one", func(t *testing.T) {
		assert.Equal(t, 1, b2i(true))
	})
	t.Run("false is zero", func(t *testing.T) {
		assert.Equal(t, 0, b2i(false))
	})
}
