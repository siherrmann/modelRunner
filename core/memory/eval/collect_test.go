package eval

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/brain"
)

// collectBrain opens a fresh memory of the tiny model of env.
func collectBrain(t *testing.T, env *Env) *brain.Endless {
	t.Helper()
	pipe, err := env.Pipe()
	require.NoError(t, err)
	e, err := env.OpenBrain(pipe, env.FreshDir("collect"))
	require.NoError(t, err)
	t.Cleanup(func() { e.Close() })
	return e
}

func TestCollectUsage(t *testing.T) {
	t.Run("ingest and answer the usage tasks of the default user", func(t *testing.T) {
		env, out := modelEnv(t)
		env.Opts.ToolPerKind = 2
		e := collectBrain(t, env)
		rep, err := CollectUsage(context.Background(), env, e, CollectOptions{N: 26})
		require.NoError(t, err)
		assert.Equal(t, 26, rep.Asked)
		assert.LessOrEqual(t, rep.Verified, rep.Valid)
		assert.Greater(t, rep.Docs, 0)
		assert.Greater(t, rep.Tokens, int64(0))
		assert.Contains(t, out.String(), "own units of dev: ")
		assert.Contains(t, out.String(), "  25/26 tasks: ")
	})
	t.Run("without the ingest, another user and seed", func(t *testing.T) {
		env, out := modelEnv(t)
		e := collectBrain(t, env)
		rep, err := CollectUsage(context.Background(), env, e, CollectOptions{User: "alice", N: 2, Seed0: 7, SkipIngest: true})
		require.NoError(t, err)
		assert.Equal(t, 2, rep.Asked)
		assert.Equal(t, 0, rep.Docs)
		assert.NotContains(t, out.String(), "global corpus")
	})
	t.Run("no repository", func(t *testing.T) {
		env, _ := modelEnv(t)
		e := collectBrain(t, env)
		env.Opts.Root = t.TempDir()
		_, err := CollectUsage(context.Background(), env, e, CollectOptions{N: 1})
		assert.Error(t, err)
	})
	t.Run("a canceled ingest", func(t *testing.T) {
		env, _ := modelEnv(t)
		e := collectBrain(t, env)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := CollectUsage(ctx, env, e, CollectOptions{N: 1})
		assert.Error(t, err)
	})
	t.Run("a canceled turn", func(t *testing.T) {
		env, _ := modelEnv(t)
		e := collectBrain(t, env)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := CollectUsage(ctx, env, e, CollectOptions{N: 1, SkipIngest: true})
		assert.Error(t, err)
	})
}
