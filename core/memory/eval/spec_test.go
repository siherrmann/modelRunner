package eval

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_specSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "spec", specSuite{}.Name())
	})
}

func Test_specSuite_Doc(t *testing.T) {
	t.Run("mentions the draft", func(t *testing.T) {
		assert.Contains(t, specSuite{}.Doc(), "speculative brain draft")
	})
}

func Test_specSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, specSuite{}.NeedsModel())
	})
}

func Test_specSuite_Thresholds(t *testing.T) {
	t.Run("lossless and not slower", func(t *testing.T) {
		ts := specSuite{}.Thresholds()
		require.Len(t, ts, 2)
		assert.Equal(t, "spec.identical", ts[0].Metric)
		assert.Equal(t, "spec.speedup", ts[1].Metric)
	})
}

func Test_loadSpecMaterial(t *testing.T) {
	t.Run("fact paragraphs, filler and questions", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		m, hash, err := loadSpecMaterial(env)
		require.NoError(t, err)
		require.NotEmpty(t, m.qs)
		assert.NotEmpty(t, m.facts)
		var goChunk bool
		for _, f := range m.filler {
			goChunk = goChunk || strings.HasPrefix(f, "// core/memory/store/storeengine.go\n")
		}
		assert.True(t, goChunk, "the Go files are filler chunks")
		for _, q := range m.qs {
			var held bool
			for _, p := range m.facts {
				held = held || strings.Contains(p.Text, q.Meta["sentence"])
			}
			assert.True(t, held, q.ID)
		}
		_, hash2, err := loadSpecMaterial(env)
		require.NoError(t, err)
		assert.Equal(t, hash, hash2)
	})
	t.Run("the real repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = repoRoot(t)
		m, _, err := loadSpecMaterial(env)
		require.NoError(t, err)
		assert.NotEmpty(t, m.qs)
		assert.NotEmpty(t, m.facts)
		var goChunk bool
		for _, f := range m.filler {
			goChunk = goChunk || strings.HasPrefix(f, "// core/memory/eval/spec.go\n")
		}
		assert.True(t, goChunk, "the real Go source is filler")
	})
	t.Run("no documents", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		putFile(t, env.Opts.Root, "core/memory/g.go", "package memory\n")
		_, _, err := loadSpecMaterial(env)
		var sk *skipError
		assert.ErrorAs(t, err, &sk)
	})
	t.Run("no material", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, _, err := loadSpecMaterial(env)
		assert.ErrorContains(t, err, "no material")
	})
}

func Test_specMaterial_items(t *testing.T) {
	t.Run("every fact paragraph and filler up to the target", func(t *testing.T) {
		env, _ := modelEnv(t)
		pipe, err := env.Pipe()
		require.NoError(t, err)
		m := &specMaterial{facts: []Para{{Text: "fact one"}, {Text: "fact two"}}, filler: []string{"filler a", "filler b", "filler c"}}
		small := m.items(pipe, 1, 1)
		assert.ElementsMatch(t, []string{"fact one", "fact two"}, small, "the facts are always there")
		all := m.items(pipe, 1<<20, 1)
		assert.Len(t, all, 5)
		assert.Equal(t, all, m.items(pipe, 1<<20, 1), "the order is seeded")
	})
}

func Test_specSuite_Setup(t *testing.T) {
	t.Run("the questions as items", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		fx, err := specSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		m := fx.Data.(*specMaterial)
		assert.Equal(t, len(m.qs), fx.Items)
		assert.Equal(t, len(m.filler), fx.Info["filler"])
	})
	t.Run("no material", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, err := specSuite{}.Setup(context.Background(), env)
		assert.Error(t, err)
	})
}

func Test_specSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := specSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &specMaterial{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("plain and drafted decoding give the same answers", func(t *testing.T) {
		env, out := modelEnv(t)
		fx, err := specSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		r, err := specSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		m, ok := metricOf(r, "spec.identical")
		require.True(t, ok)
		assert.Equal(t, 1.0, m.Value)
		for _, n := range []string{"spec.tok_s_off", "spec.tok_s_brain", "spec.tok_s_default"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		require.Len(t, r.Tables, 1)
		assert.Equal(t, "spec", r.Tables[0].Title)
		var quotes int
		for _, row := range r.Rows {
			if strings.HasPrefix(row["qid"].(string), "quote-") {
				quotes++
			}
		}
		assert.Greater(t, quotes, 0, "the fact paragraphs are asked word for word")
		assert.Contains(t, out.String(), "== spec brain: ")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := specSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		_, err = specSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := specSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = specSuite{}.Run(ctx, env, fx)
		assert.Error(t, err)
	})
}
