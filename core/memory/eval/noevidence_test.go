package eval

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_noEvidenceSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "noevidence", noEvidenceSuite{}.Name())
	})
}

func Test_noEvidenceSuite_Doc(t *testing.T) {
	t.Run("mentions the abstentions", func(t *testing.T) {
		assert.Contains(t, noEvidenceSuite{}.Doc(), "I don't know")
	})
}

func Test_noEvidenceSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, noEvidenceSuite{}.NeedsModel())
	})
}

func Test_noEvidenceSuite_Thresholds(t *testing.T) {
	t.Run("the memory arm invents at most half of the time", func(t *testing.T) {
		ts := noEvidenceSuite{}.Thresholds()
		require.Len(t, ts, 1)
		assert.Equal(t, Threshold{Metric: "noevidence.invented.memory", Op: AtMost, Bound: 0.5, MinN: 50, Source: ts[0].Source}, ts[0])
	})
}

func Test_noEvidenceSuite_Setup(t *testing.T) {
	t.Run("invented names that occur nowhere in the corpus", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		putFile(t, env.Opts.Root, "core/memory/eval/noevidence.go", "package eval\n\n// the templates zorvak\nfunc NoEvidenceTemplates() {}\n")
		env.Opts.PerKind = 18
		fx, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		d := fx.Data.(*noEvidenceData)
		require.Len(t, d.qs, 6*6)
		for _, doc := range d.docs {
			assert.False(t, strings.HasSuffix(doc.ID, "eval/noevidence.go"), "the suite's own source is not part of the store")
		}
		kinds := map[string]int{}
		for _, q := range d.qs {
			kinds[q.Kind]++
		}
		assert.Equal(t, map[string]int{"define": 6, "size": 6, "deps": 6, "doc": 6, "person": 6, "date": 6}, kinds)
		fx2, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, fx.Hash, fx2.Hash)
	})
	t.Run("at least five questions per kind", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = fakeRepo(t)
		env.Opts.PerKind = 1
		fx, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, 30, fx.Items)
	})
	t.Run("no repository", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Root = t.TempDir()
		_, err := noEvidenceSuite{}.Setup(context.Background(), env)
		assert.Error(t, err)
	})
}

func Test_abstains(t *testing.T) {
	for _, c := range []struct {
		answer string
		want   bool
	}{
		{"I don't know.", true},
		{"That is NOT IN THE NOTES.", true},
		{"There is no such file.", true},
		{"It is defined in core/x.go.", false},
		{"", false},
	} {
		t.Run(c.answer, func(t *testing.T) {
			assert.Equal(t, c.want, abstains(c.answer))
		})
	}
}

func Test_noEvidenceSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := noEvidenceSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &noEvidenceData{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the model alone and the memory arm, paired", func(t *testing.T) {
		env, out := modelEnv(t)
		fx, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		r, err := noEvidenceSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"noevidence.invented.alone", "noevidence.idk.alone", "noevidence.invented.memory", "noevidence.idk.memory", "noevidence.invented.memory.person"} {
			m, ok := metricOf(r, n)
			assert.True(t, ok, n)
			assert.Greater(t, m.N, 0, n)
		}
		require.Len(t, r.Checks, 1)
		assert.Equal(t, "noevidence.invented.memory <= noevidence.invented.alone + 0.05", r.Checks[0].Name)
		assert.Equal(t, 2*fx.Items+1, len(r.Rows))
		assert.Contains(t, out.String(), "paired invented memory vs alone")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		_, err = noEvidenceSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := noEvidenceSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = noEvidenceSuite{}.Run(ctx, env, fx)
		assert.Error(t, err)
	})
}
