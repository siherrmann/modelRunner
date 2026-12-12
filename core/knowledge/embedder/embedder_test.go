package embedder

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/modalities/embed"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeRunner returns one vector per item whose first component is the number of runes of the item (so the prefix is visible) and records every call.
// err, when set, is returned by every call; short drops the last vector of every answer; loaded is what Loaded reports; closed counts Close.
type fakeRunner struct {
	calls  [][]string
	err    error
	short  bool
	loaded bool
	closed int
}

func (f *fakeRunner) CreateEmbedding(_ context.Context, in embed.EmbedInput) (embed.EmbedResult, error) {
	if f.err != nil {
		return embed.EmbedResult{}, f.err
	}
	items := in.Items
	var texts []string
	res := embed.EmbedResult{Dim: 2}
	for _, it := range items {
		texts = append(texts, it.Text)
		res.Embeddings = append(res.Embeddings, []float32{float32(len([]rune(it.Text))), 1})
	}
	if f.short && len(res.Embeddings) > 0 {
		res.Embeddings = res.Embeddings[:len(res.Embeddings)-1]
	}
	f.calls = append(f.calls, texts)
	return res, nil
}
func (f *fakeRunner) Close() error { f.closed++; return nil }

// plainRunner is a runner without a Loaded method.
type plainRunner struct{}

func (plainRunner) CreateEmbedding(context.Context, embed.EmbedInput) (embed.EmbedResult, error) {
	return embed.EmbedResult{}, nil
}
func (plainRunner) Close() error { return nil }

// loadedRunner is a fakeRunner that reports whether it is loaded.
type loadedRunner struct{ fakeRunner }

func (l *loadedRunner) Loaded() bool { return l.loaded }

func Test_prefixOr(t *testing.T) {
	t.Run("EmptyIsTheDefault", func(t *testing.T) {
		assert.Equal(t, "def", prefixOr("", "def"))
	})
	t.Run("NoPrefixIsNone", func(t *testing.T) {
		assert.Equal(t, "", prefixOr(NoPrefix, "def"))
	})
	t.Run("GivenIsKept", func(t *testing.T) {
		assert.Equal(t, "x: ", prefixOr("x: ", "def"))
	})
}

func TestOpen(t *testing.T) {
	t.Run("NeedsDir", func(t *testing.T) {
		_, err := Open(Options{})
		require.Error(t, err)
	})
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := Open(Options{Dir: "m", Platform: "no-such-platform"})
		require.Error(t, err)
	})
	t.Run("LoadsNothing", func(t *testing.T) {
		e, err := Open(Options{Dir: filepath.Join(t.TempDir(), "embeddinggemma-2"), Platform: "cpu"})
		require.NoError(t, err)
		assert.Equal(t, "eg2:embeddinggemma-2", e.Sig())
		assert.False(t, e.Loaded(), "the weights load on first use")
		assert.NoError(t, e.Close())
	})
	t.Run("AutoPlatform", func(t *testing.T) {
		e, err := Open(Options{Dir: "m"})
		require.NoError(t, err)
		assert.False(t, e.Loaded())
		assert.NoError(t, e.Close())
	})
}

func Test_newEmbedder(t *testing.T) {
	t.Run("DefaultsKeepTheSignature", func(t *testing.T) {
		e := newEmbedder(&fakeRunner{}, Options{Dir: filepath.Join("x", "embeddinggemma-2")})
		assert.Equal(t, "eg2:embeddinggemma-2", e.Sig())
		assert.Equal(t, DefaultBatch, e.batch)
		assert.Equal(t, DefaultDim, e.Dim())
	})
	t.Run("CustomPrefixChangesSignature", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m", DocPrefix: NoPrefix, QueryPrefix: "q: "})
		assert.NotEqual(t, "eg2:m", e.Sig())
		_, err := e.Docs(context.Background(), []string{"a"})
		require.NoError(t, err)
		_, err = e.Queries(context.Background(), []string{"b"})
		require.NoError(t, err)
		assert.Equal(t, "a", f.calls[0][0])
		assert.Equal(t, "q: b", f.calls[1][0])
	})
	t.Run("GivenBatch", func(t *testing.T) {
		assert.Equal(t, 3, newEmbedder(&fakeRunner{}, Options{Dir: "m", Batch: 3}).batch)
	})
}

func TestEmbedder_Sig(t *testing.T) {
	t.Run("FolderName", func(t *testing.T) {
		assert.Equal(t, "eg2:m", newEmbedder(&fakeRunner{}, Options{Dir: "/a/m/"}).Sig())
	})
}

func TestEmbedder_Dim(t *testing.T) {
	t.Run("DefaultThenPipeline", func(t *testing.T) {
		e := newEmbedder(&fakeRunner{}, Options{Dir: "m"})
		assert.Equal(t, DefaultDim, e.Dim())
		_, err := e.Docs(context.Background(), []string{"a"})
		require.NoError(t, err)
		assert.Equal(t, 2, e.Dim(), "Dim follows the pipeline")
	})
}

func TestEmbedder_run(t *testing.T) {
	t.Run("Batching", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m", Batch: 2})
		out, err := e.Docs(context.Background(), []string{"a", "b", "c", "d", "e"})
		require.NoError(t, err)
		require.Len(t, out, 5)
		require.Len(t, f.calls, 3)
		assert.Len(t, f.calls[2], 1)
		out, err = e.Docs(context.Background(), nil)
		require.NoError(t, err)
		assert.Empty(t, out)
	})
	t.Run("PipelineError", func(t *testing.T) {
		boom := errors.New("boom")
		e := newEmbedder(&fakeRunner{err: boom}, Options{Dir: "m"})
		_, err := e.run(context.Background(), "", []string{"a"})
		assert.ErrorIs(t, err, boom)
	})
	t.Run("WrongVectorCount", func(t *testing.T) {
		e := newEmbedder(&fakeRunner{short: true}, Options{Dir: "m"})
		_, err := e.run(context.Background(), "", []string{"a", "b"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "1 vectors for 2 texts")
	})
}

func TestEmbedder_Docs(t *testing.T) {
	t.Run("DocumentPrefix", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m"})
		_, err := e.Docs(context.Background(), []string{"a"})
		require.NoError(t, err)
		assert.Equal(t, embed.PrefixDocument+"a", f.calls[0][0])
	})
}

func TestEmbedder_Queries(t *testing.T) {
	t.Run("QueryPrefix", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m"})
		_, err := e.Queries(context.Background(), []string{"b"})
		require.NoError(t, err)
		assert.Equal(t, embed.PrefixSearchQuery+"b", f.calls[0][0])
	})
}

func TestEmbedder_Similar(t *testing.T) {
	t.Run("SimilarityPrefix", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m"})
		_, err := e.Similar(context.Background(), []string{"c"})
		require.NoError(t, err)
		assert.Equal(t, embed.PrefixSentenceSimilar+"c", f.calls[0][0])
	})
}

func TestEmbedder_Warm(t *testing.T) {
	t.Run("EmbedsOneDocument", func(t *testing.T) {
		f := &fakeRunner{}
		e := newEmbedder(f, Options{Dir: "m"})
		require.NoError(t, e.Warm(context.Background()))
		require.Len(t, f.calls, 1)
		assert.Equal(t, embed.PrefixDocument+"warm-up", f.calls[0][0])
	})
	t.Run("Error", func(t *testing.T) {
		boom := errors.New("boom")
		e := newEmbedder(&fakeRunner{err: boom}, Options{Dir: "m"})
		assert.ErrorIs(t, e.Warm(context.Background()), boom)
	})
}

func TestEmbedder_Close(t *testing.T) {
	t.Run("ClosesTheRunner", func(t *testing.T) {
		f := &fakeRunner{}
		require.NoError(t, newEmbedder(f, Options{Dir: "m"}).Close())
		assert.Equal(t, 1, f.closed)
	})
}

func TestEmbedder_Loaded(t *testing.T) {
	t.Run("RunnerWithoutLoaded", func(t *testing.T) {
		assert.False(t, newEmbedder(plainRunner{}, Options{Dir: "m"}).Loaded())
	})
	t.Run("NotLoaded", func(t *testing.T) {
		assert.False(t, newEmbedder(&loadedRunner{}, Options{Dir: "m"}).Loaded())
	})
	t.Run("Loaded", func(t *testing.T) {
		assert.True(t, newEmbedder(&loadedRunner{fakeRunner{loaded: true}}, Options{Dir: "m"}).Loaded())
	})
}

// Runs the EmbeddingGemma 2 folder of the repo cache on the CPU platform (CODER_E2E=1): the vectors have unit length and the question
// about France is closer to the France text than to the other.
func TestRealUnitVectorsAndOrder(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	dir := filepath.Join("..", "..", "..", ".cache", "embeddinggemma-2")
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		t.Skipf("%s not in .cache", dir)
	}
	e, err := Open(Options{Platform: "cpu", Dir: dir})
	require.NoError(t, err)
	defer e.Close()
	ctx := context.Background()
	d, err := e.Docs(ctx, []string{"Paris is the capital of France.", "Bananas are rich in potassium."})
	require.NoError(t, err)
	q, err := e.Queries(ctx, []string{"What is the capital of France?"})
	require.NoError(t, err)
	require.Len(t, d, 2)
	require.Len(t, q, 1)
	assert.Equal(t, 768, e.Dim())
	dot := func(a, b []float32) (s float64) {
		for i := range a {
			s += float64(a[i]) * float64(b[i])
		}
		return
	}
	assert.InDelta(t, 1, dot(d[0], d[0]), 1e-3)
	assert.Greater(t, dot(q[0], d[0]), dot(q[0], d[1]))
}
