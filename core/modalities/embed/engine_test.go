package embed

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/media/image"
)

// requireCheckpoint returns the all-MiniLM-L6-v2 checkpoint of the repository's .cache folder. It skips unless
// CODER_E2E=1 (a real checkpoint is loaded) and when the checkpoint is missing.
func requireCheckpoint(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	const dir = "../../../.cache/grapher-models/all-MiniLM-L6-v2"
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no checkpoint at %s: %v", dir, err)
	}
	return dir
}

// vecNorm returns the Euclidean norm of v.
func vecNorm(v []float32) float64 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return math.Sqrt(s)
}

func TestNewEmbedPipeline(t *testing.T) {
	t.Run("stores platform and model path without loading", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, "some/dir")
		require.NotNil(t, p)
		assert.Equal(t, gpuer.PLATFORM_CPU, p.Platform)
		assert.Equal(t, "some/dir", p.ModelPath)
		assert.Nil(t, p.g)
		assert.Nil(t, p.model)
		assert.Nil(t, p.gemma)
	})

	t.Run("empty path is accepted and fails on first use", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_AUTO, "")
		require.NotNil(t, p)
		assert.Empty(t, p.ModelPath)
	})
}

func TestEmbedPipeline_Load(t *testing.T) {
	t.Run("no model path errors", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, "")
		assert.ErrorContains(t, p.Load(nil), "no model path")
		assert.Nil(t, p.g)
	})

	t.Run("unsupported platform errors", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.Platform(999), "dir")
		assert.ErrorContains(t, p.Load(nil), "initialize platform")
		assert.Nil(t, p.g)
	})

	t.Run("loads a BERT-family checkpoint", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer p.Close()
		require.NoError(t, p.Load(nil))
		assert.NotNil(t, p.model)
		assert.NotNil(t, p.g)
		assert.Nil(t, p.gemma)
	})

	t.Run("forwards the do_lower_case override to the tokenizer", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer p.Close()
		off := false
		require.NoError(t, p.Load(&off))
		ids, err := p.model.TokenizeRaw("HELLO")
		require.NoError(t, err)
		require.Len(t, ids, 1)
		assert.EqualValues(t, 1, ids[0], "with lower-casing forced off HELLO is unknown")
	})

	t.Run("loads an EmbeddingGemma 2 checkpoint", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{}))
		defer p.Close()
		require.NoError(t, p.Load(nil))
		assert.NotNil(t, p.gemma)
		assert.NotNil(t, p.g)
		assert.Nil(t, p.model)
	})

	t.Run("is idempotent once loaded", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{}))
		defer p.Close()
		require.NoError(t, p.Load(nil))
		g, ge := p.g, p.gemma
		require.NoError(t, p.Load(nil))
		assert.Same(t, g, p.g)
		assert.Same(t, ge, p.gemma)
	})

	t.Run("a broken EmbeddingGemma 2 checkpoint errors and leaves nothing loaded", func(t *testing.T) {
		dir := synthGemma2Dir(t, synthOpts{})
		require.NoError(t, os.Remove(filepath.Join(dir, "model.safetensors")))
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, dir)
		assert.Error(t, p.Load(nil))
		assert.Nil(t, p.g)
		assert.Nil(t, p.gemma)
	})

	t.Run("a missing BERT checkpoint errors and leaves nothing loaded", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, filepath.Join(t.TempDir(), "nope"))
		assert.Error(t, p.Load(nil))
		assert.Nil(t, p.g)
		assert.Nil(t, p.model)
	})
}

func TestEmbedPipeline_CreateEmbedding(t *testing.T) {
	t.Run("no model path errors", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, "")
		_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}})
		assert.ErrorContains(t, err, "no model path")
	})

	t.Run("empty input errors before loading", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, "")
		for _, in := range []EmbedInput{{Texts: []string{}}, {}, {Items: []EmbedItem{}}} {
			_, err := pipe.CreateEmbedding(context.Background(), in)
			assert.ErrorContains(t, err, "no input text")
		}
		assert.Nil(t, pipe.g, "nothing was loaded")
	})

	t.Run("a negative dimension errors before loading", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, "")
		_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"a"}, Dim: -1})
		assert.ErrorContains(t, err, "negative dimension")
		assert.Nil(t, pipe.g, "nothing was loaded")
	})

	t.Run("Matryoshka dimension", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer pipe.Close()

		t.Run("truncates to the first components and normalizes again", func(t *testing.T) {
			full, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello world"}})
			require.NoError(t, err)
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello world"}, Dim: 2})
			require.NoError(t, err)
			assert.Equal(t, 2, out.Dim)
			require.Len(t, out.Embeddings[0], 2)
			assert.InDelta(t, 1, vecNorm(out.Embeddings[0]), 1e-4)
			want := append([]float32(nil), full.Embeddings[0][:2]...)
			l2Normalize(want)
			assert.InDeltaSlice(t, want, out.Embeddings[0], 1e-6)
		})

		t.Run("the full width keeps the vector", func(t *testing.T) {
			full, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}})
			require.NoError(t, err)
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}, Dim: full.Dim})
			require.NoError(t, err)
			assert.InDeltaSlice(t, full.Embeddings[0], out.Embeddings[0], 1e-6)
		})

		t.Run("a dimension wider than the checkpoint errors", func(t *testing.T) {
			_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}, Dim: LOAD_TEST_HIDDEN_DIM + 1})
			assert.ErrorContains(t, err, "wider than")
		})
	})

	t.Run("BERT-family checkpoint", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer pipe.Close()

		t.Run("single string gives one L2-normalized vector", func(t *testing.T) {
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello world"}})
			require.NoError(t, err)
			require.Len(t, out.Embeddings, 1)
			assert.Equal(t, LOAD_TEST_HIDDEN_DIM, out.Dim)
			assert.Len(t, out.Embeddings[0], out.Dim)
			assert.InDelta(t, 1, vecNorm(out.Embeddings[0]), 1e-4)
		})

		t.Run("batch keeps input order and reuses the loaded model", func(t *testing.T) {
			g, m := pipe.g, pipe.model
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello", "world", "hello"}})
			require.NoError(t, err)
			require.Len(t, out.Embeddings, 3)
			assert.Equal(t, out.Embeddings[0], out.Embeddings[2], "same text, same vector")
			assert.NotEqual(t, out.Embeddings[0], out.Embeddings[1])
			assert.Same(t, g, pipe.g)
			assert.Same(t, m, pipe.model)
		})

		t.Run("explicit EmbedInput with a do_lower_case override", func(t *testing.T) {
			lower := true
			res, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}, DoLowerCase: &lower})
			require.NoError(t, err)
			assert.Len(t, res.Embeddings, 1)
		})

		t.Run("media items need an EmbeddingGemma 2 checkpoint", func(t *testing.T) {
			_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Items: []EmbedItem{EmbedItem{Text: "hello"}}})
			assert.ErrorContains(t, err, "need an EmbeddingGemma 2 checkpoint")
		})

		t.Run("cancelled context stops the batch", func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			_, err := pipe.CreateEmbedding(ctx, EmbedInput{Texts: []string{"hello", "world"}})
			assert.ErrorIs(t, err, context.Canceled)
		})
	})

	t.Run("EmbeddingGemma 2 checkpoint", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{Vision: true, Audio: true}))
		defer pipe.Close()

		t.Run("string input", func(t *testing.T) {
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello world"}})
			require.NoError(t, err)
			require.Len(t, out.Embeddings, 1)
			assert.Equal(t, synthEmbDim, out.Dim)
			assert.InDelta(t, 1, vecNorm(out.Embeddings[0]), 1e-4)
		})

		t.Run("texts come before items, one vector each", func(t *testing.T) {
			res, err := pipe.CreateEmbedding(context.Background(), EmbedInput{
				Texts: []string{"hello", "world"},
				Items: []EmbedItem{{Text: "a x"}, {Images: []*image.ImageTensor{synthImage(3, 8, 8)}}, {Audio: [][]float32{synthPCM(8000)}}},
			})
			require.NoError(t, err)
			out := res
			require.Len(t, out.Embeddings, 5)
			single, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}})
			require.NoError(t, err)
			assert.Equal(t, single.Embeddings[0], out.Embeddings[0])
			for i, v := range out.Embeddings {
				assert.InDelta(t, 1, vecNorm(v), 1e-4, "vector %d", i)
			}
		})

		t.Run("single EmbedItem and item slices", func(t *testing.T) {
			res, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Items: []EmbedItem{EmbedItem{Text: "hello"}}})
			require.NoError(t, err)
			assert.Len(t, res.Embeddings, 1)
			res, err = pipe.CreateEmbedding(context.Background(), EmbedInput{Items: []EmbedItem{{Text: "a"}, {Text: "b"}}})
			require.NoError(t, err)
			assert.Len(t, res.Embeddings, 2)
		})

		t.Run("item errors are reported with their index", func(t *testing.T) {
			_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Items: []EmbedItem{{Text: "a"}, {Text: "<|image|>"}}})
			assert.ErrorContains(t, err, "embed: input 1:")
		})

		t.Run("cancelled context stops the batch", func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			_, err := pipe.CreateEmbedding(ctx, EmbedInput{Texts: []string{"hello"}})
			assert.ErrorIs(t, err, context.Canceled)
		})
	})

	t.Run("a CreateEmbedding after Close reloads the model", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{}))
		defer pipe.Close()
		first, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}})
		require.NoError(t, err)
		require.NoError(t, pipe.Close())
		second, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello"}})
		require.NoError(t, err)
		assert.Equal(t, first, second)
	})

	t.Run("real all-MiniLM-L6-v2 checkpoint matches PyTorch", func(t *testing.T) {
		dir := requireCheckpoint(t)

		refBytes, err := os.ReadFile(dir + "/reference_output.json")
		require.NoError(t, err)
		var ref struct {
			Sentence     string    `json:"sentence"`
			L2Normalized []float64 `json:"l2_normalized"`
		}
		require.NoError(t, json.Unmarshal(refBytes, &ref))

		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, dir)
		defer pipe.Close()

		t.Run("single string input", func(t *testing.T) {
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{ref.Sentence}})
			require.NoError(t, err)
			require.Len(t, out.Embeddings, 1)
			assert.Equal(t, 384, out.Dim)

			got := out.Embeddings[0]
			assert.InDelta(t, 1.0, vecNorm(got), 1e-4)

			want := make([]float32, len(ref.L2Normalized))
			for i, v := range ref.L2Normalized {
				want[i] = float32(v)
			}
			assert.InDeltaSlice(t, want, got, 1e-4)
		})

		t.Run("batch input reuses the loaded model", func(t *testing.T) {
			out, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{"hello world", "goodbye world"}})
			require.NoError(t, err)
			require.Len(t, out.Embeddings, 2)
			assert.NotEqual(t, out.Embeddings[0], out.Embeddings[1])
		})

		t.Run("empty input errors", func(t *testing.T) {
			_, err := pipe.CreateEmbedding(context.Background(), EmbedInput{Texts: []string{}})
			assert.Error(t, err)
		})

	})
}

func TestEmbedPipeline_embed(t *testing.T) {
	t.Run("embeds texts on a loaded BERT-family checkpoint at the full width", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer pipe.Close()
		require.NoError(t, pipe.Load(nil))
		out, err := pipe.embed(context.Background(), EmbedInput{Texts: []string{"hello", "world"}, Dim: 2})
		require.NoError(t, err)
		require.Len(t, out.Embeddings, 2)
		assert.Equal(t, LOAD_TEST_HIDDEN_DIM, out.Dim)
	})

	t.Run("items on a BERT-family checkpoint error", func(t *testing.T) {
		pipe := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		defer pipe.Close()
		require.NoError(t, pipe.Load(nil))
		_, err := pipe.embed(context.Background(), EmbedInput{Items: []EmbedItem{{Text: "a"}}})
		assert.ErrorContains(t, err, "need an EmbeddingGemma 2 checkpoint")
	})
}

func Test_l2Normalize(t *testing.T) {
	tests := []struct {
		name string
		in   []float32
		want []float32
	}{
		{"3-4-5 triangle", []float32{3, 4}, []float32{0.6, 0.8}},
		{"negative components", []float32{-3, 4}, []float32{-0.6, 0.8}},
		{"already unit length", []float32{1, 0, 0}, []float32{1, 0, 0}},
		{"zero vector is left untouched", []float32{0, 0, 0}, []float32{0, 0, 0}},
		{"empty vector", []float32{}, []float32{}},
		{"single value", []float32{-7}, []float32{-1}},
		{"large magnitudes do not overflow", []float32{3e30, 4e30}, []float32{0.6, 0.8}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v := append([]float32(nil), tc.in...)
			l2Normalize(v)
			assert.InDeltaSlice(t, tc.want, v, 1e-6)
		})
	}

	t.Run("result has unit norm", func(t *testing.T) {
		v := []float32{1, 2, 3, 4, 5, 6, 7}
		l2Normalize(v)
		assert.InDelta(t, 1, vecNorm(v), 1e-6)
	})
}

func TestEmbedPipeline_Close(t *testing.T) {
	t.Run("closing an unused pipeline is fine", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, "dir")
		assert.NoError(t, p.Close())
	})

	t.Run("releases a loaded BERT model", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthesizeLoadTestCheckpointDir(t))
		require.NoError(t, p.Load(nil))
		require.NoError(t, p.Close())
		assert.Nil(t, p.model)
		assert.Nil(t, p.g)
	})

	t.Run("releases a loaded EmbeddingGemma 2 model", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, p.Load(nil))
		require.NoError(t, p.Close())
		assert.Nil(t, p.gemma)
		assert.Nil(t, p.g)
	})

	t.Run("closing twice is fine", func(t *testing.T) {
		p := NewEmbedPipeline(gpuer.PLATFORM_CPU, synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, p.Load(nil))
		require.NoError(t, p.Close())
		assert.NoError(t, p.Close())
	})
}
