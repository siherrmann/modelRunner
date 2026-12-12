package embed

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

// realGemma2Dir returns the real EmbeddingGemma 2 checkpoint, see requireRealGemma2.
func realGemma2Dir(t *testing.T) string {
	t.Helper()
	requireRealGemma2(t)
	return gemma2CkptDir
}
func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(na*nb)
}

func batchTexts() []string {
	long := PrefixDocument
	for i := 0; i < 200; i++ { // > 513 tokens: exercises the sliding-window mask
		long += "alpha beta gamma delta "
	}
	very := PrefixDocument
	for i := 0; i < 700; i++ { // ~4300 tokens: longer than the default 4096-token batch, gets a batch of its own
		very += "alpha beta gamma delta epsilon zeta eta theta "
	}
	return []string{
		PrefixDocument + "func (s *Store) Open(path string) error {\n\treturn nil\n}\n",
		PrefixSearchQuery + "which function opens the database connection",
		PrefixDocument + "The capital of France is Paris.",
		"x",
		PrefixDocument + "func (s *Store) Open(path string) error {\n\treturn nil\n}\n", // duplicate
		long,
		very,
	}
}

// TestGemma2BatchPlatformsAgree embeds the same texts (mixed lengths, a duplicate, a >513 token sliding-window text and
// a >4096 token text) on the CPU platform and on the GPU platform and requires cosine >= 0.999 per text. The CPU
// path is itself held to the PyTorch reference in TestGemma2Embedder_Embed.
func TestGemma2BatchPlatformsAgree(t *testing.T) {
	dir := realGemma2Dir(t)
	texts := batchTexts()

	cpu := NewEmbedPipeline(gpuer.PLATFORM_CPU, dir)
	defer cpu.Close()
	ref, err := cpu.CreateEmbedding(context.Background(), EmbedInput{Texts: texts})
	require.NoError(t, err)
	require.Equal(t, len(texts)-1, cpu.LastStats.Unique, "the duplicate must be embedded once")

	gpu := NewEmbedPipeline(gpuer.PLATFORM_AUTO, dir)
	defer gpu.Close()
	got, err := gpu.CreateEmbedding(context.Background(), EmbedInput{Texts: texts})
	if err != nil {
		t.Skipf("no GPU platform with a batched implementation here: %v", err)
	}
	if gpu.g.Driver.Name() == "cpu" {
		t.Skip("platform auto resolved to the cpu")
	}
	t.Logf("platform %s: %d items, %d unique, %d batches", gpu.g.Driver.Name(), gpu.LastStats.Items, gpu.LastStats.Unique, gpu.LastStats.Batches)

	r, g := ref, got
	require.Equal(t, r.Dim, g.Dim)
	for i := range texts {
		c := cosine(r.Embeddings[i], g.Embeddings[i])
		t.Logf("text %d: cosine %.7f", i, c)
		require.GreaterOrEqual(t, c, 0.999, "text %d", i)
	}
	require.Equal(t, g.Embeddings[0], g.Embeddings[4])
}

// TestGemma2BatchInvariance: a text embeds to the same vector alone and inside a mixed batch (CPU, real weights).
func TestGemma2BatchInvariance(t *testing.T) {
	dir := realGemma2Dir(t)
	texts := batchTexts()[:6]
	p := NewEmbedPipeline(gpuer.PLATFORM_CPU, dir)
	defer p.Close()
	all, err := p.CreateEmbedding(context.Background(), EmbedInput{Texts: texts})
	require.NoError(t, err)
	for _, i := range []int{1, 3, 5} {
		one, err := p.CreateEmbedding(context.Background(), EmbedInput{Texts: texts[i : i+1]})
		require.NoError(t, err)
		require.GreaterOrEqual(t, cosine(all.Embeddings[i], one.Embeddings[0]), 0.99999, "text %d", i)
	}
}

// the shape buckets: tokens round up to the granularity, sequences to a power of two that leaves room for the
// padding sequence; the tile count covers the worst case of every sequence needing its own partial tile.
func TestEgPad(t *testing.T) {
	for _, c := range []struct{ T, S, capS int }{{100, 3, 2049}, {4096, 40, 2049}, {4090, 7, 2049}, {17, 1, 2049}, {5000, 2000, 2049}, {33, 12, 13}} {
		sh := egPad(c.T, c.S, c.capS)
		assert.GreaterOrEqual(t, sh.T, c.T)
		assert.Less(t, sh.T-c.T, egTokGran)
		assert.Equal(t, 0, sh.T%egTokGran)
		assert.GreaterOrEqual(t, sh.S, c.S+1, "room for the padding sequence")
		assert.LessOrEqual(t, sh.S, c.capS)
		// a batch of c.S sequences summing to c.T tokens (+ one padding sequence) needs at most this many tiles
		assert.LessOrEqual(t, c.T/16+c.S+1, sh.tiles()+1)
	}
}

func TestEgStructLayout(t *testing.T) {
	sh := egShape{T: 4096, S: 64}
	l := egStructLayout(sh)
	assert.Equal(t, int64(0), l.ids)
	assert.Equal(t, int64(4096*4), l.pos)
	assert.Equal(t, int64(2*4096*4), l.seqStart)
	assert.Equal(t, l.seqStart+64*4, l.seqLen)
	assert.Equal(t, l.seqLen+64*4, l.tok0)
	R := int64(sh.tiles()) * 4
	assert.Equal(t, l.tok0+R, l.cnt)
	assert.Equal(t, l.cnt+R, l.ss)
	assert.Equal(t, l.ss+R, l.sl)
	assert.Equal(t, l.sl+R, l.total)
	// a smaller shape's layout fits inside the capacity layout (the buffer is sized for the largest shape)
	assert.LessOrEqual(t, egStructLayout(egShape{T: 2048, S: 32}).total, l.total)
}

// synthetic checkpoint (CPU, tiny): batching behaviour that does not depend on real weights.
func TestGemma2BatchSynthetic(t *testing.T) {
	g := newCPUGpuer(t)
	e, err := newGemma2Embedder(g, synthGemma2Dir(t, synthOpts{}))
	require.NoError(t, err)
	defer e.Close()
	ctx := context.Background()

	items := []EmbedItem{{Text: "hello world"}, {Text: "a b c d e"}, {Text: "hello world"}, {Text: ""}, {Text: strings.Repeat("hello world ", 40)}}

	t.Run("dedup, order and batch size", func(t *testing.T) {
		out, st, err := e.EmbedBatch(ctx, items, 0)
		require.NoError(t, err)
		require.Len(t, out, len(items))
		assert.Equal(t, 4, st.Unique)
		assert.Equal(t, out[0], out[2])
		assert.NotEqual(t, out[0], out[1])
		// a tiny batch limit splits the work into several batches (the long text exceeds it and runs alone); same vectors
		small, st2, err := e.EmbedBatch(ctx, items, 16)
		require.NoError(t, err)
		assert.Greater(t, st2.Batches, st.Batches)
		for i := range items {
			assert.GreaterOrEqual(t, cosine(out[i], small[i]), 0.999999, "item %d", i)
		}
	})

	t.Run("each item alone equals the batched result", func(t *testing.T) {
		out, _, err := e.EmbedBatch(ctx, items, 0)
		require.NoError(t, err)
		for i, it := range items {
			one, err := e.Embed(it)
			require.NoError(t, err)
			assert.GreaterOrEqual(t, cosine(out[i], one), 0.999999, "item %d", i)
		}
	})

	t.Run("a canceled context stops the run", func(t *testing.T) {
		c, cancel := context.WithCancel(ctx)
		cancel()
		_, _, err := e.EmbedBatch(c, items, 0)
		require.ErrorIs(t, err, context.Canceled)
	})

	t.Run("an input beyond the per-input limit is a clear error", func(t *testing.T) {
		_, _, err := e.EmbedBatch(ctx, []EmbedItem{{Text: strings.Repeat("hello ", maxItemTokens+10)}}, 0)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "at most")
	})
}
