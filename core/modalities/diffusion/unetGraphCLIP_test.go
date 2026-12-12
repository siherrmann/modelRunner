package diffusion

import (
	"math/rand"
	"testing"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCLIPTextEncoder_buildCompiledCLIP(t *testing.T) {
	t.Run("compiles a region with distinct input and output tensors", func(t *testing.T) {
		clip := newTestCLIP(t)
		entry, err := clip.buildCompiledCLIP()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, entry)
		defer entry.g.ReleasePools(clip.Driver)
		assert.NotNil(t, entry.g)
		assert.NotEqual(t, entry.in, entry.out)
	})

	t.Run("every build is an independent region", func(t *testing.T) {
		clip := newTestCLIP(t)
		a, err := clip.buildCompiledCLIP()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer a.g.ReleasePools(clip.Driver)
		b, err := clip.buildCompiledCLIP()
		require.NoError(t, err)
		defer b.g.ReleasePools(clip.Driver)
		assert.NotSame(t, a, b)
		assert.NotSame(t, a.g, b.g)
	})

	t.Run("a missing math engine cannot host the graph", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Engine = nil
		_, err := clip.buildCompiledCLIP()
		assert.ErrorContains(t, err, "Module()")
	})
}

func TestCLIPTextEncoder_runCLIPGraph(t *testing.T) {
	n := CLIP_SEQ_LEN * CLIP_EMB_DIM

	t.Run("returns a fresh 77x768 buffer and caches the compiled region", func(t *testing.T) {
		clip := newTestCLIP(t)
		in, err := clip.gpuCtx().AllocBuf(int64(n * 4))
		require.NoError(t, err)
		defer clip.FreeBufForTest(in)
		devWrite(t, clip.Driver, in, seq(n, -1, 0.0001))

		out, err := clip.runCLIPGraph(in)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, out)
		defer clip.FreeBufForTest(out)
		assert.NotNil(t, clip.graphCache.entry)
		assert.True(t, allFinite(devRead(t, clip.Driver, out, n)))
	})

	t.Run("repeated runs reuse the region and give identical output", func(t *testing.T) {
		clip := newTestCLIP(t)
		in, err := clip.gpuCtx().AllocBuf(int64(n * 4))
		require.NoError(t, err)
		defer clip.FreeBufForTest(in)
		devWrite(t, clip.Driver, in, seq(n, 0, 0.0002))

		a, err := clip.runCLIPGraph(in)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer clip.FreeBufForTest(a)
		first := clip.graphCache.entry
		b, err := clip.runCLIPGraph(in)
		require.NoError(t, err)
		defer clip.FreeBufForTest(b)
		assert.Same(t, first, clip.graphCache.entry)
		assert.Equal(t, devRead(t, clip.Driver, a, n), devRead(t, clip.Driver, b, n))
	})

	t.Run("a build failure is returned and nothing is cached", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Engine = nil
		in, err := clip.gpuCtx().AllocBuf(int64(n * 4))
		require.NoError(t, err)
		defer clip.FreeBufForTest(in)
		_, err = clip.runCLIPGraph(in)
		assert.Error(t, err)
		assert.Nil(t, clip.graphCache.entry)
	})
}

func Test_clipGraphCache_release(t *testing.T) {
	t.Run("an empty cache releases as a no-op", func(t *testing.T) {
		clip := newTestCLIP(t)
		assert.NotPanics(t, func() { clip.graphCache.release(clip.Driver) })
		assert.Nil(t, clip.graphCache.entry)
	})

	t.Run("a populated entry is dropped", func(t *testing.T) {
		clip := newTestCLIP(t)
		entry, err := clip.buildCompiledCLIP()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		clip.graphCache.entry = entry
		clip.graphCache.release(clip.Driver)
		assert.Nil(t, clip.graphCache.entry)
	})
}

func TestCLIPTextEncoder_ReleaseCompiled(t *testing.T) {
	t.Run("a driverless encoder does nothing", func(t *testing.T) {
		assert.NotPanics(t, func() { (&CLIPTextEncoder{}).ReleaseCompiled() })
	})

	t.Run("a built program is dropped", func(t *testing.T) {
		clip := newTestCLIP(t)
		entry, err := clip.buildCompiledCLIP()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		clip.graphCache.entry = entry
		clip.ReleaseCompiled()
		assert.Nil(t, clip.graphCache.entry)
	})
}

func TestCLIPTextEncoder_compiledEntry(t *testing.T) {
	t.Run("builds once and then returns the cached region", func(t *testing.T) {
		clip := newTestCLIP(t)
		a, err := clip.compiledEntry()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := clip.compiledEntry()
		require.NoError(t, err)
		assert.Same(t, a, b)
	})
	t.Run("a missing math engine is an error and nothing is cached", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Engine = nil
		_, err := clip.compiledEntry()
		assert.ErrorContains(t, err, "Module()")
		assert.Nil(t, clip.graphCache.entry)
	})
	t.Run("the SDXL mode exposes the penultimate and pooled outputs", func(t *testing.T) {
		rng := rand.New(rand.NewSource(2))
		tc := newTinyCLIP(rng, 8, 2, 3, 16, 6, 40, 5)
		clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 3, MLP: 16, SeqLen: 6, ExactGELU: true, ProjDim: 5, Penultimate: true})
		e, err := clip.compiledEntry()
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, e.penult)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, e.pooled)
	})
}

func TestCLIPTextEncoder_runCLIPGraphOutputs(t *testing.T) {
	tokens := []int{3, 17, 25, 8, 39, 1}
	t.Run("the default mode returns only the final-norm output, matching a float64 reference", func(t *testing.T) {
		rng := rand.New(rand.NewSource(8))
		tc := newTinyCLIP(rng, 8, 2, 2, 16, 6, 40, 0)
		clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 2, MLP: 16, SeqLen: 6})
		emb, err := clip.embedTokens(tokens)
		require.NoError(t, err)
		defer clip.FreeBufForTest(emb)
		final, pen, pooled, err := clip.runCLIPGraphOutputs(emb, -1)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer clip.FreeBufForTest(final)
		assert.Nil(t, pen)
		assert.Nil(t, pooled)
		_, want, _ := tc.forward(tokens, true)
		assertClose(t, f32s(want), devRead(t, clip.Driver, final, 6*8), "final-norm output")
	})
	t.Run("the SDXL mode returns the penultimate state and the pooled row", func(t *testing.T) {
		rng := rand.New(rand.NewSource(9))
		tc := newTinyCLIP(rng, 8, 2, 3, 16, 6, 40, 5)
		clip := newTinyCLIPEncoder(t, tc, CLIPConfig{Hidden: 8, Heads: 2, Layers: 3, MLP: 16, SeqLen: 6, ExactGELU: true, ProjDim: 5, Penultimate: true})
		emb, err := clip.embedTokens(tokens)
		require.NoError(t, err)
		defer clip.FreeBufForTest(emb)
		final, pen, pooled, err := clip.runCLIPGraphOutputs(emb, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer clip.FreeBufForTest(pen)
		defer clip.FreeBufForTest(pooled)
		assert.Nil(t, final)
		wantPen, _, rows := tc.forward(tokens, false)
		assertClose(t, f32s(wantPen), devRead(t, clip.Driver, pen, 6*8), "penultimate")
		assertClose(t, f32s(rows[2*5:3*5]), devRead(t, clip.Driver, pooled, 5), "pooled row 2")
	})
	t.Run("a missing engine surfaces the build error", func(t *testing.T) {
		clip := newTestCLIP(t)
		clip.Engine = nil
		in, err := clip.gpuCtx().AllocBuf(int64(CLIP_SEQ_LEN * CLIP_EMB_DIM * 4))
		require.NoError(t, err)
		defer clip.FreeBufForTest(in)
		_, _, _, err = clip.runCLIPGraphOutputs(in, -1)
		assert.ErrorContains(t, err, "Module()")
	})
}
