package diffusion

import (
	"errors"
	"fmt"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gpuermocks "github.com/siherrmann/gpuer/backend/mocks"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
)

// TODO: add comment
func freshUNetRunner(t *testing.T) *UNetDenoisingRunner {
	t.Helper()
	bmr, err := core.NewBaseModelRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	u := NewUNetDenoisingRunner(bmr, nil)
	require.NotNil(t, u)
	t.Cleanup(func() {
		_ = u.Close()
		_ = bmr.Close()
	})
	return u
}

func TestUnetGraphCache_release(t *testing.T) {
	t.Run("releasing a never-populated cache is a safe no-op", func(t *testing.T) {
		var c unetGraphCache
		mockDrv := gpuermocks.NewMockGPUDriver(t)
		assert.NotPanics(t, func() { c.release(mockDrv) })
		assert.Empty(t, c.entries)
	})

	t.Run("frees every cached graph's pools and clears the map", func(t *testing.T) {
		u := freshUNetRunner(t)
		key1 := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
		key2 := unetGraphKey{latentChannels: 4, h: 16, w: 16, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, customTemb: true}

		e1, err := u.buildCompiledUNet(key1)
		require.NoError(t, err)
		require.NotNil(t, e1)
		e2, err := u.buildCompiledUNet(key2)
		require.NoError(t, err)
		require.NotNil(t, e2)

		c := &unetGraphCache{entries: map[unetGraphKey]*compiledUNetGraph{key1: e1, key2: e2}}

		mockDrv := gpuermocks.NewMockGPUDriver(t)
		mockDrv.EXPECT().Free(mock.Anything).Return(nil).Times(4)

		c.release(mockDrv)

		assert.Empty(t, c.entries, "release must clear every cache entry")
	})
}

func TestUNetDenoisingRunner_buildCompiledUNet(t *testing.T) {
	t.Run("cache key differentiates on shape and the customTemb flag", func(t *testing.T) {
		base := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
		assert.Equal(t, base, unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV},
			"identical fields must compare equal (the type is used as a map key)")
		assert.NotEqual(t, base, unetGraphKey{latentChannels: 4, h: 16, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}, "h differs")
		assert.NotEqual(t, base, unetGraphKey{latentChannels: 4, h: 8, w: 16, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}, "w differs")
		assert.NotEqual(t, base, unetGraphKey{latentChannels: 3, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}, "latentChannels differs")
		assert.NotEqual(t, base, unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: 12}, "seqLenKV differs")
		assert.NotEqual(t, base, unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, customTemb: true},
			"customTemb differs")
	})

	t.Run("builds a compiled graph over the real (weight-less) default topology", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}

		entry, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		require.NotNil(t, entry)
		assert.NotNil(t, entry.g)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, entry.latents)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, entry.sinusoid)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, entry.context)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, entry.out)
		assert.Equal(t, 4*8*8, entry.outFloats)
	})

	t.Run("customTemb=true skips the sinusoid MLP inputs and stages a projected vector instead", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, customTemb: true}

		entry, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		require.NotNil(t, entry)
		assert.Equal(t, 4*8*8, entry.outFloats)
	})

	t.Run("does not itself cache: two builds for the same key are independent graphs", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}

		e1, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		e2, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		assert.NotSame(t, e1, e2, "buildCompiledUNet has no cache of its own — PredictNoiseDevICB owns that")
	})

	t.Run("builds successfully even when the math engine's Module() is nil", func(t *testing.T) {
		u := freshUNetRunner(t)
		mockEngine := gpuermocks.NewMockMathEngine(t)
		mockEngine.EXPECT().Module().Return(nil)
		u.Engine = mockEngine
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}

		entry, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		require.NotNil(t, entry)
		assert.Equal(t, 4*8*8, entry.outFloats)
	})

	t.Run("propagates a real graph-compilation error (mismatched skip connection)", func(t *testing.T) {
		u := freshUNetRunner(t)
		u.resolved = &unetPreResolvedWeights{
			OutputBlocks: []unetOutputBlockConfig{
				{HasResBlock: true, InChannels: 320, SkipChannels: 999, OutChannels: 320},
			},
		}
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}

		entry, err := u.buildCompiledUNet(key)
		assert.Nil(t, entry)
		require.Error(t, err)
		assert.ErrorContains(t, err, "skip channels")
	})

	t.Run("the cache key differentiates on the ControlNet, its scale and the hint size", func(t *testing.T) {
		c1, c2 := &ControlNetRunner{}, &ControlNetRunner{}
		base := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c1, ctrlScale: 1, hintH: 64, hintW: 64}
		assert.Equal(t, base, unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c1, ctrlScale: 1, hintH: 64, hintW: 64})
		for name, k := range map[string]unetGraphKey{
			"controlnet": {latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c2, ctrlScale: 1, hintH: 64, hintW: 64},
			"scale":      {latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c1, ctrlScale: 0.5, hintH: 64, hintW: 64},
			"hint size":  {latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c1, ctrlScale: 1, hintH: 32, hintW: 64},
			"no control": {latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV},
		} {
			assert.True(t, base != k, name) // pointer identity, not a deep comparison
		}
	})

	t.Run("a ControlNet is built into the same program and gets a staged hint input", func(t *testing.T) {
		u := freshUNetRunner(t)
		c := fakeResolvedControlNet(t, u)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c, ctrlScale: 0.5, hintH: 64, hintW: 64}

		entry, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		require.NotNil(t, entry)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, entry.hint)
		assert.Equal(t, 4*8*8, entry.outFloats)
	})

	t.Run("a ControlNet cannot be combined with a custom time embedding", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, customTemb: true,
			ctrl: fakeResolvedControlNet(t, u), ctrlScale: 1, hintH: 64, hintW: 64}
		entry, err := u.buildCompiledUNet(key)
		assert.Nil(t, entry)
		assert.ErrorContains(t, err, "custom time embedding")
	})

	t.Run("a ControlNet that cannot resolve its weights fails the build", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV,
			ctrl: NewControlNetRunner(u.Base, nil), ctrlScale: 1, hintH: 64, hintW: 64}
		entry, err := u.buildCompiledUNet(key)
		assert.Nil(t, entry)
		assert.ErrorContains(t, err, "no checkpoint loaded")
	})

	for _, depth := range []int{1, 2, 4} {
		t.Run(fmt.Sprintf("a spatial transformer with %d transformer blocks and linear projections matches a float64 reference", depth), func(t *testing.T) {
			scenarioSpatialTransformer_DepthMatchesReference(t, depth)
		})
	}
	t.Run("ControlNet residuals match a float64 reference", scenarioControlNetGraph_ResidualsMatchReference)
	t.Run("ControlNet residuals are injected into the skip connections", scenarioControlNetGraph_InjectionIntoSkips)
}

func TestUnetGraphCache_releaseStaleControl(t *testing.T) {
	u := freshUNetRunner(t)
	c1, c2 := fakeResolvedControlNet(t, u), fakeResolvedControlNet(t, u)
	keyPlain := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
	keyC1 := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: c1, ctrlScale: 1, hintH: 64, hintW: 64}
	keyC1Half := keyC1
	keyC1Half.ctrlScale = 0.5
	keyC2 := keyC1
	keyC2.ctrl = c2

	populate := func() *unetGraphCache {
		cache := &unetGraphCache{entries: map[unetGraphKey]*compiledUNetGraph{}}
		for _, k := range []unetGraphKey{keyPlain, keyC1, keyC1Half, keyC2} {
			e, err := u.buildCompiledUNet(k)
			require.NoError(t, err)
			cache.entries[k] = e
		}
		return cache
	}

	t.Run("only the matching ControlNet and scale survive, plain entries stay", func(t *testing.T) {
		cache := populate()
		cache.releaseStaleControl(u.Driver, c1, 1)
		has := func(k unetGraphKey) bool { _, ok := cache.entries[k]; return ok }
		assert.True(t, has(keyPlain))
		assert.True(t, has(keyC1))
		assert.False(t, has(keyC1Half))
		assert.False(t, has(keyC2))
	})

	t.Run("with the ControlNet off every control entry is dropped", func(t *testing.T) {
		cache := populate()
		cache.releaseStaleControl(u.Driver, nil, 0)
		assert.Len(t, cache.entries, 1)
		_, ok := cache.entries[keyPlain]
		assert.True(t, ok)
	})
}

func TestUNetDenoisingRunner_graphContextDim(t *testing.T) {
	t.Run("returns the first input transformer block with a positive context dim", func(t *testing.T) {
		u := &UNetDenoisingRunner{resolved: &unetPreResolvedWeights{
			InputSTBlocks: []SpatialTransformerBlock{{ContextDim: 0}, {ContextDim: 512}, {ContextDim: 999}},
		}}
		assert.Equal(t, 512, u.graphContextDim())
	})

	t.Run("falls back to the middle block when no input block resolved one", func(t *testing.T) {
		u := &UNetDenoisingRunner{resolved: &unetPreResolvedWeights{
			InputSTBlocks: []SpatialTransformerBlock{{ContextDim: 0}, {}},
			MidSTBlock1:   SpatialTransformerBlock{ContextDim: 640},
		}}
		assert.Equal(t, 640, u.graphContextDim())
	})

	t.Run("falls back to 768 (SD1.5 CLIP width) when nothing resolved a context dim", func(t *testing.T) {
		u := &UNetDenoisingRunner{resolved: &unetPreResolvedWeights{
			InputSTBlocks: []SpatialTransformerBlock{{ContextDim: 0}},
		}}
		assert.Equal(t, 768, u.graphContextDim())
	})

	t.Run("falls back to 768 with no transformer blocks resolved at all", func(t *testing.T) {
		u := &UNetDenoisingRunner{resolved: &unetPreResolvedWeights{}}
		assert.Equal(t, 768, u.graphContextDim())
	})
}

func TestUNetDenoisingRunner_PredictNoiseDevICB(t *testing.T) {
	t.Run("validates the runner and its inputs before touching the graph", func(t *testing.T) {
		var zero UNetDenoisingRunner
		_, err := zero.PredictNoiseDevICB(nil, 500, nil, nil, 4, 8, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not initialised")

		u := freshUNetRunner(t)
		_, err = u.PredictNoiseDevICB(nil, 500, nil, nil, 4, 8, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not initialised")
	})

	t.Run("a control image that is not 8x the latent size is rejected", func(t *testing.T) {
		u := freshUNetRunner(t)
		dLatents, err := u.AllocBufForTest(4 * 8 * 8 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		hint := upload(t, u, fill(3*32*32, 0.5))
		u.SetControl(fakeResolvedControlNet(t, u), 1, hint, 32, 32)
		defer u.SetControl(nil, 0, nil, 0, 0)
		_, err = u.PredictNoiseDevICB(dLatents, 500, nil, nil, 4, 8, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "must be 8x")
	})

	t.Run("dispatches through the compiled graph, or reports the backend's missing capability", func(t *testing.T) {
		u := freshUNetRunner(t)
		const h, w = 8, 8
		ctxDim := u.graphContextDim()

		dLatents, err := u.AllocBufForTest(int64(4 * h * w * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dTextEmb, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * ctxDim * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dTextEmb)

		dOut, err := u.PredictNoiseDevICB(dLatents, 500.0, dTextEmb, nil, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dOut)
		defer u.FreeBufForTest(dOut)
		assert.Equal(t, int64(4*h*w*4), dOut.Size())
	})

	t.Run("reuses the cached compiled graph across calls with the same shape", func(t *testing.T) {
		u := freshUNetRunner(t)
		const h, w = 8, 8
		ctxDim := u.graphContextDim()

		dLatents, err := u.AllocBufForTest(int64(4 * h * w * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dTextEmb, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * ctxDim * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dTextEmb)

		_, _ = u.PredictNoiseDevICB(dLatents, 100.0, dTextEmb, nil, 4, h, w)
		require.Len(t, u.graphCache.entries, 1)
		key := unetGraphKey{latentChannels: 4, h: h, w: w, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
		first := u.graphCache.entries[key]
		require.NotNil(t, first)

		_, _ = u.PredictNoiseDevICB(dLatents, 900.0, dTextEmb, nil, 4, h, w)
		require.Len(t, u.graphCache.entries, 1, "a repeat call at the same shape must not grow the cache")
		assert.Same(t, first, u.graphCache.entries[key], "a repeat call at the same shape must reuse the compiled graph")
	})

	t.Run("different shapes and customTemb produce independent cache entries", func(t *testing.T) {
		u := freshUNetRunner(t)
		ctxDim := u.graphContextDim()

		dLatents8, err := u.AllocBufForTest(int64(4 * 8 * 8 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents8)
		dLatents16, err := u.AllocBufForTest(int64(4 * 16 * 16 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents16)
		dTextEmb, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * ctxDim * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dTextEmb)
		dCustomTemb, err := u.AllocBufForTest(int64(320 * 4 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dCustomTemb)

		_, _ = u.PredictNoiseDevICB(dLatents8, 500, dTextEmb, nil, 4, 8, 8)
		_, _ = u.PredictNoiseDevICB(dLatents16, 500, dTextEmb, nil, 4, 16, 16)
		_, _ = u.PredictNoiseDevICB(dLatents8, 500, dTextEmb, dCustomTemb, 4, 8, 8)

		assert.Len(t, u.graphCache.entries, 3, "distinct shape/customTemb keys must not collide")
	})

	t.Run("a graph-compilation failure for one key does not poison the cache", func(t *testing.T) {
		u := freshUNetRunner(t)
		u.resolved = &unetPreResolvedWeights{
			OutputBlocks: []unetOutputBlockConfig{
				{HasResBlock: true, InChannels: 320, SkipChannels: 999, OutChannels: 320},
			},
		}
		dLatents, err := u.AllocBufForTest(int64(4 * 8 * 8 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dTextEmb, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * 768 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dTextEmb)

		_, err = u.PredictNoiseDevICB(dLatents, 500, dTextEmb, nil, 4, 8, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "skip channels")
		assert.Empty(t, u.graphCache.entries, "a failed build must not be cached")
	})

	t.Run("wraps a failure flushing producers before staging inputs", func(t *testing.T) {
		u := freshUNetRunner(t)
		const h, w = 8, 8
		ctxDim := u.graphContextDim()

		dLatents, err := u.AllocBufForTest(int64(4 * h * w * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dTextEmb, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * ctxDim * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dTextEmb)

		_, _ = u.PredictNoiseDevICB(dLatents, 500, dTextEmb, nil, 4, h, w)
		require.Len(t, u.graphCache.entries, 1)

		mockDrv := gpuermocks.NewMockGPUDriver(t)
		mockDrv.EXPECT().CommitDeferred(mock.Anything).Return(errors.New("boom")).Once()
		mockDrv.EXPECT().Free(mock.Anything).Return(nil).Maybe()
		u.Driver = mockDrv

		_, err = u.PredictNoiseDevICB(dLatents, 500, dTextEmb, nil, 4, h, w)
		require.Error(t, err)
		assert.ErrorContains(t, err, "flush producers")
	})

	t.Run("compiled ICB is stable on a real checkpoint", scenarioUNetGraph_ICBIsStableOnRealCheckpoint)
}

func TestUNetDenoisingRunner_timeEmbeddingViaGraph(t *testing.T) {
	t.Run("errors when the runner has no driver", func(t *testing.T) {
		u := freshUNetRunner(t)
		nnCtx := u.GetGPUContextForTest()
		u.Driver = nil

		_, err := u.timeEmbeddingViaGraph(nnCtx, 500)
		require.Error(t, err)
		assert.ErrorIs(t, err, ggraph.ErrBatchUnsupported)
	})

	t.Run("errors when the math engine's Module() is nil", func(t *testing.T) {
		u := freshUNetRunner(t)
		nnCtx := u.GetGPUContextForTest()
		mockEngine := gpuermocks.NewMockMathEngine(t)
		mockEngine.EXPECT().Module().Return(nil)
		u.Engine = mockEngine

		_, err := u.timeEmbeddingViaGraph(nnCtx, 500)
		require.Error(t, err)
		assert.ErrorIs(t, err, ggraph.ErrBatchUnsupported)
	})

	t.Run("refuses to build without the time-embedding weights instead of reading past the sinusoid", func(t *testing.T) {
		u := freshUNetRunner(t)
		nnCtx := u.GetGPUContextForTest()

		_, err := u.timeEmbeddingViaGraph(nnCtx, 500)
		skipIfNoCompiledPath(t, err)
		require.Error(t, err)
		assert.ErrorContains(t, err, "weights not resolved")
		assert.Nil(t, u.tembGraph)
	})

	t.Run("builds (or reports the missing capability) and caches the compiled region", func(t *testing.T) {
		u := freshUNetRunner(t)
		nnCtx := u.GetGPUContextForTest()

		// The two projections of the time embedding, 320 -> 1280 -> 1280, filled with
		// a small constant: enough for the region to build and run.
		upload := func(n int) backend.DevicePtr {
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = 0.001
			}
			buf, err := nnCtx.AllocBuf(int64(n) * 4)
			require.NoError(t, err)
			require.NoError(t, u.Driver.MemcpyH2D(buf, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), n*4)))
			return buf
		}
		w0, w2 := upload(320*1280), upload(1280*1280)
		defer nnCtx.FreeBuf(w0)
		defer nnCtx.FreeBuf(w2)
		r := &unetPreResolvedWeights{}
		r.TimeEmbed0W, r.TimeEmbed2W = w0, w2
		u.resolved = r

		d1, err := u.timeEmbeddingViaGraph(nnCtx, 500)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, d1)
		defer nnCtx.FreeBuf(d1)

		cached := u.tembGraph
		require.NotNil(t, cached, "a successful build must populate the standalone temb region cache")

		d2, err := u.timeEmbeddingViaGraph(nnCtx, 999)
		require.NoError(t, err)
		require.NotNil(t, d2)
		defer nnCtx.FreeBuf(d2)
		assert.Same(t, cached, u.tembGraph)
	})
}

// sdxlAddEmbeddingGGUF is a tiny checkpoint holding only an add_embedding MLP
// (addIn -> 1280 -> 1280); every other U-Net weight reads as absent.
func sdxlAddEmbeddingGGUF(t *testing.T, addIn int) map[string][]float32 {
	t.Helper()
	return map[string][]float32{
		"add_embedding.linear_1.weight": fill(1280*addIn, 0.01), "add_embedding.linear_1.bias": fill(1280, 0.02),
		"add_embedding.linear_2.weight": fill(1280*1280, 0.001), "add_embedding.linear_2.bias": fill(1280, 0.03),
	}
}

func newSDXLStyleUNet(t *testing.T, addIn int) *UNetDenoisingRunner {
	t.Helper()
	bmr := newCPUBase(t)
	u := NewUNetDenoisingRunner(bmr, parseTinyGGUF(t, sdxlAddEmbeddingGGUF(t, addIn)))
	u.Config = UNetConfig{HeadDim: 64, ContextDim: 2048, AddEmbedIn: addIn}
	t.Cleanup(func() { _ = u.Close() })
	return u
}

func TestUNetDenoisingRunner_PredictNoiseDevAdd(t *testing.T) {
	t.Run("validates the runner before touching the graph", func(t *testing.T) {
		var zero UNetDenoisingRunner
		_, err := zero.PredictNoiseDevAdd(nil, 500, nil, nil, nil, 4, 8, 8)
		assert.ErrorContains(t, err, "not initialised")
	})

	t.Run("an add vector without an add_embedding configuration is rejected", func(t *testing.T) {
		u := freshUNetRunner(t)
		dLatents, err := u.AllocBufForTest(4 * 8 * 8 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dAdd, err := u.AllocBufForTest(16 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dAdd)
		_, err = u.PredictNoiseDevAdd(dLatents, 500, nil, nil, dAdd, 4, 8, 8)
		assert.ErrorContains(t, err, "add_embedding")
	})

	t.Run("an add vector of the wrong size is rejected", func(t *testing.T) {
		u := newSDXLStyleUNet(t, 16)
		dLatents, err := u.AllocBufForTest(4 * 8 * 8 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dAdd, err := u.AllocBufForTest(8 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dAdd)
		_, err = u.PredictNoiseDevAdd(dLatents, 500, nil, nil, dAdd, 4, 8, 8)
		skipIfNoCompiledPath(t, err)
		assert.ErrorContains(t, err, "8 floats")
	})

	t.Run("runs the SDXL program with the added conditioning and caches it apart from the plain one", func(t *testing.T) {
		u := newSDXLStyleUNet(t, 16)
		const h, w = 8, 8
		dLatents, err := u.AllocBufForTest(4 * h * w * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dLatents)
		dCtx, err := u.AllocBufForTest(int64(UNET_GRAPH_SEQ_LEN_KV * 2048 * 4))
		require.NoError(t, err)
		defer u.FreeBufForTest(dCtx)
		dAdd, err := u.AllocBufForTest(16 * 4)
		require.NoError(t, err)
		defer u.FreeBufForTest(dAdd)
		devWrite(t, u.Driver, dAdd, seq(16, 0.1, 0.1))

		dOut, err := u.PredictNoiseDevAdd(dLatents, 500, dCtx, nil, dAdd, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dOut)
		defer u.FreeBufForTest(dOut)
		assert.Equal(t, int64(4*h*w*4), dOut.Size())
		assert.True(t, allFinite(devRead(t, u.Driver, dOut, 4*h*w)))
		var withAdd int
		for k := range u.graphCache.entries {
			if k.addCond {
				withAdd++
			}
		}
		assert.Equal(t, 1, withAdd)
	})

	t.Run("the added conditioning is added to the time embedding, matching a float64 reference", scenarioUNetGraph_AddEmbeddingMatchesDirectTemb)
}
