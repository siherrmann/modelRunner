package audio

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"
)

// smallEncoder is a fast encoder configuration for the structural tests.
type smallEncoder struct {
	w                                              *NemotronRNNTWeights
	dim, numHeads, kernel, numPrompts, promptInter int
	leftContext, rightContext, promptID, numLayers int
}

func newSmallEncoder(t *testing.T, drv backend.GPUDriver, numLayers int) *smallEncoder {
	t.Helper()
	const dim, numHeads, kernel = 16, 4, 5
	return &smallEncoder{
		w:   newNemotronEncoderCachedTestWeights(t, drv, numLayers, dim, numHeads, kernel),
		dim: dim, numHeads: numHeads, kernel: kernel,
		numPrompts: 8, promptInter: 16,
		leftContext: 6, rightContext: 2, promptID: 3, numLayers: numLayers,
	}
}

func Test_nemotronPosEncSlice(t *testing.T) {
	drv := newNemotronTestCtx(t).Driver

	t.Run("slices 2*seqLen-1 rows centred on the zero offset", func(t *testing.T) {
		const seqLen, dim = 5, 2
		table := make([]float32, (2*NEMOTRON_POS_ENC_MAX_LEN-1)*dim)
		for i := range table {
			table[i] = float32(i)
		}
		dPE := uploadFloats(t, drv, table)
		got := readTensor(t, drv, nemotronPosEncSlice(dPE, seqLen, dim), (2*seqLen-1)*dim)
		start := (NEMOTRON_POS_ENC_MAX_LEN - seqLen) * dim
		assert.Equal(t, table[start:start+(2*seqLen-1)*dim], got)
	})

	t.Run("a single frame slices exactly the centre row", func(t *testing.T) {
		const dim = 3
		table := make([]float32, (2*NEMOTRON_POS_ENC_MAX_LEN-1)*dim)
		centre := (NEMOTRON_POS_ENC_MAX_LEN - 1) * dim
		for c := 0; c < dim; c++ {
			table[centre+c] = float32(c + 1)
		}
		dPE := uploadFloats(t, drv, table)
		got := readTensor(t, drv, nemotronPosEncSlice(dPE, 1, dim), dim)
		assert.Equal(t, []float32{1, 2, 3}, got)
	})
}

func Test_nemotronEncoderBlock(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	enc := newSmallEncoder(t, drv, 1)
	const seqLen = 10

	run := func(t *testing.T, dIn backend.DevicePtr, left, right int) []float32 {
		t.Helper()
		pos := nemotronPosEncSlice(enc.w.PosEncPE, seqLen, enc.dim)
		var mask backend.DevicePtr
		if left > 0 || right > 0 {
			m, err := nemotronBuildChunkMask(drv, seqLen, left, right)
			require.NoError(t, err)
			mask = m
		}
		out, err := nemotronEncoderBlock(ctx, dIn, &enc.w.Layers[0], pos, mask, seqLen, enc.dim, enc.numHeads, enc.kernel, 1e-5, 0)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*enc.dim)
		return readTensor(t, drv, out, seqLen*enc.dim)
	}

	t.Run("finite and deterministic", func(t *testing.T) {
		dIn := uploadRand(t, drv, seqLen*enc.dim, 1)
		a := run(t, dIn, 4, 2)
		b := run(t, dIn, 4, 2)
		assert.Equal(t, a, b)
	})

	t.Run("a different input gives a different output", func(t *testing.T) {
		a := run(t, uploadRand(t, drv, seqLen*enc.dim, 1), 4, 2)
		b := run(t, uploadRand(t, drv, seqLen*enc.dim, 2), 4, 2)
		assert.NotEqual(t, a, b)
	})

	t.Run("works without an attention mask", func(t *testing.T) {
		run(t, uploadRand(t, drv, seqLen*enc.dim, 3), 0, 0)
	})

	t.Run("the attention band changes the result", func(t *testing.T) {
		dIn := uploadRand(t, drv, seqLen*enc.dim, 4)
		assert.NotEqual(t, run(t, dIn, 1, 1), run(t, dIn, 0, 0))
	})

	t.Run("the output is layer normalised per frame", func(t *testing.T) {
		out := run(t, uploadRand(t, drv, seqLen*enc.dim, 5), 4, 2)
		for f := 0; f < seqLen; f++ {
			var mean float64
			for c := 0; c < enc.dim; c++ {
				mean += float64(out[f*enc.dim+c])
			}
			mean /= float64(enc.dim)
			// The final norm has a learned bias with small magnitude, so the
			// per-frame mean stays close to zero.
			assert.InDeltaf(t, 0, mean, 0.2, "frame %d", f)
		}
	})

	t.Run("full pipeline: subsampling, block, prompt fusion, predictor and joint stay finite", func(t *testing.T) {
		const (
			numFrames    = 40
			nMels        = 128
			convChannels = 256
			encoderDim   = 32
			numHeads     = 4
			headDim      = encoderDim / numHeads
			kernelSize   = 9
			freqOut      = 17
		)
		sub := newNemotronSubsamplingTestWeights(t, drv, nMels, convChannels, encoderDim, freqOut)
		dMel := uploadRand(t, drv, numFrames*nMels, 13)
		dSub, subLen, err := NemotronSubsampling(ctx, dMel, sub, numFrames, nMels, convChannels, encoderDim)
		require.NoError(t, err)
		require.Greater(t, subLen, 0)
		assertFinite(t, drv, dSub, subLen*encoderDim)

		w := newNemotronEncoderCachedTestWeights(t, drv, 1, encoderDim, numHeads, kernelSize)
		dPosSlice := nemotronPosEncSlice(w.PosEncPE, subLen, encoderDim)
		dMask, err := nemotronBuildChunkMask(drv, subLen, 8, 2)
		require.NoError(t, err)
		dLayerOut, err := nemotronEncoderBlock(ctx, dSub, &w.Layers[0], dPosSlice, dMask, subLen, encoderDim, numHeads, kernelSize, 1e-5, -1)
		require.NoError(t, err)
		assertFinite(t, drv, dLayerOut, subLen*encoderDim)
		_ = headDim

		dPrompted, err := NemotronPromptFusion(ctx, dLayerOut, 3, &w.Prompt, subLen, encoderDim, 8, 16)
		require.NoError(t, err)
		assertFinite(t, drv, dPrompted, subLen*encoderDim)

		tiny := newTinyRNNT(t, drv)
		dHidden, err := NemotronPredictorStep(ctx, []int32{int32(tiny.dims.vocabSize - 1), 3, 4}, &tiny.w.Predictor, tiny.dims.predHidden)
		require.NoError(t, err)
		d := tiny.dims
		// Joint on a prompted frame, with encoder width matched to the tiny joint.
		dFrame := uploadRand(t, drv, d.encoderDim, 99)
		dLogits, err := NemotronJointStep(ctx, dFrame, dHidden, &tiny.w.Joint, d.encoderDim, d.predHidden, d.jointDim, d.vocabSize)
		require.NoError(t, err)
		assertFinite(t, drv, dLogits, d.vocabSize)
	})
}

func TestNewNemotronEncoderCache(t *testing.T) {
	ctx := newNemotronTestCtx(t)

	t.Run("one conv cache per layer and an empty attention cache", func(t *testing.T) {
		c, err := NewNemotronEncoderCache(ctx, 3, 8, 5)
		require.NoError(t, err)
		defer c.Close(ctx)
		assert.Len(t, c.Layers, 3)
		assert.Zero(t, c.CachedLen)
		assert.NotNil(t, c.Subsampling)
		for i, l := range c.Layers {
			assert.NotNilf(t, l.Conv, "layer %d", i)
			assert.Nilf(t, l.KCache, "layer %d", i)
			assert.Nilf(t, l.VCache, "layer %d", i)
		}
	})

	t.Run("zero layers", func(t *testing.T) {
		c, err := NewNemotronEncoderCache(ctx, 0, 8, 5)
		require.NoError(t, err)
		assert.Empty(t, c.Layers)
		assert.NotNil(t, c.Subsampling)
	})
}

func TestNemotronEncoderCache_Close(t *testing.T) {
	ctx := newNemotronTestCtx(t)

	t.Run("a nil cache is a no-op", func(t *testing.T) {
		var c *NemotronEncoderCache
		assert.NotPanics(t, func() { c.Close(ctx) })
	})

	t.Run("frees the conv tails of every layer", func(t *testing.T) {
		c, err := NewNemotronEncoderCache(ctx, 2, 8, 5)
		require.NoError(t, err)
		c.Close(ctx)
		for i, l := range c.Layers {
			assert.Nilf(t, l.Conv.Tail, "layer %d", i)
		}
	})

	t.Run("frees populated attention caches", func(t *testing.T) {
		enc := newSmallEncoder(t, ctx.Driver, 1)
		c, err := NewNemotronEncoderCache(ctx, 1, enc.dim, enc.kernel)
		require.NoError(t, err)
		dIn := uploadRand(t, ctx.Driver, 4*enc.dim, 1)
		out, err := NemotronEncoderForwardCached(ctx, dIn, enc.w, c, 4, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		require.NotNil(t, c.Layers[0].KCache)
		assert.NotPanics(t, func() { c.Close(ctx) })
	})

	t.Run("closing twice must not free the attention caches twice", func(t *testing.T) {
		enc := newSmallEncoder(t, ctx.Driver, 1)
		c, err := NewNemotronEncoderCache(ctx, 1, enc.dim, enc.kernel)
		require.NoError(t, err)
		dIn := uploadRand(t, ctx.Driver, 4*enc.dim, 1)
		out, err := NemotronEncoderForwardCached(ctx, dIn, enc.w, c, 4, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		c.Close(ctx)
		assert.Nil(t, c.Layers[0].KCache)
	})
}

func Test_nemotronEncoderBlockCached(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	enc := newSmallEncoder(t, drv, 1)
	const seqLen = 9

	t.Run("a first chunk with an empty cache equals the uncached block", func(t *testing.T) {
		dIn := uploadRand(t, drv, seqLen*enc.dim, 7)
		pos := nemotronPosEncSlice(enc.w.PosEncPE, seqLen, enc.dim)
		mask, err := nemotronBuildChunkMask(drv, seqLen, enc.leftContext, enc.rightContext)
		require.NoError(t, err)
		want, err := nemotronEncoderBlock(ctx, dIn, &enc.w.Layers[0], pos, mask, seqLen, enc.dim, enc.numHeads, enc.kernel, 1e-5, 0)
		require.NoError(t, err)

		cache := &NemotronLayerCache{}
		conv, err := NewNemotronConvCache(ctx, enc.dim, enc.kernel)
		require.NoError(t, err)
		cache.Conv = conv
		defer conv.Close(ctx)

		posA := nemotronPosEncSliceAsym(enc.w.PosEncPE, seqLen, seqLen, enc.dim)
		maskA, err := nemotronBuildChunkMaskAsym(drv, seqLen, 0, enc.leftContext, enc.rightContext)
		require.NoError(t, err)
		got, err := nemotronEncoderBlockCached(ctx, dIn, &enc.w.Layers[0], cache, posA, maskA, 0, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, 0)
		require.NoError(t, err)

		assertAllClose(t, readTensor(t, drv, want, seqLen*enc.dim), readTensor(t, drv, got, seqLen*enc.dim), 1e-4)
	})

	t.Run("the K/V cache keeps at most leftContext frames", func(t *testing.T) {
		dIn := uploadRand(t, drv, seqLen*enc.dim, 8)
		conv, err := NewNemotronConvCache(ctx, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer conv.Close(ctx)
		cache := &NemotronLayerCache{Conv: conv}
		posA := nemotronPosEncSliceAsym(enc.w.PosEncPE, seqLen, seqLen, enc.dim)
		maskA, err := nemotronBuildChunkMaskAsym(drv, seqLen, 0, enc.leftContext, enc.rightContext)
		require.NoError(t, err)
		out, err := nemotronEncoderBlockCached(ctx, dIn, &enc.w.Layers[0], cache, posA, maskA, 0, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, 0)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		require.NotNil(t, cache.KCache)
		require.NotNil(t, cache.VCache)
		assert.EqualValues(t, enc.leftContext*enc.dim*4, cache.KCache.Size())
		assert.EqualValues(t, enc.leftContext*enc.dim*4, cache.VCache.Size())
	})

	t.Run("a short first chunk caches only what it has", func(t *testing.T) {
		const q = 3
		dIn := uploadRand(t, drv, q*enc.dim, 9)
		conv, err := NewNemotronConvCache(ctx, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer conv.Close(ctx)
		cache := &NemotronLayerCache{Conv: conv}
		posA := nemotronPosEncSliceAsym(enc.w.PosEncPE, q, q, enc.dim)
		maskA, err := nemotronBuildChunkMaskAsym(drv, q, 0, enc.leftContext, enc.rightContext)
		require.NoError(t, err)
		out, err := nemotronEncoderBlockCached(ctx, dIn, &enc.w.Layers[0], cache, posA, maskA, 0, q, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, 0)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		assert.EqualValues(t, q*enc.dim*4, cache.KCache.Size())
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := nemotronEncoderBlockCached(core.GPUContext{}, nil, &NemotronEncoderLayer{}, &NemotronLayerCache{}, nil, nil, 0, 1, 4, 2, 3, 2, 1, 1e-5, 0)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

func TestNemotronEncoderForwardCached(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	readChunk := func(t *testing.T, dSub backend.DevicePtr, dim, start, n int) backend.DevicePtr {
		t.Helper()
		buf := make([]float32, n*dim)
		require.NoError(t, backend.ReadSlice(drv, dSub.Offset(int64(start*dim)*4, int64(n*dim*4)), buf))
		p, err := backend.AllocSlice(drv, buf)
		require.NoError(t, err)
		return p
	}

	t.Run("chunked evaluation matches the whole window", func(t *testing.T) {
		const (
			numLayers    = 24
			encoderDim   = 1024
			numHeads     = 8
			kernelSize   = 9
			seqLen       = 90
			leftContext  = 56
			rightContext = 3
			numPrompts   = 8
			promptInter  = 16
			promptID     = 3
		)
		w := newNemotronEncoderCachedTestWeights(t, drv, numLayers, encoderDim, numHeads, kernelSize)
		dSub := uploadRand(t, drv, seqLen*encoderDim, 999)

		wantPtr, err := NemotronEncoderForward(ctx, dSub, w, seqLen, encoderDim, numHeads, kernelSize, leftContext, rightContext, 1e-5, promptID, numPrompts, promptInter)
		require.NoError(t, err)
		want := readTensor(t, drv, wantPtr, seqLen*encoderDim)

		for _, chunkSizes := range [][]int{
			{seqLen},
			{16, 16, 16, 16, 16, 10},
			{4, 4, 4, 8, 12, 20, 28, 10},
			{leftContext, seqLen - leftContext},
		} {
			total := 0
			for _, c := range chunkSizes {
				total += c
			}
			require.Equalf(t, seqLen, total, "chunkSizes %v must partition seqLen exactly", chunkSizes)

			cache, err := NewNemotronEncoderCache(ctx, numLayers, encoderDim, kernelSize)
			require.NoError(t, err)

			var got []float32
			pos := 0
			for _, n := range chunkSizes {
				dChunk := readChunk(t, dSub, encoderDim, pos, n)
				outPtr, err := NemotronEncoderForwardCached(ctx, dChunk, w, cache, n, encoderDim, numHeads, kernelSize, leftContext, rightContext, 1e-5, promptID, numPrompts, promptInter)
				require.NoErrorf(t, err, "chunking %v", chunkSizes)
				ctx.FreeBuf(dChunk)

				chunkOut := readTensor(t, drv, outPtr, n*encoderDim)
				ctx.FreeBuf(outPtr)
				got = append(got, chunkOut...)
				pos += n
			}
			cache.Close(ctx)

			require.Equalf(t, len(want), len(got), "chunking %v: output length mismatch", chunkSizes)
			diff := maxAbsDiff(want, got)
			assert.Lessf(t, diff, float32(1e-3), "chunking %v: cached/chunked encoder output diverged from the whole-window reference, max abs diff=%v", chunkSizes, diff)
		}
	})

	t.Run("repeated eviction over a long sequence stays close to the whole window", func(t *testing.T) {
		const (
			numLayers    = 24
			encoderDim   = 1024
			numHeads     = 8
			kernelSize   = 9
			seqLen       = 400
			leftContext  = 56
			rightContext = 3
			numPrompts   = 8
			promptInter  = 16
			promptID     = 3
		)
		w := newNemotronEncoderCachedTestWeights(t, drv, numLayers, encoderDim, numHeads, kernelSize)
		dSub := uploadRand(t, drv, seqLen*encoderDim, 1999)

		wantPtr, err := NemotronEncoderForward(ctx, dSub, w, seqLen, encoderDim, numHeads, kernelSize, leftContext, rightContext, 1e-5, promptID, numPrompts, promptInter)
		require.NoError(t, err)
		want := readTensor(t, drv, wantPtr, seqLen*encoderDim)

		for _, chunkSize := range []int{20, 8} {
			var chunkSizes []int
			for total := 0; total < seqLen; total += chunkSize {
				chunkSizes = append(chunkSizes, chunkSize)
			}

			cache, err := NewNemotronEncoderCache(ctx, numLayers, encoderDim, kernelSize)
			require.NoError(t, err)

			var got []float32
			pos := 0
			for _, n := range chunkSizes {
				dChunk := readChunk(t, dSub, encoderDim, pos, n)
				outPtr, err := NemotronEncoderForwardCached(ctx, dChunk, w, cache, n, encoderDim, numHeads, kernelSize, leftContext, rightContext, 1e-5, promptID, numPrompts, promptInter)
				require.NoErrorf(t, err, "chunk at pos=%d n=%d", pos, n)
				ctx.FreeBuf(dChunk)

				chunkOut := readTensor(t, drv, outPtr, n*encoderDim)
				ctx.FreeBuf(outPtr)
				assert.LessOrEqual(t, cache.CachedLen, leftContext, "the cache must stay bounded by leftContext")
				got = append(got, chunkOut...)
				pos += n
			}
			cache.Close(ctx)

			require.Equalf(t, len(want), len(got), "output length mismatch")
			diff := maxAbsDiff(want, got)
			assert.Lessf(t, diff, float32(1e-2), "chunk size %d: cached/chunked encoder output diverged from the whole-window reference over repeated eviction, max abs diff=%v", chunkSize, diff)
		}
	})

	t.Run("the cached length grows to leftContext and no further", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 2)
		cache, err := NewNemotronEncoderCache(ctx, 2, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer cache.Close(ctx)
		var lens []int
		for i := 0; i < 5; i++ {
			dIn := uploadRand(t, drv, 3*enc.dim, float32(i))
			out, err := NemotronEncoderForwardCached(ctx, dIn, enc.w, cache, 3, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
			require.NoError(t, err)
			ctx.FreeBuf(out)
			lens = append(lens, cache.CachedLen)
		}
		assert.Equal(t, []int{3, 6, 6, 6, 6}, lens)
	})

	t.Run("a cache that ends inside a chunk is rejected", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 1)
		cache, err := NewNemotronEncoderCache(ctx, 1, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer cache.Close(ctx)
		dIn := uploadRand(t, drv, 4*enc.dim, 1)
		out, err := NemotronEncoderForwardCached(ctx, dIn, enc.w, cache, 4, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		_, err = NemotronEncoderForwardCached(ctx, dIn, enc.w, cache, 4, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		assert.ErrorContains(t, err, "whole chunks")
	})

	t.Run("unlimited attention context must keep the whole history", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 1)
		const seqLen = 12
		dSub := uploadRand(t, drv, seqLen*enc.dim, 5)
		wantPtr, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, 0, 0, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		want := readTensor(t, drv, wantPtr, seqLen*enc.dim)

		cache, err := NewNemotronEncoderCache(ctx, 1, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer cache.Close(ctx)
		var got []float32
		for pos := 0; pos < seqLen; pos += 4 {
			dChunk := readChunk(t, dSub, enc.dim, pos, 4)
			out, err := NemotronEncoderForwardCached(ctx, dChunk, enc.w, cache, 4, enc.dim, enc.numHeads, enc.kernel, 0, 0, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
			require.NoError(t, err)
			got = append(got, readTensor(t, drv, out, 4*enc.dim)...)
		}
		assert.Equal(t, seqLen, cache.CachedLen, "with unlimited left context nothing may be evicted")
		// 1e-3 like the sibling chunked-vs-whole tests: chunking changes the float32
		// accumulation order, and the layer norms amplify that to about 2e-4.
		assert.Less(t, maxAbsDiff(want, got), float32(1e-3))
	})

	t.Run("real audio: chunked encoder and decode match the one-shot path", func(t *testing.T) {
		requireE2E(t)
		ap := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_AUTO, e2eNemotronCheckpoint)
		defer ap.Close()
		if ap.Runner == nil || ap.Runner.Driver == nil || ap.Runner.RNNT == nil {
			t.Skip("no real GPU platform available, or checkpoint did not load as RNNT")
		}
		realAudioEncoderCheck(t, ap)
	})
}

// realAudioEncoderCheck compares the whole-window and chunked cached encoder
// paths on a real recording; it is only reached from the CODER_E2E guarded
// subtest above.
func realAudioEncoderCheck(t *testing.T, ap *AudioPipeline) {
	t.Helper()
	ctx := context.Background()

	pcm, sampleRate, err := mediaudio.ReadWAVFile(e2eSpeechWAV)
	require.NoError(t, err)
	require.Equal(t, 16000, sampleRate)
	const durationSamples = 16000 * 6
	require.Greater(t, len(pcm), durationSamples)
	pcm = pcm[:durationSamples]

	ap.Processor.Compand = false
	ap.Processor.RMSNormalizeTarget = 0

	melRes, err := ap.Processor.Process(ctx, pcm)
	require.NoError(t, err)
	melSpec := melRes.([][]float32)
	nMels := len(melSpec)
	numFrames := len(melSpec[0])
	flatMel := make([]float32, numFrames*nMels)
	for m := 0; m < nMels; m++ {
		for f := 0; f < numFrames; f++ {
			flatMel[f*nMels+m] = melSpec[m][f]
		}
	}

	spec := ap.Runner.Spec.Audio
	drv := ap.Runner.Driver
	gctx := core.GPUContext{
		Driver:  drv,
		Stream:  ap.Runner.Stream,
		Weights: core.NewWeightManagerWithProvider(&core.BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv, Engine: ap.Runner.Engine}}, nil, nil),
	}

	dMelWhole, err := backend.AllocSlice(drv, flatMel)
	require.NoError(t, err)
	dSubWhole, subLenWhole, err := NemotronSubsampling(gctx, dMelWhole, &ap.Runner.RNNT.Subsampling, numFrames, nMels, 256, spec.EncoderDim)
	require.NoError(t, err)
	wantSub := readTensor(t, drv, dSubWhole, subLenWhole*spec.EncoderDim)
	wantEncPtr, err := NemotronEncoderForward(gctx, dSubWhole, ap.Runner.RNNT, subLenWhole, spec.EncoderDim, spec.NumHeads, spec.ConvKernelSize, spec.LeftContext, spec.RightContext, 1e-5, spec.DefaultPromptID, spec.NumPrompts, spec.PromptIntermediateSize)
	require.NoError(t, err)
	want := readTensor(t, drv, wantEncPtr, subLenWhole*spec.EncoderDim)

	var pcmCarry []float32
	totalPCMSamples := 0
	melFramesEmitted := 0
	melFrameCountFor := func(totalSamples int) int {
		if totalSamples < ap.Processor.NFFT {
			return 0
		}
		return (totalSamples-ap.Processor.NFFT)/ap.Processor.HopLength + 1
	}
	melFramesFor := func(samples []float32) [][]float32 {
		combined := append(append([]float32(nil), pcmCarry...), samples...)
		totalPCMSamples += len(samples)

		mr, err := ap.Processor.Process(ctx, combined)
		require.NoError(t, err)
		ms := mr.([][]float32)
		nf := len(ms[0])

		absoluteMelFrames := melFrameCountFor(totalPCMSamples)
		newCount := absoluteMelFrames - melFramesEmitted
		if newCount < 0 {
			newCount = 0
		}
		localStart := nf - newCount
		require.GreaterOrEqualf(t, localStart, 0, "pcm carry insufficient at totalPCMSamples=%d", totalPCMSamples)

		out := make([][]float32, newCount)
		for f := 0; f < newCount; f++ {
			row := make([]float32, nMels)
			for m := 0; m < nMels; m++ {
				row[m] = ms[m][localStart+f]
			}
			out[f] = row
		}
		melFramesEmitted = absoluteMelFrames

		minCarry := ap.Processor.NFFT - ap.Processor.HopLength + 1
		carryLen := ((minCarry + ap.Processor.HopLength - 1) / ap.Processor.HopLength) * ap.Processor.HopLength
		if carryLen > len(combined) {
			carryLen = len(combined)
		}
		pcmCarry = append([]float32(nil), combined[len(combined)-carryLen:]...)
		return out
	}

	subCache := NewNemotronSubsamplingCache()
	encCache, err := NewNemotronEncoderCache(gctx, len(ap.Runner.RNNT.Layers), spec.EncoderDim, spec.ConvKernelSize)
	require.NoError(t, err)
	defer encCache.Close(gctx)

	chunkSamples := 16000 / 2
	var got, gotSub []float32
	for pos := 0; pos < len(pcm); pos += chunkSamples {
		end := pos + chunkSamples
		isFinal := false
		if end >= len(pcm) {
			end = len(pcm)
			isFinal = true
		}
		newMel := melFramesFor(pcm[pos:end])

		subPtr, numNewSub, err := NemotronSubsamplingCached(gctx, newMel, &ap.Runner.RNNT.Subsampling, subCache, nMels, 256, spec.EncoderDim, isFinal)
		require.NoError(t, err)
		if numNewSub > 0 {
			gotSubChunk := readTensor(t, drv, subPtr, numNewSub*spec.EncoderDim)
			gotSub = append(gotSub, gotSubChunk...)

			encPtr, err := NemotronEncoderForwardCached(gctx, subPtr, ap.Runner.RNNT, encCache, numNewSub, spec.EncoderDim, spec.NumHeads, spec.ConvKernelSize, spec.LeftContext, spec.RightContext, 1e-5, spec.DefaultPromptID, spec.NumPrompts, spec.PromptIntermediateSize)
			require.NoError(t, err)
			chunkOut := readTensor(t, drv, encPtr, numNewSub*spec.EncoderDim)
			gctx.FreeBuf(encPtr)
			got = append(got, chunkOut...)
		}
		if subPtr != nil {
			gctx.FreeBuf(subPtr)
		}
		if end >= len(pcm) {
			break
		}
	}

	require.Equal(t, len(wantSub), len(gotSub), "chunked subsampling frame count must match the whole-window reference")
	require.Equal(t, len(want), len(got), "chunked cached-path total encoder frame count must match the whole-window reference")

	dims := &nemotronRNNTDims{
		encoderDim:        spec.EncoderDim,
		predHidden:        spec.PredHidden,
		jointDim:          spec.JointDim,
		vocabSize:         spec.VocabSize,
		blankID:           spec.BlankID,
		maxSymbolsPerStep: spec.MaxSymbolsPerStep,
	}
	if dims.maxSymbolsPerStep <= 0 {
		dims.maxSymbolsPerStep = 10
	}
	dWantPtr, err := backend.AllocSlice(drv, want)
	require.NoError(t, err)
	wantText, err := NemotronGreedyDecode(gctx, dWantPtr, subLenWhole, ap.Runner.RNNT, dims, ap.Runner.Vocab)
	require.NoError(t, err)
	dGotPtr, err := backend.AllocSlice(drv, got)
	require.NoError(t, err)
	gotText, err := NemotronGreedyDecode(gctx, dGotPtr, len(got)/spec.EncoderDim, ap.Runner.RNNT, dims, ap.Runner.Vocab)
	require.NoError(t, err)
	t.Logf("one-shot decode: %q", wantText)
	t.Logf("chunked decode:  %q", gotText)
	assert.LessOrEqual(t, wordDistance(wantText, gotText), 1+len(wantText)/20, "chunked decode must stay close to the one-shot decode")
}

// wordDistance is the word-level edit distance between a and b.
func wordDistance(a, b string) int {
	aw, bw := strings.Fields(a), strings.Fields(b)
	prev := make([]int, len(bw)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(aw); i++ {
		cur := make([]int, len(bw)+1)
		cur[0] = i
		for j := 1; j <= len(bw); j++ {
			if aw[i-1] == bw[j-1] {
				cur[j] = prev[j-1]
			} else {
				cur[j] = 1 + min(prev[j-1], min(prev[j], cur[j-1]))
			}
		}
		prev = cur
	}
	return prev[len(bw)]
}

func TestNemotronPromptFusion(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const seqLen, encoderDim, numPrompts, inter = 3, 4, 5, 6

	weights := func() *NemotronPromptWeights {
		return &NemotronPromptWeights{
			Kernel0W: uploadRand(t, drv, inter*(encoderDim+numPrompts), 1),
			Kernel0B: uploadRand(t, drv, inter, 2),
			Kernel2W: uploadRand(t, drv, encoderDim*inter, 3),
			Kernel2B: uploadRand(t, drv, encoderDim, 4),
		}
	}
	host := func(w *NemotronPromptWeights, enc []float32, promptID int, withBias bool) []float32 {
		fused := encoderDim + numPrompts
		k0 := readTensor(t, drv, w.Kernel0W, inter*fused)
		k2 := readTensor(t, drv, w.Kernel2W, encoderDim*inter)
		var b0, b2 []float32
		if withBias {
			b0 = readTensor(t, drv, w.Kernel0B, inter)
			b2 = readTensor(t, drv, w.Kernel2B, encoderDim)
		}
		out := make([]float32, 0, seqLen*encoderDim)
		for f := 0; f < seqLen; f++ {
			row := make([]float32, fused)
			copy(row, enc[f*encoderDim:(f+1)*encoderDim])
			if promptID >= 0 && promptID < numPrompts {
				row[encoderDim+promptID] = 1
			}
			mid := hostLinear(k0, row, b0, inter, fused)
			for i := range mid {
				if mid[i] < 0 {
					mid[i] = 0
				}
			}
			out = append(out, hostLinear(k2, mid, b2, encoderDim, inter)...)
		}
		return out
	}

	t.Run("matches a host reference of concat, linear, relu, linear", func(t *testing.T) {
		w := weights()
		dEnc := uploadRand(t, drv, seqLen*encoderDim, 5)
		out, err := NemotronPromptFusion(ctx, dEnc, 2, w, seqLen, encoderDim, numPrompts, inter)
		require.NoError(t, err)
		want := host(w, readTensor(t, drv, dEnc, seqLen*encoderDim), 2, true)
		assertAllClose(t, want, readTensor(t, drv, out, seqLen*encoderDim), 1e-4)
	})

	t.Run("a different prompt id gives a different result", func(t *testing.T) {
		w := weights()
		dEnc := uploadRand(t, drv, seqLen*encoderDim, 5)
		a, err := NemotronPromptFusion(ctx, dEnc, 0, w, seqLen, encoderDim, numPrompts, inter)
		require.NoError(t, err)
		b, err := NemotronPromptFusion(ctx, dEnc, 4, w, seqLen, encoderDim, numPrompts, inter)
		require.NoError(t, err)
		assert.NotEqual(t, readTensor(t, drv, a, seqLen*encoderDim), readTensor(t, drv, b, seqLen*encoderDim))
	})

	t.Run("an out-of-range prompt id acts like an all-zero one-hot", func(t *testing.T) {
		w := weights()
		dEnc := uploadRand(t, drv, seqLen*encoderDim, 5)
		for _, id := range []int{-1, numPrompts, 1000} {
			out, err := NemotronPromptFusion(ctx, dEnc, id, w, seqLen, encoderDim, numPrompts, inter)
			require.NoError(t, err)
			want := host(w, readTensor(t, drv, dEnc, seqLen*encoderDim), id, true)
			assertAllClose(t, want, readTensor(t, drv, out, seqLen*encoderDim), 1e-4)
		}
	})

	t.Run("biases are optional", func(t *testing.T) {
		w := weights()
		w.Kernel0B, w.Kernel2B = nil, nil
		dEnc := uploadRand(t, drv, seqLen*encoderDim, 6)
		out, err := NemotronPromptFusion(ctx, dEnc, 1, w, seqLen, encoderDim, numPrompts, inter)
		require.NoError(t, err)
		want := host(w, readTensor(t, drv, dEnc, seqLen*encoderDim), 1, false)
		assertAllClose(t, want, readTensor(t, drv, out, seqLen*encoderDim), 1e-4)
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := NemotronPromptFusion(core.GPUContext{}, nil, 0, &NemotronPromptWeights{}, seqLen, encoderDim, numPrompts, inter)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

func TestNemotronEncoderForward(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const seqLen = 12

	t.Run("two layers plus prompt fusion give finite output of the input shape", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 2)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 1)
		out, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*enc.dim)
	})

	t.Run("a model without layers reduces to the prompt fusion", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 0)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 2)
		out, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		want, err := NemotronPromptFusion(ctx, dSub, enc.promptID, &enc.w.Prompt, seqLen, enc.dim, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		assert.Equal(t, readTensor(t, drv, want, seqLen*enc.dim), readTensor(t, drv, out, seqLen*enc.dim))
	})

	t.Run("the input buffer is not freed or modified", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 1)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 3)
		before := readTensor(t, drv, dSub, seqLen*enc.dim)
		out, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		ctx.FreeBuf(out)
		assert.Equal(t, before, readTensor(t, drv, dSub, seqLen*enc.dim))
	})

	t.Run("works without an attention band", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 1)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 4)
		out, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, 0, 0, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*enc.dim)
	})

	t.Run("a different prompt id changes the output", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 1)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 5)
		a, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, 1, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		b, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, 2, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		assert.NotEqual(t, readTensor(t, drv, a, seqLen*enc.dim), readTensor(t, drv, b, seqLen*enc.dim))
	})

	t.Run("a single call over the whole input equals one cached call", func(t *testing.T) {
		enc := newSmallEncoder(t, drv, 2)
		dSub := uploadRand(t, drv, seqLen*enc.dim, 6)
		want, err := NemotronEncoderForward(ctx, dSub, enc.w, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		cache, err := NewNemotronEncoderCache(ctx, 2, enc.dim, enc.kernel)
		require.NoError(t, err)
		defer cache.Close(ctx)
		got, err := NemotronEncoderForwardCached(ctx, dSub, enc.w, cache, seqLen, enc.dim, enc.numHeads, enc.kernel, enc.leftContext, enc.rightContext, 1e-5, enc.promptID, enc.numPrompts, enc.promptInter)
		require.NoError(t, err)
		assertAllClose(t, readTensor(t, drv, want, seqLen*enc.dim), readTensor(t, drv, got, seqLen*enc.dim), 1e-4)
	})
}

func Test_nemotronKeptCacheLen(t *testing.T) {
	for name, tc := range map[string]struct{ left, right, kLen, want int }{
		"bounded by the left context":           {6, 1, 10, 6},
		"whole chunks of the left context":      {7, 1, 10, 6},
		"the real checkpoint keeps 14 chunks":   {56, 3, 80, 56},
		"fewer frames than the left context":    {6, 1, 4, 4},
		"unlimited left context keeps all":      {0, 1, 12, 12},
		"negative left context keeps all":       {-1, 1, 12, 12},
		"exactly as many frames as the limit":   {6, 0, 6, 6},
		"a chunk of one keeps the left context": {5, 0, 12, 5},
	} {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tc.want, nemotronKeptCacheLen(tc.left, tc.right, tc.kLen))
		})
	}
}
