package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

func TestNemotronConvModule(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const dim, kernelSize, seqLen = 8, 5, 12

	t.Run("output has the input shape and is finite", func(t *testing.T) {
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		dIn := uploadRand(t, drv, seqLen*dim, 11)
		out, err := NemotronConvModule(ctx, dIn, layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		assertFinite(t, drv, out, seqLen*dim)
	})

	t.Run("deterministic for identical inputs", func(t *testing.T) {
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		dIn := uploadRand(t, drv, seqLen*dim, 12)
		a, err := NemotronConvModule(ctx, dIn, layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		b, err := NemotronConvModule(ctx, dIn, layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		assert.Equal(t, readTensor(t, drv, a, seqLen*dim), readTensor(t, drv, b, seqLen*dim))
	})

	t.Run("causal: changing a later frame leaves earlier outputs untouched", func(t *testing.T) {
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		in := readTensor(t, drv, uploadRand(t, drv, seqLen*dim, 13), seqLen*dim)
		base, err := NemotronConvModule(ctx, uploadFloats(t, drv, in), layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		want := readTensor(t, drv, base, seqLen*dim)

		changed := append([]float32(nil), in...)
		for c := 0; c < dim; c++ {
			changed[(seqLen-1)*dim+c] += 3
		}
		out, err := NemotronConvModule(ctx, uploadFloats(t, drv, changed), layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		got := readTensor(t, drv, out, seqLen*dim)
		assert.Equal(t, want[:(seqLen-1)*dim], got[:(seqLen-1)*dim])
		assert.NotEqual(t, want[(seqLen-1)*dim:], got[(seqLen-1)*dim:], "the last frame itself must change")
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := NemotronConvModule(core.GPUContext{}, nil, &NemotronEncoderLayer{}, seqLen, dim, kernelSize, 1e-5)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

func TestNewNemotronConvCache(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("starts zeroed", func(t *testing.T) {
		const dim, kernelSize = 8, 9
		cache, err := NewNemotronConvCache(ctx, dim, kernelSize)
		require.NoError(t, err)
		defer cache.Close(ctx)

		out := readTensor(t, drv, cache.Tail, dim*(kernelSize-1))
		for i, v := range out {
			assert.Zerof(t, v, "cache element %d must start at zero (no real preceding audio exists yet)", i)
		}
	})

	t.Run("records its geometry", func(t *testing.T) {
		cache, err := NewNemotronConvCache(ctx, 6, 5)
		require.NoError(t, err)
		defer cache.Close(ctx)
		assert.Equal(t, 6, cache.dim)
		assert.Equal(t, 4, cache.padFrames)
		assert.NotNil(t, cache.Tail)
	})
}

func TestNemotronConvCache_Close(t *testing.T) {
	ctx := newNemotronTestCtx(t)

	t.Run("releases the tail", func(t *testing.T) {
		cache, err := NewNemotronConvCache(ctx, 4, 3)
		require.NoError(t, err)
		cache.Close(ctx)
		assert.Nil(t, cache.Tail)
	})

	t.Run("closing twice is safe", func(t *testing.T) {
		cache, err := NewNemotronConvCache(ctx, 4, 3)
		require.NoError(t, err)
		cache.Close(ctx)
		assert.NotPanics(t, func() { cache.Close(ctx) })
	})

	t.Run("a nil cache is safe", func(t *testing.T) {
		var cache *NemotronConvCache
		assert.NotPanics(t, func() { cache.Close(ctx) })
	})
}

func TestNemotronConvModuleCached(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("chunked evaluation reproduces the whole-window output exactly", func(t *testing.T) {
		const (
			dim        = 16
			kernelSize = 9
			seqLen     = 37
		)
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		dIn := uploadRand(t, drv, seqLen*dim, 200)

		wantPtr, err := NemotronConvModule(ctx, dIn, layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		want := make([]float32, seqLen*dim)
		require.NoError(t, backend.ReadSlice(drv, wantPtr, want))
		ctx.FreeBuf(wantPtr)

		readInputChunk := func(start, n int) backend.DevicePtr {
			buf := make([]float32, n*dim)
			require.NoError(t, backend.ReadSlice(drv, dIn.Offset(int64(start*dim)*4, int64(n*dim*4)), buf))
			p, err := backend.AllocSlice(drv, buf)
			require.NoError(t, err)
			return p
		}

		for _, chunkSizes := range [][]int{
			{seqLen},
			{1, 1, 1, 1, 1, 32},
			{4, 4, 4, 4, 4, 4, 4, 9},
			{9, 9, 9, 9, 1},
		} {
			total := 0
			for _, c := range chunkSizes {
				total += c
			}
			require.Equalf(t, seqLen, total, "chunkSizes %v must partition seqLen exactly", chunkSizes)

			cache, err := NewNemotronConvCache(ctx, dim, kernelSize)
			require.NoError(t, err)

			var got []float32
			pos := 0
			for _, n := range chunkSizes {
				dChunk := readInputChunk(pos, n)
				outPtr, err := NemotronConvModuleCached(ctx, dChunk, layer, cache, n, dim, kernelSize, 1e-5)
				require.NoError(t, err)
				ctx.FreeBuf(dChunk)

				chunkOut := make([]float32, n*dim)
				require.NoError(t, backend.ReadSlice(drv, outPtr, chunkOut))
				ctx.FreeBuf(outPtr)
				got = append(got, chunkOut...)
				pos += n
			}
			cache.Close(ctx)

			require.Equal(t, len(want), len(got), "chunking %v: output length must match the whole-window call", chunkSizes)
			for i := range want {
				assert.Equalf(t, want[i], got[i], "chunking %v: element %d (frame %d, channel %d) diverged from the whole-window NemotronConvModule output", chunkSizes, i, i/dim, i%dim)
			}
		}
	})

	t.Run("the cache tail is updated by a call", func(t *testing.T) {
		const dim, kernelSize, qLen = 8, 5, 6
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		cache, err := NewNemotronConvCache(ctx, dim, kernelSize)
		require.NoError(t, err)
		defer cache.Close(ctx)

		dIn := uploadRand(t, drv, qLen*dim, 21)
		out, err := NemotronConvModuleCached(ctx, dIn, layer, cache, qLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		ctx.FreeBuf(out)

		tail := readTensor(t, drv, cache.Tail, dim*(kernelSize-1))
		nonZero := 0
		for _, v := range tail {
			if v != 0 {
				nonZero++
			}
		}
		assert.Positive(t, nonZero, "after real input the tail must hold recent activations")
	})

	t.Run("a chunk shorter than the kernel still keeps history across calls", func(t *testing.T) {
		const dim, kernelSize, seqLen = 8, 9, 5
		layer := newNemotronConvTestLayer(t, drv, dim, kernelSize)
		dIn := uploadRand(t, drv, seqLen*dim, 22)
		wantPtr, err := NemotronConvModule(ctx, dIn, layer, seqLen, dim, kernelSize, 1e-5)
		require.NoError(t, err)
		want := readTensor(t, drv, wantPtr, seqLen*dim)

		cache, err := NewNemotronConvCache(ctx, dim, kernelSize)
		require.NoError(t, err)
		defer cache.Close(ctx)
		in := readTensor(t, drv, dIn, seqLen*dim)
		var got []float32
		for f := 0; f < seqLen; f++ {
			dFrame := uploadFloats(t, drv, in[f*dim:(f+1)*dim])
			out, err := NemotronConvModuleCached(ctx, dFrame, layer, cache, 1, dim, kernelSize, 1e-5)
			require.NoError(t, err)
			got = append(got, readTensor(t, drv, out, dim)...)
		}
		assert.Equal(t, want, got)
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := NemotronConvModuleCached(core.GPUContext{}, nil, &NemotronEncoderLayer{}, &NemotronConvCache{}, 1, 4, 3, 1e-5)
		assert.ErrorContains(t, err, "MathEngine")
	})
}
