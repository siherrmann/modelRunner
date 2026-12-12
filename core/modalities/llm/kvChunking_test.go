package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
)

func TestSamePlan(t *testing.T) {
	t.Run("equal sizes and bases match", func(t *testing.T) {
		assert.True(t, samePlan(
			[]int64{10, 20}, []uint64{0, 10},
			[]int64{10, 20}, []uint64{0, 10}))
	})
	t.Run("different length sizes do not match", func(t *testing.T) {
		assert.False(t, samePlan(
			[]int64{10, 20}, []uint64{0, 10},
			[]int64{10}, []uint64{0}))
	})
	t.Run("different length bases do not match", func(t *testing.T) {
		assert.False(t, samePlan(
			[]int64{10}, []uint64{0, 10},
			[]int64{10}, []uint64{0}))
	})
	t.Run("same length but different size value", func(t *testing.T) {
		assert.False(t, samePlan(
			[]int64{10, 20}, []uint64{0, 10},
			[]int64{10, 21}, []uint64{0, 10}))
	})
	t.Run("same length but different base value", func(t *testing.T) {
		assert.False(t, samePlan(
			[]int64{10, 20}, []uint64{0, 10},
			[]int64{10, 20}, []uint64{0, 11}))
	})
	t.Run("both empty match", func(t *testing.T) {
		assert.True(t, samePlan(nil, nil, []int64{}, []uint64{}))
	})
}

func TestBuildKVRegionBytes(t *testing.T) {
	t.Run("zero layers returns nil", func(t *testing.T) {
		assert.Nil(t, buildKVRegionBytes(nil, 100, 1))
	})
	t.Run("zero batch returns nil", func(t *testing.T) {
		assert.Nil(t, buildKVRegionBytes([]uint64{0, 10}, 20, 0))
	})
	t.Run("negative batch returns nil", func(t *testing.T) {
		assert.Nil(t, buildKVRegionBytes([]uint64{0, 10}, 20, -1))
	})
	t.Run("single layer, single sequence: one K region then one V region", func(t *testing.T) {
		got := buildKVRegionBytes([]uint64{0}, 5, 1)
		assert.Equal(t, []int64{20, 20}, got)
	})
	t.Run("two layers, single sequence: K planes in layer order then V planes in layer order", func(t *testing.T) {
		got := buildKVRegionBytes([]uint64{0, 10}, 15, 1)
		assert.Equal(t, []int64{40, 20, 40, 20}, got)
	})
	t.Run("two layers, two sequences: whole per-sequence [K...,V...] block repeats", func(t *testing.T) {
		got := buildKVRegionBytes([]uint64{0, 10}, 15, 2)
		want := []int64{
			40, 20, 40, 20,
			40, 20, 40, 20,
		}
		assert.Equal(t, want, got)
	})
	t.Run("result length is 2*layers*batch", func(t *testing.T) {
		got := buildKVRegionBytes([]uint64{0, 4, 9}, 20, 3)
		assert.Len(t, got, 2*3*3)
	})
}

func TestKOffStrictlyIncreasing(t *testing.T) {
	t.Run("empty kOff is trivially fine", func(t *testing.T) {
		assert.True(t, kOffStrictlyIncreasing(nil, 0))
		assert.True(t, kOffStrictlyIncreasing([]uint64{}, 100))
	})
	t.Run("single layer with room after it for V is fine", func(t *testing.T) {
		assert.True(t, kOffStrictlyIncreasing([]uint64{0}, 10))
	})
	t.Run("single layer with totalKFloats not past kOff is not fine", func(t *testing.T) {
		assert.False(t, kOffStrictlyIncreasing([]uint64{0}, 0))
	})
	t.Run("strictly increasing offsets with room for the last layer's region", func(t *testing.T) {
		assert.True(t, kOffStrictlyIncreasing([]uint64{0, 5, 12}, 20))
	})
	t.Run("repeated offset (qwen35Hybrid-style sparse layout) is rejected", func(t *testing.T) {
		assert.False(t, kOffStrictlyIncreasing([]uint64{0, 5, 5, 12}, 20))
	})
	t.Run("decreasing offset is rejected", func(t *testing.T) {
		assert.False(t, kOffStrictlyIncreasing([]uint64{0, 10, 3}, 20))
	})
	t.Run("totalKFloats exactly equal to last offset leaves no room and is rejected", func(t *testing.T) {
		assert.False(t, kOffStrictlyIncreasing([]uint64{0, 5, 12}, 12))
	})
}

// TODO: add comment
func newCPUCtx(t *testing.T) (*gpuer.Gpuer, backend.DriverContext) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() {
		g.Driver.DestroyStream(stream)
		g.Close()
	})
	return g, backend.DriverContext{Driver: g.Driver, Stream: stream}
}

func TestChunkedPool_Ensure(t *testing.T) {
	t.Run("no regions is an error", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		_, err := p.ensure(ctx, nil)
		assert.Error(t, err)
	})

	t.Run("allocates the planned chunks and returns matching bases", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		defer p.release(ctx.Driver)

		regions := []int64{1024, 2048, 4096}
		chunks, err := p.ensure(ctx, regions)
		require.NoError(t, err)

		_, _, _, wantSizes, wantBases := gkvcache.PlanKVChunks(regions)
		assert.Equal(t, wantBases, chunks.Bases)
		require.Len(t, chunks.Buffers, len(wantSizes))
		for _, b := range chunks.Buffers {
			assert.NotNil(t, b)
		}
	})

	t.Run("same plan on a second call reuses the existing buffers", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		defer p.release(ctx.Driver)

		regions := []int64{1024, 2048}
		first, err := p.ensure(ctx, regions)
		require.NoError(t, err)

		second, err := p.ensure(ctx, regions)
		require.NoError(t, err)

		require.Equal(t, len(first.Buffers), len(second.Buffers))
		for i := range first.Buffers {
			assert.Same(t, first.Buffers[i], second.Buffers[i], "unchanged plan must reuse the same allocation")
		}
	})

	t.Run("a changed plan frees the old buffers and allocates new ones", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		defer p.release(ctx.Driver)

		first, err := p.ensure(ctx, []int64{1024})
		require.NoError(t, err)
		require.Len(t, first.Buffers, 1)
		firstBuf := first.Buffers[0]

		regions := []int64{1024, 2048, 4096}
		second, err := p.ensure(ctx, regions)
		require.NoError(t, err)

		_, _, _, wantSizes, _ := gkvcache.PlanKVChunks(regions)
		require.Len(t, second.Buffers, len(wantSizes))
		assert.NotSame(t, firstBuf, second.Buffers[0], "changed plan must reallocate, not reuse")
	})

	t.Run("chunk contents are zeroed", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		defer p.release(ctx.Driver)

		chunks, err := p.ensure(ctx, []int64{256})
		require.NoError(t, err)
		require.Len(t, chunks.Buffers, 1)

		out := make([]byte, 256)
		require.NoError(t, g.Driver.MemcpyD2H(out, chunks.Buffers[0]))
		for i, b := range out {
			require.Equalf(t, byte(0), b, "byte %d is %d, not zero", i, b)
		}
	})
}

func TestChunkedPool_Release(t *testing.T) {
	t.Run("frees buffers and resets state", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"

		_, err := p.ensure(ctx, []int64{1024, 2048})
		require.NoError(t, err)
		require.NotEmpty(t, p.buffers)

		p.release(ctx.Driver)
		assert.Nil(t, p.buffers)
		assert.Nil(t, p.bases)
		assert.Nil(t, p.sizes)
	})

	t.Run("is a no-op on a zero-value pool", func(t *testing.T) {
		var p chunkedPool
		p.release(nil)
		assert.Nil(t, p.buffers)
	})

	t.Run("is idempotent", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		_, err := p.ensure(ctx, []int64{512})
		require.NoError(t, err)

		p.release(ctx.Driver)
		p.release(ctx.Driver)
		assert.Nil(t, p.buffers)
	})

	t.Run("nil driver skips freeing but still clears state", func(t *testing.T) {
		_, ctx := newCPUCtx(t)
		var p chunkedPool
		p.name = "test"
		_, err := p.ensure(ctx, []int64{512})
		require.NoError(t, err)

		p.release(nil)
		assert.Nil(t, p.buffers)
		assert.Nil(t, p.bases)
		assert.Nil(t, p.sizes)
	})
}
