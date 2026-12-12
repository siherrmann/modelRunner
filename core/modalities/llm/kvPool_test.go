package llm

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

func TestPersistentPool_ensure(t *testing.T) {
	t.Run("grows and rejects bad sizes", func(t *testing.T) {
		g, err := gpuer.New(gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer g.Close()
		stream, err := g.Driver.CreateStream()
		require.NoError(t, err)
		defer g.Driver.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: g.Driver, Stream: stream}

		var p persistentPool
		p.name = "test"
		defer p.release(g.Driver)

		_, err = p.ensure(ctx, g.Engine, 0)
		assert.Error(t, err, "a non-positive size is a caller bug, not a silent no-op")

		small, err := p.ensure(ctx, g.Engine, 1024)
		require.NoError(t, err)
		require.NotNil(t, small)

		again, err := p.ensure(ctx, g.Engine, 512)
		require.NoError(t, err)
		assert.Equal(t, small, again)

		bigger, err := p.ensure(ctx, g.Engine, 8192)
		require.NoError(t, err)
		require.NotNil(t, bigger)
		assert.Equal(t, int64(8192), p.bytes)

		p.release(g.Driver)
		assert.Nil(t, p.buf)
		assert.Zero(t, p.bytes)
		p.release(g.Driver)
	})

	t.Run("zeroes every byte on the default backend", func(t *testing.T) {
		if os.Getenv("CODER_E2E") != "1" {
			t.Skip("allocates 256 MB on the GPU backend: set CODER_E2E=1")
		}
		g, err := gpuer.New(gpuer.PLATFORM_AUTO)
		require.NoErrorf(t, err, "no GPU backend available: %v", err)
		defer g.Close()
		stream, err := g.Driver.CreateStream()
		require.NoError(t, err)
		defer g.Driver.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: g.Driver, Stream: stream}

		const n = 64 << 20
		sizeBytes := int64(n) * 4

		var p persistentPool
		p.name = "test"
		defer p.release(g.Driver)

		buf, err := p.ensure(ctx, g.Engine, sizeBytes)
		require.NoError(t, err)

		ones := make([]byte, sizeBytes)
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(ones[i*4:], math.Float32bits(1.0))
		}
		require.NoError(t, g.Driver.MemcpyH2D(buf, ones))

		buf2, err := p.ensure(ctx, g.Engine, sizeBytes)
		require.NoError(t, err)
		assert.Equal(t, buf, buf2, "a same-size request must reuse the allocation")
		require.NoError(t, g.Driver.SynchronizeDevice())

		out := make([]byte, sizeBytes)
		require.NoError(t, g.Driver.MemcpyD2H(out, buf2))
		for i := 0; i < n; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(out[i*4:]))
			require.Equalf(t, float32(0), v, "element %d of %d is %v, not zero -- the zero pass does not cover the whole buffer", i, n, v)
		}
	})

	t.Run("zeroes the whole buffer on the CPU backend", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		const n = 1 << 16
		var p persistentPool
		p.name = "test"
		defer p.release(g.Driver)

		buf, err := p.ensure(ctx, g.Engine, n*4)
		require.NoError(t, err)
		ones := make([]float32, n)
		for i := range ones {
			ones[i] = 1
		}
		require.NoError(t, g.Driver.MemcpyH2D(buf, sliceAsBytes(ones)))

		again, err := p.ensure(ctx, g.Engine, n*4)
		require.NoError(t, err)
		assert.Equal(t, buf, again, "a same-size request reuses the allocation")
		out := make([]float32, n)
		require.NoError(t, g.Driver.SynchronizeDevice())
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(out), again))
		for i, v := range out {
			require.Equalf(t, float32(0), v, "element %d of %d is not zero: the zero pass must cover the whole buffer", i, n)
		}
	})

	t.Run("a pool that zeroes only when fresh keeps its content", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		const n = 1 << 12
		p := persistentPool{name: "kv", zeroOnlyWhenFresh: true}
		defer p.release(g.Driver)

		buf, err := p.ensure(ctx, g.Engine, n*4)
		require.NoError(t, err)
		ones := make([]float32, n)
		for i := range ones {
			ones[i] = 1
		}
		require.NoError(t, g.Driver.MemcpyH2D(buf, sliceAsBytes(ones)))
		_, err = p.ensure(ctx, g.Engine, n*4)
		require.NoError(t, err)
		out := make([]float32, n)
		require.NoError(t, g.Driver.SynchronizeDevice())
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(out), buf))
		assert.Equal(t, ones, out, "only a fresh allocation is cleared, a reused one keeps its content")
	})

	t.Run("growing frees the smaller buffer first", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		var p persistentPool
		p.name = "grow"
		defer p.release(g.Driver)
		cd := &countingDriver{GPUDriver: g.Driver}
		cctx := backend.DriverContext{Driver: cd, Stream: ctx.Stream}
		_, err := p.ensure(cctx, g.Engine, 1024)
		require.NoError(t, err)
		_, err = p.ensure(cctx, g.Engine, 4096)
		require.NoError(t, err)
		assert.Equal(t, 2, cd.allocs)
		assert.Equal(t, 1, cd.frees, "the smaller buffer is freed before the larger one is used")
		assert.Equal(t, int64(4096), p.bytes)
	})

	t.Run("an allocation failure is reported", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		p := persistentPool{name: "failing"}
		bad := backend.DriverContext{Driver: failingDriver{GPUDriver: g.Driver, failAlloc: true}, Stream: ctx.Stream}
		buf, err := p.ensure(bad, g.Engine, 1024)
		require.Error(t, err)
		assert.ErrorContains(t, err, "failing pool: alloc 1024 bytes")
		assert.Nil(t, buf)
		assert.Nil(t, p.buf)
	})

	t.Run("file backing is used or reported", func(t *testing.T) {
		g, ctx := newCPUCtx(t)
		p := persistentPool{name: "disk", filePath: filepath.Join(t.TempDir(), "kv.bin")}
		defer p.release(g.Driver)
		buf, err := p.ensure(ctx, g.Engine, 1<<20)
		if err != nil {
			assert.ErrorContains(t, err, "file backing", "platforms without file backing say so")
			return
		}
		assert.NotNil(t, buf)
		if p.file == nil {
			assert.False(t, p.useFile(), "a driver that cannot map files drops back to device memory")
		}
	})

	t.Run("a negative size is refused", func(t *testing.T) {
		var p persistentPool
		p.name = "neg"
		buf, err := p.ensure(backend.DriverContext{}, nil, -5)
		assert.ErrorContains(t, err, "non-positive size -5")
		assert.Nil(t, buf)
	})
}

func TestPersistentPool_useFile(t *testing.T) {
	t.Run("nil pool", func(t *testing.T) {
		var p *persistentPool
		assert.False(t, p.useFile())
	})
	t.Run("no scratch path", func(t *testing.T) {
		assert.False(t, (&persistentPool{}).useFile())
	})
	t.Run("a scratch path", func(t *testing.T) {
		assert.True(t, (&persistentPool{filePath: "/tmp/kv.bin"}).useFile())
	})
}

func TestPersistentPool_release(t *testing.T) {
	g, ctx := newCPUCtx(t)
	t.Run("frees the buffer and forgets it", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		p := persistentPool{name: "r"}
		_, err := p.ensure(backend.DriverContext{Driver: cd, Stream: ctx.Stream}, g.Engine, 512)
		require.NoError(t, err)
		p.release(cd)
		assert.Equal(t, 1, cd.frees)
		assert.Nil(t, p.buf)
		assert.Zero(t, p.bytes)
	})
	t.Run("is safe twice and on an empty pool", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		var p persistentPool
		assert.NotPanics(t, func() {
			p.release(cd)
			p.release(nil)
		})
		assert.Zero(t, cd.frees)
	})
	t.Run("without a driver the buffer is only forgotten", func(t *testing.T) {
		p := persistentPool{name: "r"}
		_, err := p.ensure(ctx, g.Engine, 512)
		require.NoError(t, err)
		buf := p.buf
		p.release(nil)
		assert.Nil(t, p.buf)
		assert.NoError(t, g.Driver.Free(buf))
	})
}

func Test_warnIfOversubscribed(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("silent when the allocation fits", func(t *testing.T) {
		d := memDriver{GPUDriver: g.Driver, free: 10 << 30, total: 16 << 30}
		out := captureStderr(t, func() { warnIfOversubscribed(d, "kv pool", 1<<30) })
		assert.Empty(t, out)
	})
	t.Run("names the pool and the numbers when it does not", func(t *testing.T) {
		d := memDriver{GPUDriver: g.Driver, free: 1 << 30, total: 16 << 30}
		out := captureStderr(t, func() { warnIfOversubscribed(d, "kv pool", 4<<30) })
		assert.Contains(t, out, "kv pool")
		assert.Contains(t, out, "4.00 GB")
		assert.Contains(t, out, "1.00 GB")
		assert.Contains(t, out, "16.00 GB")
	})
	t.Run("silent for a driver that cannot report memory", func(t *testing.T) {
		out := captureStderr(t, func() { warnIfOversubscribed(struct{ backend.GPUDriver }{g.Driver}, "x", 1<<40) })
		assert.Empty(t, out)
	})
	t.Run("silent when the total is unknown or the size is not positive", func(t *testing.T) {
		d := memDriver{GPUDriver: g.Driver, free: 1, total: 0}
		out := captureStderr(t, func() {
			warnIfOversubscribed(d, "x", 1<<40)
			warnIfOversubscribed(memDriver{GPUDriver: g.Driver, free: 1, total: 100}, "x", 0)
		})
		assert.Empty(t, out)
	})
}
