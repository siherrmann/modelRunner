package core

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	bmocks "github.com/siherrmann/gpuer/backend/mocks"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core/mocks"
)

func TestGPUContext_DriverContext(t *testing.T) {
	d, stream := newCPUDriver(t)

	t.Run("DriverContext extraction", func(t *testing.T) {
		ctx := GPUContext{Driver: d, Stream: stream}
		dCtx := ctx.DriverContext()
		assert.Equal(t, d, dCtx.Driver)
		assert.Equal(t, stream, dCtx.Stream)
	})

	t.Run("zero context yields zero DriverContext", func(t *testing.T) {
		dCtx := GPUContext{}.DriverContext()
		assert.Nil(t, dCtx.Driver)
		assert.Nil(t, dCtx.Stream)
	})
}

func TestGPUContext_AllocBuf(t *testing.T) {
	d, stream := newCPUDriver(t)
	pool := gkvcache.NewBufferPool(d)
	t.Cleanup(func() { _ = pool.Clear() })

	t.Run("with BufferPool", func(t *testing.T) {
		ctx := GPUContext{Driver: d, Stream: stream, BufferPool: pool}
		buf, err := ctx.AllocBuf(1024)
		require.NoError(t, err)
		require.NotNil(t, buf)
		assert.GreaterOrEqual(t, buf.Size(), int64(1024))
		ctx.FreeBuf(buf)
	})

	t.Run("Driver fallback", func(t *testing.T) {
		ctx := GPUContext{Driver: d, Stream: stream}
		buf, err := ctx.AllocBuf(1024)
		require.NoError(t, err)
		require.NotNil(t, buf)
		assert.Equal(t, int64(1024), buf.Size())
		ctx.FreeBuf(buf)
	})

	t.Run("error when no driver or pool", func(t *testing.T) {
		ctx := GPUContext{}
		buf, err := ctx.AllocBuf(1024)
		assert.ErrorContains(t, err, "no driver or buffer pool")
		assert.Nil(t, buf)
	})

	t.Run("against a mocked BufferAllocator", func(t *testing.T) {
		allocator := mocks.NewMockBufferAllocator(t)
		wantBuf, err := d.Alloc(64)
		require.NoError(t, err)
		allocator.EXPECT().Get(int64(1024)).Return(wantBuf, nil).Once()

		ctx := GPUContext{Driver: d, Stream: stream, BufferPool: allocator}
		buf, err := ctx.AllocBuf(1024)
		require.NoError(t, err)
		assert.Same(t, wantBuf, buf)
	})

	t.Run("propagates the allocator error instead of falling back to Driver", func(t *testing.T) {
		allocator := mocks.NewMockBufferAllocator(t)
		wantErr := errors.New("pool exhausted")
		allocator.EXPECT().Get(int64(1024)).Return(nil, wantErr).Once()

		ctx := GPUContext{Driver: d, Stream: stream, BufferPool: allocator}
		buf, err := ctx.AllocBuf(1024)
		assert.ErrorIs(t, err, wantErr)
		assert.Nil(t, buf)
	})

	t.Run("propagates the driver error", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		wantErr := errors.New("out of memory")
		drv.EXPECT().Alloc(int64(8)).Return(nil, wantErr).Once()

		buf, err := GPUContext{Driver: drv}.AllocBuf(8)
		assert.ErrorIs(t, err, wantErr)
		assert.Nil(t, buf)
	})
}

func TestGPUContext_FreeBuf(t *testing.T) {
	d, stream := newCPUDriver(t)

	t.Run("nil pointer is a no-op", func(t *testing.T) {
		// strict mocks fail the test on any unexpected call
		allocator := mocks.NewMockBufferAllocator(t)
		drv := bmocks.NewMockGPUDriver(t)
		assert.NotPanics(t, func() {
			GPUContext{Driver: drv, BufferPool: allocator}.FreeBuf(nil)
		})
	})

	t.Run("returns the buffer to the pool", func(t *testing.T) {
		allocator := mocks.NewMockBufferAllocator(t)
		buf, err := d.Alloc(64)
		require.NoError(t, err)
		allocator.EXPECT().Put(buf).Once()

		GPUContext{Driver: d, Stream: stream, BufferPool: allocator}.FreeBuf(buf)
	})

	t.Run("frees via driver without pool", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		ptr := bmocks.NewMockDevicePtr(t)
		drv.EXPECT().Free(ptr).Return(nil).Once()

		GPUContext{Driver: drv}.FreeBuf(ptr)
	})

	t.Run("driver free error is swallowed", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		ptr := bmocks.NewMockDevicePtr(t)
		drv.EXPECT().Free(ptr).Return(errors.New("double free")).Once()

		assert.NotPanics(t, func() { GPUContext{Driver: drv}.FreeBuf(ptr) })
	})

	t.Run("without driver and pool nothing happens", func(t *testing.T) {
		ptr := bmocks.NewMockDevicePtr(t)
		assert.NotPanics(t, func() { GPUContext{}.FreeBuf(ptr) })
	})
}
