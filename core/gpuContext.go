package core

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
)

// WeightResolver abstracts GPU and CPU weight lookups.
type WeightResolver interface {
	GetGPUWeight(name string) backend.DevicePtr
	HasWeight(name string) bool
	GetTensor(name string) ([]float32, error)
}

// BufferAllocator abstracts pooled device-buffer allocation, satisfied today
// by *gkvcache.BufferPool. An interface rather than the concrete type so
// GPUContext-dependent code can be tested against a mockery mock instead of
// a real GPU-backed pool.
type BufferAllocator interface {
	Get(size int64) (backend.DevicePtr, error)
	Put(ptr backend.DevicePtr)
}

var _ BufferAllocator = (*gkvcache.BufferPool)(nil)

// GPUContext carries active hardware driver, stream, VRAM buffer pool, and weight manager.
type GPUContext struct {
	Driver     backend.GPUDriver
	Stream     backend.Stream
	BufferPool BufferAllocator
	Weights    WeightResolver
}

// TODO: add comment
func (ctx GPUContext) DriverContext() backend.DriverContext {
	return backend.DriverContext{
		Driver: ctx.Driver,
		Stream: ctx.Stream,
	}
}

// TODO: add comment
func (ctx GPUContext) AllocBuf(size int64) (backend.DevicePtr, error) {
	if ctx.BufferPool != nil {
		return ctx.BufferPool.Get(size)
	}
	if ctx.Driver != nil {
		return ctx.Driver.Alloc(size)
	}
	return nil, fmt.Errorf("no driver or buffer pool configured in GPUContext")
}

// TODO: add comment
func (ctx GPUContext) FreeBuf(ptr backend.DevicePtr) {
	if ptr == nil {
		return
	}
	if ctx.BufferPool != nil {
		ctx.BufferPool.Put(ptr)
		return
	}
	if ctx.Driver != nil {
		_ = ctx.Driver.Free(ptr)
	}
}
