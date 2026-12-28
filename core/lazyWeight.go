package core

import (
	"fmt"
	"sync/atomic"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// lazyWeightIDs hands out the unique pseudo addresses of lazy weights. They start
// far above any real device pointer so a lazy handle never aliases one when a
// weight packer dedupes by address.
var lazyWeightIDs atomic.Uint64

const lazyWeightIDBase = uintptr(1) << 62

// LazyWeight is a weight that has a size but no device memory of its own. A
// compiled graph packs its weights into one device pool; a model that is larger
// than half the device memory cannot afford a resident copy of every tensor next
// to that pool. A lazy weight is therefore only a handle: the graph's weight
// packer asks it to upload straight into its slot of the pool (UploadTo), reading
// the tensor from the checkpoint at that moment and dropping the host copy again.
//
// It implements backend.DevicePtr only far enough for the packer (Size, Uintptr);
// it cannot be passed to a kernel or sliced.
type LazyWeight struct {
	provider TensorFloat32Provider
	name     string
	bytes    int64
	id       uintptr
}

// Uintptr returns the unique pseudo address used to dedupe the weight.
func (l *LazyWeight) Uintptr() uintptr { return l.id }

// Size returns the size in bytes of the float32 tensor.
func (l *LazyWeight) Size() int64 { return l.bytes }

// Offset is not supported on a lazy weight and returns nil.
func (l *LazyWeight) Offset(offset int64, size int64) backend.DevicePtr { return nil }

// RawPointer returns 0: a lazy weight has no device address.
func (l *LazyWeight) RawPointer() uintptr { return 0 }

// Name returns the checkpoint tensor name behind the weight.
func (l *LazyWeight) Name() string { return l.name }

// UploadTo reads the tensor from the checkpoint as float32 and copies it into dst,
// which must be exactly Size() bytes. The host copy is not retained.
func (l *LazyWeight) UploadTo(drv backend.GPUDriver, dst backend.DevicePtr) error {
	if drv == nil || dst == nil {
		return fmt.Errorf("lazy weight %q: no driver or destination", l.name)
	}
	t, err := l.provider.GetTensorFloat32(l.name)
	if err != nil {
		return fmt.Errorf("lazy weight %q: %w", l.name, err)
	}
	if int64(len(t))*4 != l.bytes {
		return fmt.Errorf("lazy weight %q: tensor has %d bytes, expected %d", l.name, len(t)*4, l.bytes)
	}
	if err := drv.MemcpyH2D(dst, Float32ToBytes(t)); err != nil {
		return fmt.Errorf("lazy weight %q: upload: %w", l.name, err)
	}
	return nil
}

// providerName returns the name under which the provider holds the tensor
// requested as name, without reading the tensor.
func (wm *ModelLoader) providerName(name string) (string, bool) {
	prov := wm.getProvider()
	if prov == nil {
		return "", false
	}
	if wm.Resolver != nil {
		if r := wm.Resolver.ResolveKey(name); prov.HasTensor(r) {
			return r, true
		}
	}
	if prov.HasTensor(name) {
		return name, true
	}
	return "", false
}

// lazyWeight returns the lazy handle for name (cached), or nil when the provider
// cannot tell the tensor's size without reading it.
func (wm *ModelLoader) lazyWeight(name string) *LazyWeight {
	wm.mu.RLock()
	if l, ok := wm.lazy[name]; ok {
		wm.mu.RUnlock()
		return l
	}
	wm.mu.RUnlock()

	pn, ok := wm.providerName(name)
	if !ok {
		return nil
	}
	ip, ok := wm.getProvider().(interface {
		GetTensorInfo(string) (formats.TensorInfo, bool)
	})
	if !ok {
		return nil
	}
	info, ok := ip.GetTensorInfo(pn)
	if !ok || len(info.Dims) == 0 {
		return nil
	}
	n := int64(1)
	for _, d := range info.Dims {
		n *= intconv.To[int64](d)
	}
	l := &LazyWeight{provider: wm.getProvider(), name: pn, bytes: n * 4, id: lazyWeightIDBase + uintptr(lazyWeightIDs.Add(1))<<8}
	wm.mu.Lock()
	wm.lazy[name] = l
	wm.mu.Unlock()
	return l
}
