package core

import (
	"fmt"
	"sync/atomic"

	"github.com/siherrmann/gpuer/backend"
)

// rawWeightIDs hands out the unique pseudo addresses of raw lazy weights. They
// share the address space of lazyWeightIDs' base so a handle never aliases a
// real device pointer when a weight packer dedupes by address.
var rawWeightIDs atomic.Uint64

// LazyRawWeight is a LazyWeight for a tensor that must reach the device in its
// checkpoint encoding, byte for byte: a block-quantised matrix (Q4_0, Q4_K,
// Q6_K ...) or an f16 tensor that a kernel consumes as stored. UploadTo copies
// the bytes from the (memory-mapped) checkpoint straight into the weight pool,
// so a quantised model never exists twice in memory and no dequantisation or
// other arithmetic happens on the host.
//
// Like LazyWeight it implements backend.DevicePtr only far enough for a graph
// weight packer (Size, Uintptr).
type LazyRawWeight struct {
	name string
	data []byte
	id   uintptr
}

// NewLazyRawWeight returns a handle for the raw bytes data of the tensor name.
// data is retained (it is expected to be a zero-copy view of the checkpoint).
func NewLazyRawWeight(name string, data []byte) *LazyRawWeight {
	return &LazyRawWeight{name: name, data: data, id: lazyWeightIDBase + uintptr(1)<<60 + uintptr(rawWeightIDs.Add(1))<<8}
}

// Uintptr returns the unique pseudo address used to dedupe the weight.
func (l *LazyRawWeight) Uintptr() uintptr { return l.id }

// Size returns the size of the raw tensor in bytes.
func (l *LazyRawWeight) Size() int64 { return int64(len(l.data)) }

// Offset is not supported on a lazy weight and returns nil.
func (l *LazyRawWeight) Offset(offset int64, size int64) backend.DevicePtr { return nil }

// RawPointer returns 0: a lazy weight has no device address.
func (l *LazyRawWeight) RawPointer() uintptr { return 0 }

// Name returns the checkpoint tensor name behind the weight.
func (l *LazyRawWeight) Name() string { return l.name }

// UploadTo copies the raw tensor bytes into dst, which must be exactly Size() bytes.
func (l *LazyRawWeight) UploadTo(drv backend.GPUDriver, dst backend.DevicePtr) error {
	if drv == nil || dst == nil {
		return fmt.Errorf("lazy raw weight %q: no driver or destination", l.name)
	}
	if dst.Size() != int64(len(l.data)) {
		return fmt.Errorf("lazy raw weight %q: destination holds %d bytes, tensor has %d", l.name, dst.Size(), len(l.data))
	}
	if len(l.data) == 0 {
		return fmt.Errorf("lazy raw weight %q: empty tensor", l.name)
	}
	if err := drv.MemcpyH2D(dst, l.data); err != nil {
		return fmt.Errorf("lazy raw weight %q: upload: %w", l.name, err)
	}
	return nil
}
