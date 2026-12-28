package llm

import (
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
)

// kvMemory allocates the buffers of a KV pool in the place RunnerOptions.KVOffload names.
type kvMemory interface {
	// alloc returns n bytes that kernels can address, whether they are zero already, and what gives them back.
	alloc(drv backend.GPUDriver, name string, n int64) (buf backend.DevicePtr, zeroed bool, free func(), err error)
}

// newKVMemory returns the memory of a setting, or an error when the device cannot use it.
func newKVMemory(offload core.KVOffload, drv backend.GPUDriver) (kvMemory, error) {
	switch offload {
	case core.KV_OFFLOAD_RAM:
		return hostKVMemory{}, nil
	case core.KV_OFFLOAD_DISK:
		if _, ok := drv.(backend.HostMapper); !ok {
			return nil, fmt.Errorf("KV offload disk: this device (%s) cannot map a file, use KV offload ram for a longer context", drv.Name())
		}
		return fileKVMemory{dir: os.TempDir()}, nil
	default:
		return deviceKVMemory{}, nil
	}
}

// deviceKVMemory is ordinary device memory.
type deviceKVMemory struct{}

func (deviceKVMemory) alloc(drv backend.GPUDriver, name string, n int64) (backend.DevicePtr, bool, func(), error) {
	warnIfOversubscribed(drv, name+" pool", n)
	buf, err := drv.Alloc(n)
	if err != nil {
		return nil, false, nil, fmt.Errorf("alloc %d bytes: %w", n, err)
	}
	if buf == nil {
		return nil, false, nil, fmt.Errorf("alloc %d bytes: the driver returned no buffer", n)
	}
	return buf, false, func() { _ = drv.Free(buf) }, nil
}

// hostKVMemory is host memory the device works on in place. A driver without pinned allocations (CPU, unified memory) has only host memory.
type hostKVMemory struct{}

func (hostKVMemory) alloc(drv backend.GPUDriver, name string, n int64) (backend.DevicePtr, bool, func(), error) {
	pinner, ok := drv.(backend.PinnedAllocator)
	if !ok {
		return deviceKVMemory{}.alloc(drv, name, n)
	}
	host, buf, err := pinner.AllocPinned(n)
	if err != nil {
		return nil, false, nil, fmt.Errorf("alloc %d bytes of pinned host memory: %w", n, err)
	}
	clear(host)
	return buf, true, func() { _ = pinner.FreePinned(host) }, nil
}

// fileKVMemory maps one scratch file per buffer.
type fileKVMemory struct{ dir string }

func (m fileKVMemory) alloc(drv backend.GPUDriver, _ string, n int64) (backend.DevicePtr, bool, func(), error) {
	file, err := gkvcache.NewKVFileBacking(drv, filepath.Join(m.dir, fmt.Sprintf("gpuer-kv-%d-%d.bin", os.Getpid(), nextColdFileID())), n)
	if err != nil {
		return nil, false, nil, err
	}
	return file.Buffer(), true, file.Close, nil // a new file reads as zeros
}

// kvBudgetFor is the size limit of a KV pool in the place offload names. explicit (RunnerOptions.KVBudgetBytes) counts except for a file, which only the disk bounds.
// A requested context length may take half of the device or pinned memory: whoever asks for it wants it at the expense of the weights.
func kvBudgetFor(offload core.KVOffload, drv backend.GPUDriver, explicit int64, gpuLimitMB, contextLength int) int64 {
	switch {
	case offload == core.KV_OFFLOAD_DISK:
		return DiskKVBudget(drv, os.TempDir())
	case offload == core.KV_OFFLOAD_RAM && explicit > 0:
		return min(explicit, pinnableHostBytes(drv))
	case offload == core.KV_OFFLOAD_RAM:
		if contextLength > 0 {
			return pinnableHostBytes(drv) / 2
		}
		return pinnableHostBytes(drv) / 4 // the experts of a mixture-of-experts model share the rest
	case explicit <= 0 && contextLength > 0:
		device := int64(gpuLimitMB) << 20
		if mi, ok := drv.(backend.MemoryInfoer); ok && device <= 0 {
			_, device = mi.FreeMemory()
		}
		return max(resolveKVBudgetBytes(0, gpuLimitMB), device/2)
	default:
		return resolveKVBudgetBytes(explicit, gpuLimitMB)
	}
}

// PINNABLE_RAM_SHARE is how much of the physical RAM one process pins for the GPU. The Windows HIP runtime stops accepting pinned memory at roughly
// 36.5 % of it: the next copy fails with code 719 and the process aborts (21.1 GiB of 61.6 GiB ran, 21.56 GiB aborted).
const PINNABLE_RAM_SHARE = 0.32

// pinnableHostBytes is how much more host memory may be pinned for the GPU: KV cache, streamed layers and experts of every model in the process
// together. It is unbounded where the physical RAM is unknown.
func pinnableHostBytes(drv backend.GPUDriver) int64 {
	ram := totalPhysicalBytes()
	if ram == 0 {
		return math.MaxInt64
	}
	limit := int64(float64(ram) * PINNABLE_RAM_SHARE)
	if p, ok := drv.(backend.PinnedAllocator); ok {
		limit = max(0, limit-p.PinnedBytes())
	}
	return limit
}
