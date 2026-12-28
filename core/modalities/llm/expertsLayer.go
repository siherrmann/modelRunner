package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// expertLayer holds the experts of one routed layer: the first hot places are in VRAM, the next warm ones in host memory that the GPU reads in place;
// experts beyond both are cold (expertsCold.go). All experts of a layer have the same size, so any two of them can change places. For that the host
// memory has one place more than it has experts.
type expertLayer struct {
	unit      int64
	hot, warm int
	vram      backend.DevicePtr
	host      *hostBlock // nil without places in host memory
	place     []int32    // per expert, coldExpert = none
	spare     int32      // the free place in host memory
}

// newExpertLayer allocates the places of a layer. Expert e starts at place e as far as there are places, and the last place is the free one.
func newExpertLayer(driver backend.GPUDriver, unit int64, experts, hot, warm int) (*expertLayer, error) {
	y := &expertLayer{unit: unit, hot: hot, warm: warm, place: make([]int32, experts), spare: intconv.To[int32](hot + warm)}
	for e := range y.place {
		if y.place[e] = int32(e); e >= hot+warm {
			y.place[e] = coldExpert
		}
	}
	if hot > 0 {
		var err error
		if y.vram, err = driver.Alloc(int64(hot) * unit); err != nil {
			return nil, fmt.Errorf("%d MB of VRAM: %w", int64(hot)*unit>>20, err)
		}
	}
	if n := hostPlaces(hot, warm); n > 0 {
		var err error
		if y.host, err = newHostBlock(driver, int64(n)*unit); err != nil {
			y.close(driver)
			return nil, fmt.Errorf("%d MB of host memory: %w", int64(n)*unit>>20, err)
		}
	}
	return y, nil
}

// hostPlaces is how many places in host memory a layer with hot experts in VRAM and warm ones in host memory needs.
func hostPlaces(hot, warm int) int {
	if hot == 0 || warm == 0 {
		return warm
	}
	return warm + 1
}

// hostBlock is host memory that the GPU can read.
type hostBlock struct {
	bytes  []byte
	device backend.DevicePtr // the address of bytes for the GPU
	free   func() error      // nil once it is closed
}

// newHostBlock allocates n bytes: pinned by the driver, or, where device memory is host memory, a plain allocation of the driver.
func newHostBlock(driver backend.GPUDriver, n int64) (*hostBlock, error) {
	if pinned, ok := driver.(backend.PinnedAllocator); ok {
		bytes, device, err := pinned.AllocPinned(n)
		if err != nil {
			return nil, err
		}
		return &hostBlock{bytes, device, func() error { return pinned.FreePinned(bytes) }}, nil
	}
	device, err := driver.Alloc(n)
	if err != nil {
		return nil, err
	}
	shared, ok := device.(interface{ Bytes() []byte })
	if !ok {
		_ = driver.Free(device)
		return nil, fmt.Errorf("the driver %s has no memory that both sides can use", driver.Name())
	}
	return &hostBlock{shared.Bytes()[:n], device, func() error { return driver.Free(device) }}, nil
}

// close frees the memory. Idempotent.
func (b *hostBlock) close() {
	if b != nil && b.free != nil {
		_ = b.free()
		b.free = nil
	}
}

// expertAddress is the address the expert kernels dereference for p. CUDA and ROCm device pointers are plain addresses in the space of the GPU. Metal
// has two: RawPointer is that of the CPU, and a shader that follows it reads zeros instead of failing.
func expertAddress(p backend.DevicePtr) uint64 {
	if g, ok := p.(interface{ GPUAddress() uintptr }); ok {
		if a := g.GPUAddress(); a != 0 {
			return uint64(a)
		}
	}
	return uint64(p.RawPointer())
}

// address is where the GPU finds the expert at a place.
func (y *expertLayer) address(place int32) uint64 {
	if int(place) < y.hot {
		return expertAddress(y.vram) + intconv.Wrap[uint64](place)*intconv.To[uint64](y.unit)
	}
	return expertAddress(y.host.device) + intconv.To[uint64](int(place)-y.hot)*intconv.To[uint64](y.unit)
}

// buffers are the allocations that the addresses point into.
func (y *expertLayer) buffers() (out []backend.DevicePtr) {
	if y.vram != nil {
		out = append(out, y.vram)
	}
	if y.host != nil {
		out = append(out, y.host.device)
	}
	return out
}

// hostPlace is the memory of a place outside VRAM.
func (y *expertLayer) hostPlace(place int32) []byte {
	return y.host.bytes[int64(int(place)-y.hot)*y.unit:][:y.unit]
}

// swap moves expert out from VRAM to the free place in host memory, and expert in to where it was. The GPU must not be reading either.
func (y *expertLayer) swap(driver backend.GPUDriver, out, in int) error {
	slot := y.vram.Offset(int64(y.place[out])*y.unit, y.unit)
	if err := driver.MemcpyD2H(y.hostPlace(y.spare), slot); err != nil {
		return fmt.Errorf("moving expert %d out of VRAM: %w", out, err)
	}
	if err := driver.MemcpyH2D(slot, y.hostPlace(y.place[in])); err != nil {
		return fmt.Errorf("moving expert %d into VRAM: %w", in, err)
	}
	y.place[out], y.place[in], y.spare = y.spare, y.place[out], y.place[in]
	return nil
}

// close frees the memory of the layer. Idempotent.
func (y *expertLayer) close(driver backend.GPUDriver) {
	if y == nil {
		return
	}
	if y.vram != nil {
		_ = driver.Free(y.vram)
	}
	y.host.close()
	*y = expertLayer{}
}
