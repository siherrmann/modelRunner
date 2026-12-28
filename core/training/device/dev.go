package device

import (
	"fmt"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// devBuf is the device buffer behind a tensor.T.Dev handle.
type devBuf struct {
	ptr   backend.DevicePtr
	bytes int64
}

// A Session is the ops.Dev the executor and the DevOp implementations talk to,
// and the tensor.Residency of every tensor it uploads or allocates.

// pool recycles device buffers by exact byte size: a training step allocates the
// same shapes every time, so after the first step nothing hits the allocator.
type pool struct {
	free  map[int64][]backend.DevicePtr
	live  int   // buffers handed out and not yet released
	bytes int64 // bytes parked in free
}

func (s *Session) poolGet(bytes int64) (backend.DevicePtr, error) {
	if s.pl.free == nil {
		s.pl.free = map[int64][]backend.DevicePtr{}
	}
	if l := s.pl.free[bytes]; len(l) > 0 {
		p := l[len(l)-1]
		s.pl.free[bytes] = l[:len(l)-1]
		s.pl.bytes -= bytes
		s.pl.live++
		return p, nil
	}
	p, err := s.G.Driver.Alloc(bytes)
	if err != nil && s.trimmable() {
		// The pool keeps buffers of every size it has ever seen; when the device is full of
		// them (a forward pass over a long sequence, then a training step), give them back
		// and try again instead of letting the executor fall back to host memory.
		s.TrimPool()
		p, err = s.G.Driver.Alloc(bytes)
	}
	if err != nil {
		return nil, fmt.Errorf("gpu: allocating %d MB: %w", bytes>>20, err)
	}
	s.pl.live++
	return p, nil
}

func (s *Session) poolPut(p backend.DevicePtr, bytes int64) {
	if s.pl.free == nil {
		s.pl.free = map[int64][]backend.DevicePtr{}
	}
	// A pool that keeps every size it has seen grows without bound across sequence lengths and
	// ends up larger than the card; past the cap a returned buffer goes back to the driver.
	if s.pl.bytes+bytes > poolCapBytes {
		_ = s.G.Driver.Free(p)
		s.pl.live--
		return
	}
	s.pl.free[bytes] = append(s.pl.free[bytes], p)
	s.pl.bytes += bytes
	s.pl.live--
}

// poolCapBytes is how much unused device memory the pool may hold.
const poolCapBytes = 1536 << 20

// LiveBuffers is the number of device buffers currently handed out by the pool
// (transient tensors and uploaded copies). A finished run must return it to its
// starting value; tests assert that.
func (s *Session) LiveBuffers() int { return s.pl.live }

// TrimPool returns pooled-but-unused buffers to the driver.
func (s *Session) TrimPool() {
	for b, l := range s.pl.free {
		for _, p := range l {
			_ = s.G.Driver.Free(p)
		}
		delete(s.pl.free, b)
		s.pl.bytes = 0
	}
}

// ptr returns t's device pointer, allocating and uploading as needed.
func (s *Session) ptr(t *tensor.T) (backend.DevicePtr, error) {
	bytes := int64(t.Size()) * 4
	if b, ok := t.Dev.(*devBuf); ok && b != nil {
		if t.DevStale {
			s.prof.Uploads++
			s.prof.UploadBytes += bytes
			if err := s.h2d(b.ptr, f32bytes(t.Data)); err != nil {
				return nil, err
			}
			t.DevStale = false
		}
		return b.ptr, nil
	}
	p, err := s.poolGet(bytes)
	if err != nil {
		return nil, err
	}
	if !t.HostStale && t.Data != nil {
		s.prof.Uploads++
		s.prof.UploadBytes += bytes
		if err := s.h2d(p, f32bytes(t.Data)); err != nil {
			s.poolPut(p, bytes)
			return nil, err
		}
	}
	t.Dev, t.Home, t.DevStale = &devBuf{ptr: p, bytes: bytes}, s, false
	return p, nil
}

// ToHost implements tensor.Residency.
func (s *Session) ToHost(t *tensor.T) error {
	b, ok := t.Dev.(*devBuf)
	if !ok || b == nil {
		return fmt.Errorf("gpu: tensor has no device buffer to download")
	}
	s.prof.Downloads++
	s.prof.DownloadBytes += int64(t.Size()) * 4
	s.prof.Syncs++
	if err := s.syncDevice(); err != nil {
		return err
	}
	if t.Data == nil {
		t.Data = make([]float32, t.Size())
	}
	return s.G.Driver.MemcpyD2H(f32bytes(t.Data), b.ptr)
}

// Release implements tensor.Residency: the buffer goes back to the pool.
func (s *Session) Release(t *tensor.T) {
	if b, ok := t.Dev.(*devBuf); ok && b != nil {
		s.poolPut(b.ptr, b.bytes)
	}
	t.Dev = nil
	if t.HostStale {
		// the device copy was the only one: the value is gone
		t.HostStale = false
		t.Data = nil
	}
}

// Alloc returns a transient device tensor with undefined contents.
func (s *Session) Alloc(shape ...int) *tensor.T {
	t := &tensor.T{Shape: append([]int(nil), shape...), Transient: true}
	p, err := s.poolGet(int64(t.Size()) * 4)
	if err != nil {
		panic(err)
	}
	t.Dev, t.Home, t.HostStale = &devBuf{ptr: p, bytes: int64(t.Size()) * 4}, s, true
	return t
}

// Zeros returns a transient device tensor filled with zeros.
func (s *Session) Zeros(shape ...int) *tensor.T {
	t := s.Alloc(shape...)
	if err := s.Launch("fill_kernel", [3]int{grid1D(t.Size()), 1, 1}, [3]int{256, 1, 1}, t, intconv.To[int32](t.Size()), float32(0)); err != nil {
		panic(err)
	}
	return t
}

func grid1D(n int) int {
	g := (n + 255) / 256
	if g < 1 {
		g = 1
	}
	if g > 65535 {
		g = 65535
	}
	return g
}

// Grid1D is the grid size for a grid-stride kernel over n elements with 256 threads.
func (s *Session) Grid1D(n int) int { return grid1D(n) }

// Launch runs a named kernel. *tensor.T arguments are device buffers (uploaded if
// the host copy is newer); int / int32 / uint32 / float32 / float64 / bool are
// scalars. Buffers go first and scalars after, in the order given, matching the
// trainer kernels' signatures.
func (s *Session) Launch(kernel string, grid, block [3]int, args ...any) error {
	var bufs []backend.DevicePtr
	var scalars []any
	for _, a := range args {
		switch v := a.(type) {
		case *tensor.T:
			p, err := s.ptr(v)
			if err != nil {
				return err
			}
			bufs = append(bufs, p)
		case int:
			scalars = append(scalars, intconv.To[int32](v))
		case int32, uint32, float32, uint64:
			scalars = append(scalars, v)
		case float64:
			scalars = append(scalars, float32(v))
		case bool:
			x := int32(0)
			if v {
				x = 1
			}
			scalars = append(scalars, x)
		default:
			return fmt.Errorf("gpu: unsupported kernel argument %T for %s", a, kernel)
		}
	}
	t0 := time.Now()
	defer func() { s.prof.Launches++; s.prof.LaunchTime += time.Since(t0) }()
	g := [3]uint32{intconv.To[uint32](grid[0]), intconv.To[uint32](grid[1]), intconv.To[uint32](grid[2])}
	b := [3]uint32{intconv.To[uint32](block[0]), intconv.To[uint32](block[1]), intconv.To[uint32](block[2])}
	return s.G.Engine.DispatchKernel(s.ctx, kernel, g, b, bufs, scalars)
}

// MatMul computes c = op(a) . op(b) with natural strides.
func (s *Session) MatMul(c, a, b *tensor.T, m, n, k int, transA, transB bool) error {
	pa, err := s.ptr(a)
	if err != nil {
		return err
	}
	pb, err := s.ptr(b)
	if err != nil {
		return err
	}
	pc, err := s.ptr(c)
	if err != nil {
		return err
	}
	s.prof.MatMuls++
	return s.matMul(pa, pb, pc, m, n, k, transA, transB)
}

// Add returns a new transient tensor a+b.
func (s *Session) Add(a, b *tensor.T) *tensor.T {
	y := s.Alloc(a.Shape...)
	if err := s.Launch("add_kernel", [3]int{grid1D(y.Size()), 1, 1}, [3]int{256, 1, 1}, a, b, y, intconv.To[int32](y.Size())); err != nil {
		panic(err)
	}
	return y
}

// AddInto does dst += src on the device; dst becomes device-authoritative.
func (s *Session) AddInto(dst, src *tensor.T) error {
	if err := s.Launch("add_scaled_kernel", [3]int{grid1D(dst.Size()), 1, 1}, [3]int{256, 1, 1}, dst, src, dst, intconv.To[int32](dst.Size()), float32(1)); err != nil {
		return err
	}
	s.MarkWritten(dst)
	return nil
}

// MarkWritten records that a kernel wrote t's device buffer.
func (s *Session) MarkWritten(t *tensor.T) {
	t.HostStale, t.DevStale = true, false
}

// Sync waits for all queued device work.
func (s *Session) Sync() error { return s.syncDevice() }

var _ = unsafe.Sizeof(0)

// CanExecute reports whether this platform can run the trainer's device kernels: it launches the smallest
// training kernel and reads the result back. A platform whose module lacks the training kernels returns an
// error, and the trainer stops with it (there is no host execution behind a GPU session).
func (s *Session) CanExecute() error {
	t := s.Alloc(8)
	defer t.Free()
	if err := s.Launch("fill_kernel", [3]int{1, 1, 1}, [3]int{64, 1, 1}, t, int32(8), float32(3)); err != nil {
		return err
	}
	for _, v := range t.Host() {
		if v != 3 {
			return fmt.Errorf("gpu: training kernel self-test returned %v", v)
		}
	}
	return nil
}

// Profile counts the work a run caused, for finding what limits a training step.
type Profile struct {
	Launches, MatMuls, Uploads, Downloads, Syncs int
	UploadBytes, DownloadBytes                   int64
	LaunchTime                                   time.Duration // host time spent enqueueing kernels
}

// Profile returns the counters since the last ResetProfile.
func (s *Session) Profile() Profile { return s.prof }

// ResetProfile zeroes the counters.
func (s *Session) ResetProfile() { s.prof = Profile{} }

// ZeroDev implements tensor.Residency.
func (s *Session) ZeroDev(t *tensor.T) {
	if err := s.Launch("fill_kernel", [3]int{grid1D(t.Size()), 1, 1}, [3]int{256, 1, 1}, t, intconv.To[int32](t.Size()), float32(0)); err != nil {
		panic(err)
	}
}

// trimmable reports that the pool holds buffers that can be returned to the driver.
func (s *Session) trimmable() bool {
	for _, l := range s.pl.free {
		if len(l) > 0 {
			return true
		}
	}
	return false
}

// PoolStats reports the buffers handed out and the bytes parked in the pool.
func (s *Session) PoolStats() (live int, pooledBytes int64) {
	for b, l := range s.pl.free {
		pooledBytes += b * int64(len(l))
	}
	return s.pl.live, pooledBytes
}

// Upload makes sure t has a device copy (benchmarks and tests that time device ops without the host transfer).
func (s *Session) Upload(t *tensor.T) error {
	_, err := s.ptr(t)
	return err
}
