package mlp

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/membytes"
	"github.com/siherrmann/modelrunner/model"
)

// gpuTensor is a device buffer.
type gpuTensor struct {
	p backend.DevicePtr
	n int
}

// Len implements Tensor.
func (t *gpuTensor) Len() int { return t.n }

// GPU runs the network on gpuer: MatMulCustom for the products, gpuer's training kernels for
// everything else. Works on every backend that ships the training kernels (Metal, CUDA, ROCm).
type GPU struct {
	g      *gpuer.Gpuer
	ctx    backend.DriverContext
	closer bool
}

// NewGPU opens the platform. It fails if only gpuer's CPU backend is available, which has no
// training kernels; use NewDevice for an automatic CPU fallback.
func NewGPU(platform gpuer.Platform) (*GPU, error) {
	g, err := gpuer.New(platform)
	if err != nil {
		return nil, fmt.Errorf("gpuer %s: %w", platform, err)
	}
	if n := g.Driver.Name(); n == "cpu" || n == "mock" {
		_ = g.Close()
		return nil, fmt.Errorf("no GPU backend available (gpuer selected %q, which has no training kernels)", n)
	}
	d, err := NewGPUFrom(g)
	if err != nil {
		_ = g.Close()
		return nil, err
	}
	d.closer = true
	return d, nil
}

// NewGPUFrom wraps an existing gpuer instance (not closed by Close).
func NewGPUFrom(g *gpuer.Gpuer) (*GPU, error) {
	s, err := g.Driver.CreateStream()
	if err != nil {
		return nil, fmt.Errorf("create stream: %w", err)
	}
	return &GPU{g: g, ctx: backend.DriverContext{Driver: g.Driver, Stream: s}}, nil
}

// NewDevice returns a GPU device for platform, or the CPU reference device when platform is
// PLATFORM_CPU or (for PLATFORM_AUTO) when no GPU backend is available.
func NewDevice(platform gpuer.Platform) (Device, error) {
	if platform == gpuer.PLATFORM_CPU {
		return NewCPU(), nil
	}
	d, err := NewGPU(platform)
	if err != nil {
		if platform == gpuer.PLATFORM_AUTO {
			return NewCPU(), nil
		}
		return nil, err
	}
	return d, nil
}

func gt(t Tensor) *gpuTensor {
	g, ok := t.(*gpuTensor)
	if !ok {
		panic(fmt.Sprintf("train: tensor %T does not belong to the GPU device", t))
	}
	return g
}

func f32bytes(v []float32) []byte {
	return membytes.Of(v)
}

// grid1 is the threadgroup count of a 1D launch with 256 threads (grid-stride kernels accept any).
func grid1(n int) [3]uint32 {
	return [3]uint32{uint32(min(max((n+255)/256, 1), 65535)), 1, 1}
}

var block256 = [3]uint32{256, 1, 1}

// Name implements Device.
func (d *GPU) Name() string { return d.g.Driver.Name() }

// Alloc implements Device.
func (d *GPU) Alloc(n int) (Tensor, error) {
	if n < 0 {
		return nil, fmt.Errorf("alloc of %d values", n)
	}
	p, err := d.g.Driver.Alloc(int64(max(n, 1)) * 4)
	if err != nil {
		return nil, err
	}
	if err := d.g.Driver.MemcpyH2D(p, make([]byte, max(n, 1)*4)); err != nil {
		_ = d.g.Driver.Free(p)
		return nil, err
	}
	return &gpuTensor{p: p, n: n}, nil
}

// Upload implements Device (waits for queued work first: the buffer may still be in use).
func (d *GPU) Upload(t Tensor, data []float32) error {
	g := gt(t)
	if len(data) > g.n {
		return fmt.Errorf("upload of %d values into a tensor of %d", len(data), g.n)
	}
	if len(data) == 0 {
		return nil
	}
	if err := d.Sync(); err != nil {
		return err
	}
	return d.g.Driver.MemcpyH2D(g.p, f32bytes(data))
}

// Download implements Device.
func (d *GPU) Download(t Tensor, out []float32) error {
	g := gt(t)
	if len(out) > g.n {
		return fmt.Errorf("download of %d values from a tensor of %d", len(out), g.n)
	}
	if len(out) == 0 {
		return nil
	}
	if err := d.Sync(); err != nil {
		return err
	}
	return d.g.Driver.MemcpyD2H(f32bytes(out), g.p)
}

// MatMul implements Device with MatMulCustom (explicit kernel, not the vendor library).
func (d *GPU) MatMul(a, b, c Tensor, m, n, k int, transA, transB bool) error {
	A, B, C := gt(a), gt(b), gt(c)
	if A.n < m*k || B.n < k*n || C.n < m*n {
		return fmt.Errorf("matmul %dx%dx%d: tensor too small", m, n, k)
	}
	return d.g.Engine.MatMulCustom(d.ctx, A.p, B.p, C.p, m, n, k, transA, transB)
}

func (d *GPU) dispatch(name string, grid [3]uint32, bufs []backend.DevicePtr, args ...any) error {
	if err := d.g.Engine.DispatchKernel(d.ctx, name, grid, block256, bufs, args); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// BiasAddRows implements Device (bias_add_rows_kernel).
func (d *GPU) BiasAddRows(y, b Tensor, rows, cols int) error {
	return d.dispatch("bias_add_rows_kernel", grid1(rows*cols), []backend.DevicePtr{gt(y).p, gt(b).p}, intconv.To[int32](rows), intconv.To[int32](cols))
}

// ActFwd implements Device (activation_fwd_kernel).
func (d *GPU) ActFwd(x, y Tensor, n int, act model.TabularActivation) error {
	return d.dispatch("activation_fwd_kernel", grid1(n), []backend.DevicePtr{gt(x).p, gt(y).p}, intconv.To[int32](n), intconv.To[int32](act))
}

// ActBwd implements Device (activation_bwd_kernel).
func (d *GPU) ActBwd(x, dy, dx Tensor, n int, act model.TabularActivation) error {
	return d.dispatch("activation_bwd_kernel", grid1(n), []backend.DevicePtr{gt(x).p, gt(dy).p, gt(dx).p}, intconv.To[int32](n), intconv.To[int32](act))
}

// ColSum implements Device (fill_kernel to zero, then colsum_acc_kernel).
func (d *GPU) ColSum(dy, g Tensor, rows, cols int) error {
	if err := d.dispatch("fill_kernel", grid1(cols), []backend.DevicePtr{gt(g).p}, intconv.To[int32](cols), float32(0)); err != nil {
		return err
	}
	return d.dispatch("colsum_acc_kernel", [3]uint32{intconv.To[uint32](max((cols+255)/256, 1)), 1, 1}, []backend.DevicePtr{gt(dy).p, gt(g).p}, intconv.To[int32](rows), intconv.To[int32](cols))
}

// AdamWStep implements Device (adamw_step_kernel).
func (d *GPU) AdamWStep(w, g, m, v Tensor, n int, p AdamW, step int) error {
	bc1 := float32(1 - math.Pow(float64(p.Beta1), float64(step)))
	bc2 := float32(1 - math.Pow(float64(p.Beta2), float64(step)))
	return d.dispatch("adamw_step_kernel", grid1(n), []backend.DevicePtr{gt(w).p, gt(g).p, gt(m).p, gt(v).p},
		intconv.To[int32](n), p.LR, p.Beta1, p.Beta2, p.Eps, p.WeightDecay, bc1, bc2)
}

// Sync implements Device.
func (d *GPU) Sync() error { return d.g.Driver.SynchronizeDevice() }

// Free implements Device.
func (d *GPU) Free(t Tensor) {
	if g, ok := t.(*gpuTensor); ok && g.p != nil {
		_ = d.g.Driver.Free(g.p)
		g.p = nil
	}
}

// Close implements Device.
func (d *GPU) Close() error {
	err := d.g.Driver.DestroyStream(d.ctx.Stream)
	if d.closer {
		if cerr := d.g.Close(); err == nil {
			err = cerr
		}
	}
	return err
}
