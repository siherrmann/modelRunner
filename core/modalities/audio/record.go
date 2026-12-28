package audio

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// The compiled path of the audio models (plan platform-unification T6d, migration B1).
//
// Every forward pass of this package is described ONCE per shape by a function that records its ops through a prog.Builder
// (the functions with an `r *rec` parameter), compiled into a backend.Program (HIP graph on ROCm, replay on the CPU, indirect
// command buffer on Metal), cached by shape in the registry below and replayed with one host call. Inputs are copied into the
// program's own input buffers, outputs are copied out of its output buffers (device-to-device copies, no arithmetic), so the
// caller's buffer ownership is unchanged from the former eager functions.
//
// Intermediates of a program come from a program-local pool: a buffer the recording frees is reused by a later allocation of
// the same size (ops run in recorded order, so the reuse is safe), and every buffer stays alive until the program is released.

// recPool is the allocator of one recording; its buffers live as long as the compiled program.
type recPool struct {
	drv  backend.GPUDriver
	free map[int64][]backend.DevicePtr
	all  []backend.DevicePtr
}

func (p *recPool) get(bytes int64) (backend.DevicePtr, error) {
	if bytes < 4 {
		bytes = 4
	}
	if l := p.free[bytes]; len(l) > 0 {
		ptr := l[len(l)-1]
		p.free[bytes] = l[:len(l)-1]
		return ptr, nil
	}
	ptr, err := p.drv.Alloc(bytes)
	if err != nil {
		return nil, err
	}
	p.all = append(p.all, ptr)
	return ptr, nil
}

// fresh allocates a buffer that never enters the free list (constants uploaded at record time).
func (p *recPool) fresh(bytes int64) (backend.DevicePtr, error) {
	ptr, err := p.drv.Alloc(max(bytes, 4))
	if err != nil {
		return nil, err
	}
	p.all = append(p.all, ptr)
	return ptr, nil
}

func (p *recPool) put(ptr backend.DevicePtr) {
	if ptr == nil {
		return
	}
	sz := ptr.Size()
	p.free[sz] = append(p.free[sz], ptr)
}

func (p *recPool) release() {
	for _, ptr := range p.all {
		_ = p.drv.Free(ptr)
	}
	p.all, p.free = nil, nil
}

// rec is the recording context handed to the shape builders.
type rec struct {
	ctx  core.GPUContext
	b    *prog.Builder
	pool *recPool
}

func newRec(ctx core.GPUContext) *rec {
	r := &rec{ctx: ctx, b: prog.New(ctx), pool: &recPool{drv: ctx.Driver, free: map[int64][]backend.DevicePtr{}}}
	r.b.Temp = &prog.TempBuffers{Get: r.pool.get, Put: r.pool.put}
	return r
}

// alloc returns an intermediate of the program (reused after free).
func (r *rec) alloc(bytes int64) (backend.DevicePtr, error) { return r.pool.get(bytes) }

// free makes an intermediate reusable by later allocations of the same size.
func (r *rec) free(p backend.DevicePtr) { r.pool.put(p) }

// constF32 uploads a constant of the shape (position ids, masks, one-hot rows) at record time; it lives with the program.
func (r *rec) constF32(v []float32) (backend.DevicePtr, error) {
	p, err := r.pool.fresh(int64(len(v)) * 4) // never a recycled buffer: replays would overwrite the constant
	if err != nil {
		return nil, err
	}
	if err := r.ctx.Driver.MemcpyH2D(p, f32Bytes(v)); err != nil {
		return nil, err
	}
	return p, nil
}

// zeros returns a constant zero buffer of n float32 (record time upload).
func (r *rec) zeros(n int) (backend.DevicePtr, error) { return r.constF32(make([]float32, n)) }

// matMul records C = A x W^T-style product into a fresh intermediate (transB per the argument); a nil W yields zeros. A weight that carries a
// device format (core.FormattedWeight, the result of the weight-format rule) is multiplied in that format: fp16 through the packed GEMM,
// a block quantisation through the fused dequantise+GEMV of QuantizedMatMul -- both only for the C = A x W^T shape every caller of the
// formatted weights uses (prog.Builder.MatMul).
func (r *rec) matMul(a, w backend.DevicePtr, m, n, k int, transA, transB bool) (backend.DevicePtr, error) {
	out, err := r.alloc(int64(m) * int64(n) * 4)
	if err != nil {
		return nil, err
	}
	if w == nil {
		z, err := r.zeros(m * n)
		if err != nil {
			return nil, err
		}
		r.b.Copy(z, out, int64(m*n)*4)
		return out, nil
	}
	r.b.MatMul(a, w, out, m, n, k, transA, transB)
	return out, nil
}

// layerNorm records a LayerNorm into a fresh intermediate (eps 1e-5 like the former GPULayerNorm).
func (r *rec) layerNorm(w, bias, in backend.DevicePtr, rows, dim int, eps float32) (backend.DevicePtr, error) {
	out, err := r.alloc(int64(rows) * int64(dim) * 4)
	if err != nil {
		return nil, err
	}
	if w == nil {
		z, err := r.zeros(rows * dim)
		if err != nil {
			return nil, err
		}
		r.b.Copy(z, out, int64(rows*dim)*4)
		return out, nil
	}
	r.b.LayerNorm(w, bias, in, out, rows, dim, eps)
	return out, nil
}

// siluNew records SiLU into a fresh intermediate.
func (r *rec) siluNew(in backend.DevicePtr, n int) (backend.DevicePtr, error) {
	out, err := r.alloc(int64(n) * 4)
	if err != nil {
		return nil, err
	}
	r.b.SiLU(in, out, n)
	return out, nil
}

// cprog is a compiled program of one shape with its host-visible input and output buffers.
type cprog struct {
	prog *backend.Program
	pool *recPool
	in   []backend.DevicePtr // program-owned input buffers (copied into before a launch)
	out  []backend.DevicePtr // program-owned output buffers (copied out of after a launch)
}

// finish compiles the recording. ins and outs are the program's ports (buffers allocated from the pool by the builder).
func (r *rec) finish(ins, outs []backend.DevicePtr) (*cprog, error) {
	if err := r.b.Err(); err != nil {
		r.pool.release()
		return nil, err
	}
	p, err := r.b.Build()
	if err != nil {
		r.pool.release()
		return nil, err
	}
	return &cprog{prog: p, pool: r.pool, in: ins, out: outs}, nil
}

func (c *cprog) release() {
	c.prog.Release()
	c.pool.release()
}

// launch copies the caller's buffers into the input ports (device-to-device, ordered on the stream) and replays the program.
func (c *cprog) launch(ctx core.GPUContext, ins ...backend.DevicePtr) error {
	if len(ins) != len(c.in) {
		return fmt.Errorf("compiled program takes %d inputs, got %d", len(c.in), len(ins))
	}
	for i, src := range ins {
		if src == nil {
			continue
		}
		n := min(src.Size(), c.in[i].Size())
		if err := ctx.Driver.MemcpyD2DAsync(c.in[i], 0, src, 0, n, ctx.Stream); err != nil {
			return fmt.Errorf("compiled program input %d: %w", i, err)
		}
	}
	return c.prog.Launch()
}

// take copies output port i into a fresh buffer owned by the caller (bytes long).
func (c *cprog) take(ctx core.GPUContext, i int, bytes int64) (backend.DevicePtr, error) {
	dst, err := ctx.AllocBuf(max(bytes, 4))
	if err != nil {
		return nil, err
	}
	if bytes > 0 {
		if err := ctx.Driver.MemcpyD2DAsync(dst, 0, c.out[i], 0, bytes, ctx.Stream); err != nil {
			ctx.FreeBuf(dst)
			return nil, err
		}
	}
	return dst, nil
}

// copyOut copies output port i into dst (bytes long).
func (c *cprog) copyOut(ctx core.GPUContext, i int, dst backend.DevicePtr, dstOff, bytes int64) error {
	if bytes <= 0 {
		return nil
	}
	return ctx.Driver.MemcpyD2DAsync(dst, dstOff, c.out[i], 0, bytes, ctx.Stream)
}

// progKey identifies a compiled program: the driver, the owner of the weights baked into it, the builder and its shape.
type progKey struct {
	drv   backend.GPUDriver
	owner any
	name  string
	shape [8]int
}

var (
	progMu  sync.Mutex
	progReg = map[progKey]*cprog{}
)

// compiled returns the program of (owner, name, shape), recording it with build on first use.
func compiled(ctx core.GPUContext, owner any, name string, shape []int, build func(r *rec) (*cprog, error)) (*cprog, error) {
	k := progKey{drv: ctx.Driver, owner: owner, name: name}
	if len(shape) > len(k.shape) {
		return nil, fmt.Errorf("compiled %s: shape key too long", name)
	}
	copy(k.shape[:], shape)
	progMu.Lock()
	defer progMu.Unlock()
	if c, ok := progReg[k]; ok {
		return c, nil
	}
	r := newRec(ctx)
	if r.b.Err() != nil {
		return nil, r.b.Err()
	}
	c, err := build(r)
	if err != nil {
		r.pool.release()
		return nil, fmt.Errorf("compiling %s%v: %w", name, shape, err)
	}
	progReg[k] = c
	return c, nil
}

// releasePrograms frees every compiled program that was built for owner (its weights are about to be released).
func releasePrograms(owner any) {
	progMu.Lock()
	defer progMu.Unlock()
	for k, c := range progReg {
		if k.owner == owner {
			c.release()
			delete(progReg, k)
		}
	}
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		u := math.Float32bits(x)
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = intconv.Wrap[byte](u), intconv.Wrap[byte](u>>8), intconv.Wrap[byte](u>>16), byte(u>>24)
	}
	return b
}

// runOnce compiles build for the given inputs, replays it once and returns a fresh buffer of outBytes (the program is released
// afterwards): the entry for single blocks that are not part of a cached model program.
func runOnce(ctx core.GPUContext, ins []backend.DevicePtr, outBytes int64, build func(r *rec, in []backend.DevicePtr) (backend.DevicePtr, error)) (backend.DevicePtr, error) {
	r := newRec(ctx)
	if err := r.b.Err(); err != nil {
		return nil, err
	}
	ports := make([]backend.DevicePtr, len(ins))
	for i, p := range ins {
		if p == nil {
			continue
		}
		q, err := r.alloc(p.Size())
		if err != nil {
			r.pool.release()
			return nil, err
		}
		ports[i] = q
	}
	out, err := build(r, ports)
	if err != nil {
		r.pool.release()
		return nil, err
	}
	c, err := r.finish(ports, []backend.DevicePtr{out})
	if err != nil {
		return nil, err
	}
	defer c.release()
	if err := c.launch(ctx, ins...); err != nil {
		return nil, err
	}
	return c.take(ctx, 0, outBytes)
}

// readInt32 reads n int32 from output port i (a host read: it waits for the program).
func (c *cprog) readInt32(ctx core.GPUContext, i, n int) ([]int32, error) {
	if err := ctx.Driver.CommitDeferred(ctx.Stream); err != nil {
		return nil, err
	}
	ids := make([]int32, n)
	if err := backend.ReadSlice(ctx.Driver, c.out[i], ids); err != nil {
		return nil, err
	}
	return ids, nil
}

// write uploads host bytes into input port i with one asynchronous copy on the stream (ordered before the next launch).
func (c *cprog) write(ctx core.GPUContext, i int, data []byte) error {
	return ctx.Driver.MemcpyH2DAsync(c.in[i], data, ctx.Stream)
}

func int32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		u := intconv.Wrap[uint32](x)
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = intconv.Wrap[byte](u), intconv.Wrap[byte](u>>8), intconv.Wrap[byte](u>>16), byte(u>>24)
	}
	return b
}
