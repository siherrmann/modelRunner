// Package prog is the modelrunner-side face of the generic recorder (gpuer/backend/program.go): a model describes its
// forward pass ONCE per shape through a Builder, the platform compiles it (HIP / CUDA graph, Metal indirect command
// buffer, CPU replay) and every later step replays it with one host call. Nothing in a model launches a kernel by
// itself while it runs.
//
// The Builder takes device pointers (weights, caches, the module's own scratch) and registers them as external slots
// on first use, so model code reads like the former op-by-op calls: b.LayerNorm(w, bias, x, out, rows, dim, eps).
// Optional operands keep their former meaning: a nil weight (or bias) records nothing, exactly like the gengine.Eager*
// helpers this package replaces.
//
// Capture contract (see backend.Rec): no allocation, no host synchronisation and no host reads inside recorded ops;
// everything that changes from one replay to the next (positions, lengths, token ids) lives in device buffers the
// host refills with one asynchronous copy before Launch (backend.StateBlock for positions).
package prog

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
)

type extKey struct {
	ptr  uintptr
	off  int64
	size int64
}

// Builder records one program.
type Builder struct {
	ctx core.GPUContext
	eng backend.MathEngine // the engine the program is recorded for (capabilities of the weight-format rule)
	// Temp, when set, provides the short-lived buffers of MatMul's long-sequence path (get returns a buffer of the size, put hands it back after the
	// op); a Builder without it takes arena scratch slots, which needs a Plan or an arena at Build.
	Temp *TempBuffers
	rec  *backend.Rec
	ext  map[extKey]backend.Slot
	err  error
}

// New starts a recording on ctx's engine and stream.
func New(ctx core.GPUContext) *Builder {
	eng := ops.MathEngine(ctx)
	b := &Builder{ctx: ctx, eng: eng, ext: map[extKey]backend.Slot{}}
	if eng == nil {
		b.err = errors.New("prog: no MathEngine available")
		return b
	}
	b.rec = backend.NewRec(eng, ctx.DriverContext())
	return b
}

// Err is the first recording error.
func (b *Builder) Err() error {
	if b.err != nil {
		return b.err
	}
	if b.rec != nil {
		return b.rec.Err()
	}
	return nil
}

// Rec exposes the underlying recorder (for Scratch/Buf slots and closure ops).
func (b *Builder) Rec() *backend.Rec { return b.rec }

// Len is the number of recorded ops.
func (b *Builder) Len() int {
	if b.rec == nil {
		return 0
	}
	return b.rec.Len()
}

// Slot registers a device pointer (memoised: the same pointer and size is the same slot).
func (b *Builder) Slot(p backend.DevicePtr) backend.Slot {
	if b.rec == nil {
		return 0
	}
	if s, ok := p.(*Sym); ok { // plan-owned symbolic memory (Plan.Scratch / Plan.Input): already a slot
		return s.slot()
	}
	k := extKey{p.Uintptr(), backend.PtrOffsetBytes(p), p.Size()}
	if s, ok := b.ext[k]; ok {
		return s
	}
	s := b.rec.Ext(p)
	b.ext[k] = s
	return s
}

// Call records eng.<method>(ctx, args...); device pointers become slots, nil pointers stay nil.
func (b *Builder) Call(method string, args ...any) {
	if b.rec == nil {
		return
	}
	conv := make([]any, len(args))
	for i, a := range args {
		switch v := a.(type) {
		case backend.DevicePtr:
			if v == nil {
				conv[i] = nil
			} else {
				conv[i] = b.Slot(v)
			}
		case []backend.DevicePtr:
			ss := make([]backend.Slot, len(v))
			for j, p := range v {
				ss[j] = b.Slot(p)
			}
			conv[i] = ss
		default:
			conv[i] = a
		}
	}
	b.rec.Call(method, conv...)
}

// Do records a closure op (copies, library calls); uses are the device buffers it touches.
func (b *Builder) Do(label string, uses []backend.DevicePtr, fn func(ctx backend.DriverContext) error) {
	if b.rec == nil {
		return
	}
	slots := make([]backend.Slot, 0, len(uses))
	for _, p := range uses {
		if p != nil {
			slots = append(slots, b.Slot(p))
		}
	}
	b.rec.Do(label, slots, func(env *backend.Env) error { return fn(env.Ctx) })
}

// Copy records a device-to-device copy of bytes of float32 data; either side may be symbolic. It is a kernel launch
// (out = in * 1, exact for every float), not a driver memcpy: a compiled program replays only the kernel dispatches its
// capture saw, and Metal's indirect command buffers cannot hold a blit.
func (b *Builder) Copy(src, dst backend.DevicePtr, bytes int64) {
	if bytes%4 != 0 {
		b.fail(fmt.Errorf("prog: copy of %d bytes is not whole float32 values", bytes))
		return
	}
	b.Scale(src, dst, int(bytes/4), 1)
}

// Build compiles the recording (no scratch arena: the model owns its buffers).
func (b *Builder) Build() (*backend.Program, error) {
	if err := b.Err(); err != nil {
		return nil, err
	}
	return b.rec.Build(nil)
}

// RunOnce compiles, replays once, waits and frees (load-time work).
func (b *Builder) RunOnce() error {
	if err := b.Err(); err != nil {
		return err
	}
	return b.rec.RunOnce(nil)
}

// Launch replays a program and wraps the error.
func Launch(p *backend.Program, what string) error {
	if err := p.Launch(); err != nil {
		return fmt.Errorf("%s: %w", what, err)
	}
	return nil
}

// --- typed recorders: argument order of the former gengine.Eager* helpers ---

// quantGEMVMaxRows is the row count up to which the fused dequantise+GEMV kernels of QuantizedMatMul read the weight once for all rows (gpubase
// quantizedGEMV: M <= 16); beyond it they loop over the rows.
const quantGEMVMaxRows = 16

// MatMul is C = op(A) x op(B); a nil B records nothing. A weight that carries a device format (core.FormattedWeight, the result of the
// weight-format rule in core/weightFormat.go) is multiplied in that format, only as C = A x W^T (transA false, transB true): fp16 through the
// packed GEMM, a block quantisation through the fused dequantise+GEMV of QuantizedMatMul. For a long sequence (m > 16) against a block
// quantisation the weight stays quantised at rest and one program-local fp16 scratch (arena slot, shared by lifetime) holds its expansion for
// the duration of this one product, so the matrix-unit GEMM does the work instead of a per-row GEMV loop.
func (b *Builder) MatMul(a, w, out backend.DevicePtr, m, n, k int, transA, transB bool) {
	if w == nil {
		return
	}
	w, qt := core.UnwrapWeight(w)
	if qt == backend.QUANT_FP_32 {
		b.Call("MatMulCustom", a, w, out, m, n, k, transA, transB)
		return
	}
	if transA || !transB {
		b.fail(fmt.Errorf("prog: MatMul: a %v weight is only multiplied as A x W^T", qt))
		return
	}
	switch {
	case qt == backend.QUANT_FP_16:
		b.Call("GemmBiasAct", a, w, nil, out, m, k, n, backend.ACT_NONE, qt)
	case m > quantGEMVMaxRows && b.rec != nil && core.CapsOf(b.eng).HalfMatMul:
		var dF32, dF16 any = nil, nil
		if b.Temp != nil {
			p32, err32 := b.Temp.Get(int64(n) * int64(k) * 4)
			p16, err16 := b.Temp.Get(int64(n) * int64(k) * 2)
			if err32 != nil || err16 != nil {
				b.fail(fmt.Errorf("prog: MatMul scratch: %v %v", err32, err16))
				return
			}
			defer b.Temp.Put(p32)
			defer b.Temp.Put(p16)
			dF32, dF16 = p32, p16
		} else {
			dF32, dF16 = b.rec.Scratch(int64(n)*int64(k)*4), b.rec.Scratch(int64(n)*int64(k)*2)
		}
		b.Call("Dequantize", w, dF32, n*k, qt)
		b.Call("ConvertF32ToF16", dF32, dF16, n*k)
		b.Call("GemmBiasAct", a, dF16, nil, out, m, k, n, backend.ACT_NONE, backend.QUANT_FP_16)
	default:
		b.Call("QuantizedMatMul", a, w, out, m, n, k, false, false, qt)
	}
}

func (b *Builder) fail(err error) {
	if b.err == nil {
		b.err = err
	}
}

// LayerNorm normalises rows; a nil weight records nothing.
func (b *Builder) LayerNorm(w, bias, in, out backend.DevicePtr, rows, dim int, eps float32) {
	if w == nil {
		return
	}
	b.Call("LayerNorm", in, w, bias, out, rows, dim, eps)
}

// Scale is out = in * factor.
func (b *Builder) Scale(in, out backend.DevicePtr, n int, factor float32) {
	b.Call("Scale", in, out, n, factor)
}

// BiasAdd adds a [cols] bias to every row; a nil bias records nothing.
func (b *Builder) BiasAdd(in, bias, out backend.DevicePtr, rows, cols int) {
	if bias == nil {
		return
	}
	b.Call("BiasAdd", in, bias, out, rows, cols)
}

// BiasAddNCHW adds a per-channel bias; a nil bias records nothing.
func (b *Builder) BiasAddNCHW(in, bias, out backend.DevicePtr, batch, channels, spatial int) {
	if bias == nil {
		return
	}
	b.Call("BiasAddNCHW", in, bias, out, batch, channels, spatial)
}

// Add is out = x + y.
func (b *Builder) Add(x, y, out backend.DevicePtr, n int) { b.Call("ElementwiseAdd", x, y, out, n) }

// Mul is out = x * y.
func (b *Builder) Mul(x, y, out backend.DevicePtr, n int) { b.Call("ElementwiseMul", x, y, out, n) }

// ResidualAdd is accum += resid.
func (b *Builder) ResidualAdd(accum, resid backend.DevicePtr, n int) {
	b.Call("ResidualAdd", accum, resid, n)
}

// AddAndScale is out = (x + y) * scale.
func (b *Builder) AddAndScale(x, y, out backend.DevicePtr, scale float32, n int) {
	b.Call("AddAndScale", x, y, out, scale, n)
}

// SiLU is the element-wise sigmoid linear unit.
func (b *Builder) SiLU(in, out backend.DevicePtr, n int) { b.Call("SiLU", in, out, n) }

// GELUTanh is the tanh-approximated GELU.
func (b *Builder) GELUTanh(in, out backend.DevicePtr, n int) { b.Call("GELUTanh", in, out, n) }

// ReLU is the rectifier.
func (b *Builder) ReLU(in, out backend.DevicePtr, n int) { b.Call("ReLU", in, out, n) }

// Sigmoid is the logistic function.
func (b *Builder) Sigmoid(in, out backend.DevicePtr, n int) { b.Call("Sigmoid", in, out, n) }

// ELU is the exponential linear unit with the given alpha.
func (b *Builder) ELU(in, out backend.DevicePtr, n int, alpha float32) {
	b.Call("ELU", in, out, n, alpha)
}

// Softmax is a row softmax of scale*x.
func (b *Builder) Softmax(in, out backend.DevicePtr, rows, cols int, scale float32) {
	b.Call("Softmax", in, out, rows, cols, scale)
}

// Slice copies the columns [start, start+length) of every row of in (inner wide) to out.
func (b *Builder) Slice(in, out backend.DevicePtr, outer, inner, start, length int) {
	b.Call("Slice", in, out, outer, inner, start, length)
}

// Concat joins two tensors along the inner dimension.
func (b *Builder) Concat(x, y, out backend.DevicePtr, outer, innerA, innerB int) {
	b.Call("Concat", x, y, out, outer, innerA, innerB)
}

// Transpose permutes the axes of in (shape and perm as in MathEngine.TransposePermute).
func (b *Builder) Transpose(in, out backend.DevicePtr, shape, perm []int) {
	b.Call("TransposePermute", in, out, shape, perm)
}

// Conv1D records a 1-D convolution; a nil weight records nothing.
func (b *Builder) Conv1D(w, bias, in, out backend.DevicePtr, inCh, outCh, inT, kernel, stride, dilation, groups, outT int) {
	if w == nil {
		return
	}
	b.Call("Conv1D", in, w, bias, out, inCh, outCh, inT, kernel, stride, dilation, groups, outT)
}

// ConvTranspose1D records a transposed 1-D convolution; a nil weight records nothing.
func (b *Builder) ConvTranspose1D(w, bias, in, out backend.DevicePtr, inCh, outCh, inT, kernel, stride, groups, outT int) {
	if w == nil {
		return
	}
	b.Call("ConvTranspose1D", in, w, bias, out, inCh, outCh, inT, kernel, stride, groups, outT)
}

// Conv2D records a batch-1 convolution; a nil weight records nothing.
func (b *Builder) Conv2D(w, bias, in, out backend.DevicePtr, inCh, outCh, inH, inW, kH, kW, strideH, strideW, padH, padW int) {
	if w == nil {
		return
	}
	b.Call("Conv2D", in, w, bias, out, 1, inCh, outCh, inH, inW, kH, kW, strideH, strideW, padH, padW)
}

// DepthwiseConv2D records a depthwise convolution; a nil weight records nothing.
func (b *Builder) DepthwiseConv2D(w, bias, in, out backend.DevicePtr, ch, inH, inW, kH, kW, strideH, strideW, padTop, padLeft, outH, outW int) {
	if w == nil {
		return
	}
	b.Call("DepthwiseConv2D", in, w, bias, out, ch, inH, inW, kH, kW, strideH, strideW, padTop, padLeft, outH, outW)
}

// Clamp limits every element to [lo, hi].
func (b *Builder) Clamp(in, out backend.DevicePtr, n int, lo, hi float32) {
	b.Call("Clamp", in, out, n, lo, hi)
}

// LogEpsilon is out = log(in + floor): the additive floor keeps silence finite.
func (b *Builder) LogEpsilon(in, out backend.DevicePtr, n int, floor float32) {
	b.Call("LogEpsilon", in, out, n, floor)
}

// RowScale scales the weight matrix in by the per-column scale vector (MathEngine.RowScale); a nil scale records nothing.
func (b *Builder) RowScale(in, scale, out backend.DevicePtr, rows, cols int) {
	if scale == nil {
		return
	}
	b.Call("RowScale", in, scale, out, rows, cols)
}

// VarianceNorm is the pocket-TTS variance norm.
func (b *Builder) VarianceNorm(in, alpha, out backend.DevicePtr, rows, dim int, eps float32) {
	b.Call("VarianceNorm", in, alpha, out, rows, dim, eps)
}

// SinCosTable fills a sin/cos feature table (see MathEngine.SinCosTable).
func (b *Builder) SinCosTable(out, pos, freqs backend.DevicePtr, rows, half int, layout backend.SinCosLayout, base, denom float32) {
	b.Call("SinCosTable", out, pos, freqs, rows, half, layout, base, denom)
}

// Dispatch records a named kernel launch.
func (b *Builder) Dispatch(kernel string, grid, group [3]uint32, buffers []backend.DevicePtr, args []any) {
	b.Call("DispatchKernel", kernel, grid, group, buffers, args)
}

// TempBuffers lets the owner of a Builder supply the short-lived intermediates of an op (see Builder.Temp); Get returns a buffer of at least
// the given size that stays valid until the program is released, Put makes it reusable by a later Get of the same size once the recorded op
// that used it is behind it (recording order is execution order).
type TempBuffers struct {
	Get func(bytes int64) (backend.DevicePtr, error)
	Put func(p backend.DevicePtr)
}
