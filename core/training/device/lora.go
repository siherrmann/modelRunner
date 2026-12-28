package device

import (
	"fmt"
	"sync/atomic"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// LoRA folded into the dense projection products (ops.LoRAFolder; gpuer/platform/rocm/shaders/training_lora.hip):
//
//	forward   y  = [x | t] . [W | s B]^T         t = x A^T   (one GEMM over K = in + r; no delta tensor, no axpy)
//	backward  dx = [dy | dt] . [W ; A]           dt = s dy B  (one GEMM over K = out + r; no separate dt.A product, no AddInto)
//	          dB += (s t)^T-product, dA += dt^T x  accumulated straight into the gradient buffers
//
// The operand buffers get r extra columns per row; small tensor-core kernels compute the skinny products x A^T and dy B and append their bf16 result.
// Used when the platform has the kernels, in and out are multiples of 16 and the whole matrix fits one decode chunk; otherwise Linear falls back to
// the generic LoRA ops. Capability and kernel presence decide.

var _ ops.LoRAFolder = (*Weight)(nil)

func (s *Session) loraAvailable() bool {
	if s.loraState == 0 {
		s.loraState = 2
		if s.fusedAvailable("lora_t_n1_kernel") {
			s.loraState = 1
		}
	}
	return s.loraState == 1
}

// loraNJ is the number of 16-wide fragments the skinny kernels use for rank r.
func loraNJ(r int) int {
	switch {
	case r <= 16:
		return 1
	case r <= 32:
		return 2
	}
	return 4
}

func (w *Weight) loraOK(r int) bool {
	return w.s.loraAvailable() && w.bf16 == nil && w.stack == nil && w.in%16 == 0 && w.out%16 == 0 && r >= 8 && r <= 64 && r%8 == 0 && w.chunkRows() >= w.out
}

func (s *Session) loraCvt2D(src backend.DevicePtr, dst backend.DevicePtr, rows, cols, ld, ldd int) error {
	g := min((int64(rows)*int64((cols+3)/4)+255)/256, 1<<20)
	return s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_2d_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{src, dst}, []any{int32(1), intconv.To[int32](rows), intconv.To[int32](cols), intconv.To[int32](ld), intconv.To[int32](ldd), uint64(0), uint64(0)})
}

// LoRAForwardDev computes y = x W^T + s (x A^T) B^T and returns t = x A^T [m, r]; ok=false when the shapes do not qualify (the caller then runs the unfused ops).
func (w *Weight) LoRAForwardDev(_ ops.Dev, x *tensor.T, m int, a, b *tensor.T, scale float32) (y, t *tensor.T, ok bool) {
	r := a.Shape[0]
	if !w.loraOK(r) {
		return nil, nil, false
	}
	s := w.s
	in, out := w.in, w.out
	ldx := in + r
	xp, err := s.ptr(x)
	must(err)
	ap, err := s.ptr(a)
	must(err)
	bp, err := s.ptr(b)
	must(err)
	y, t = s.Alloc(m, out), s.Alloc(m, r)
	yp, err := s.ptr(y)
	must(err)
	tp, err := s.ptr(t)
	must(err)
	must(s.grow(&s.abuf, int64(m)*int64(ldx)*2))
	must(s.loraCvt2D(xp, s.abuf.ptr, m, in, in, ldx))
	abf, err := s.fscratch("loraA", int64(r)*int64(in)*2)
	must(err)
	must(s.cvtBF16(ap, abf, int64(r)*int64(in)))
	eng := s.G.Engine
	must(eng.DispatchKernel(s.ctx, fmt.Sprintf("lora_t_n%d_kernel", loraNJ(r)), [3]uint32{intconv.To[uint32]((m + 63) / 64), 1, 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{s.abuf.ptr, abf, tp}, []any{intconv.To[int32](m), intconv.To[int32](in), intconv.To[int32](r), intconv.To[int32](ldx)}))
	w.syncIfStreamed()
	wb, err := w.bf16RowsLd(0, out, ldx, 0)
	must(err)
	g := min((int64(out)*int64(r)+255)/256, 1<<20)
	must(eng.DispatchKernel(s.ctx, "lora_tail_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{bp, wb}, []any{intconv.To[int32](out), intconv.To[int32](in), intconv.To[int32](r), intconv.To[int32](ldx), scale}))
	must(s.gemm2BF16(s.abuf.ptr, wb, yp, m, out, ldx, ldx, ldx, out, false, true, false, 1, 0, 0, 0, 1))
	s.MarkWritten(y)
	s.MarkWritten(t)
	s.loraCalls++
	atomic.AddInt64(&totalLoRACalls, 1)
	return y, t, true
}

// LoRABackwardDev computes dx = dy W + dt A (dt = s dy B; nil when !needDX) and accumulates dB += s dy^T t, dA += dt^T x into gB / gA (nil: frozen).
func (w *Weight) LoRABackwardDev(_ ops.Dev, dy, x, t *tensor.T, m int, a, b, gA, gB *tensor.T, scale float32, needDX bool) (dx *tensor.T, ok bool) {
	r := a.Shape[0]
	if !w.loraOK(r) {
		return nil, false
	}
	s := w.s
	in, out := w.in, w.out
	ldy := out + r
	dyp, err := s.ptr(dy)
	must(err)
	xp, err := s.ptr(x)
	must(err)
	tp, err := s.ptr(t)
	must(err)
	ap, err := s.ptr(a)
	must(err)
	bp, err := s.ptr(b)
	must(err)
	eng := s.G.Engine
	// dy -> [m][out + r] bf16, then dt = s dy B appended to every row
	must(s.grow(&s.abuf, int64(m)*int64(ldy)*2))
	must(s.loraCvt2D(dyp, s.abuf.ptr, m, out, out, ldy))
	bt, err := s.fscratch("loraBt", int64(r)*int64(out)*2)
	must(err)
	g := min((int64(out)*int64(r)+255)/256, 1<<20)
	must(eng.DispatchKernel(s.ctx, "lora_bt_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{bp, bt}, []any{intconv.To[int32](out), intconv.To[int32](r)}))
	must(eng.DispatchKernel(s.ctx, fmt.Sprintf("lora_dt_n%d_kernel", loraNJ(r)), [3]uint32{intconv.To[uint32]((m + 63) / 64), 1, 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{s.abuf.ptr, bt}, []any{intconv.To[int32](m), intconv.To[int32](out), intconv.To[int32](r), intconv.To[int32](ldy), scale}))
	if needDX {
		dx = s.Alloc(m, in)
		dxp, err := s.ptr(dx)
		must(err)
		w.syncIfStreamed()
		wb, err := w.bf16RowsLd(0, out, in, int64(r)*int64(in))
		must(err)
		// the adapter's A rows follow the weight rows (K-major B operand [out + r][in])
		must(s.cvtBF16(ap, wb.Offset(int64(out)*int64(in)*2, int64(r)*int64(in)*2), int64(r)*int64(in)))
		must(s.gemm2BF16(s.abuf.ptr, wb, dxp, m, in, out+r, ldy, in, in, false, false, false, 1, 0, 0, 0, 1))
		s.MarkWritten(dx)
	}
	if gB != nil {
		gp, err := s.ptr(gB)
		must(err)
		ts, err := s.fscratch("loraT", int64(m)*int64(r)*2)
		must(err)
		must(eng.DispatchKernel(s.ctx, "cast_f32_bf16_mul_kernel", [3]uint32{uint32(max(min((int64(m)*int64(r)+255)/256, 1<<20), 1)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{tp, ts}, []any{intconv.To[uint64](int64(m) * int64(r)), scale}))
		must(s.gemm2BF16(s.abuf.ptr, ts, gp, out, r, m, ldy, r, r, true, false, true, 1, 0, 0, 0, 1))
		s.MarkWritten(gB)
	}
	if gA != nil {
		gp, err := s.ptr(gA)
		must(err)
		must(s.grow(&s.bbuf, int64(m)*int64(in)*2))
		must(s.cvtBF16(xp, s.bbuf.ptr, int64(m)*int64(in)))
		must(s.gemm2BF16(s.abuf.ptr.Offset(int64(out)*2, s.abuf.ptr.Size()-int64(out)*2), s.bbuf.ptr, gp, r, in, m, ldy, in, in, true, false, true, 1, 0, 0, 0, 1))
		s.MarkWritten(gA)
	}
	s.loraCalls++
	atomic.AddInt64(&totalLoRACalls, 1)
	return dx, true
}

// LoRACalls is the number of adapter products (forward and backward) that ran on the folded path.
func (s *Session) LoRACalls() int { return s.loraCalls }

var totalLoRACalls int64

// TotalLoRACalls is the number of folded adapter products over all sessions of the process (tests).
func TotalLoRACalls() int { return int(atomic.LoadInt64(&totalLoRACalls)) }
