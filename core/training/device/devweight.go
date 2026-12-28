package device

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

var (
	_ ops.Dev       = (*Session)(nil)
	_ ops.DevWeight = (*Weight)(nil)
)

// MulTDev computes y[m,out] = x[m,in] . W^T entirely on the device: against the pinned bf16 copy when there is one, else the weight is
// decoded to bf16 row chunk by row chunk (a 262k-row LM head does not fit one scratch matrix) and every chunk multiplied into its
// columns of y. Both run on the one GEMM (gemm2).
func (w *Weight) MulTDev(_ ops.Dev, x *tensor.T, m int) *tensor.T {
	s := w.s
	y := s.Alloc(m, w.out)
	xp, err := s.ptr(x)
	must(err)
	yp, err := s.ptr(y)
	must(err)
	if w.bf16 != nil {
		must(w.mulTBF16(xp, yp, m))
	} else {
		must(w.mulTChunked(xp, yp, m))
	}
	return y
}

// MulBackDev computes dx[m,in] = dy[m,out] . W on the device (pinned copy or chunked decode, as MulTDev).
func (w *Weight) MulBackDev(_ ops.Dev, dy *tensor.T, m int) *tensor.T {
	s := w.s
	dx := s.Alloc(m, w.in)
	dp, err := s.ptr(dy)
	must(err)
	xp, err := s.ptr(dx)
	must(err)
	if w.bf16 != nil {
		must(w.mulBackBF16(dp, xp, m))
	} else {
		must(w.mulBackChunked(dp, xp, m))
	}
	return dx
}

// ldBF16 is the row stride of the decoded bf16 weight: in rounded up to 8, the alignment gemm2's vector loads need.
func (w *Weight) ldBF16() int { return roundUp8(w.in) }

// syncIfStreamed waits for queued kernels before the shared staging buffer is
// overwritten (a host->device copy is not ordered with work on the compute stream).
func (w *Weight) syncIfStreamed() {
	if w.dev == nil && w.stack == nil {
		must(w.s.Sync())
	}
}

var _ ops.BF16Pinner = (*Weight)(nil)

// PinBF16 decodes the whole matrix to bf16 once and keeps the copy until release is called; MulTDev and MulBackDev then multiply against
// it directly (no per-call decode). It does nothing when the matrix is small (the per-call decode is cheap), the copy would be too large,
// or the device has no room for it.
func (w *Weight) PinBF16() (release func()) {
	noop := func() {}
	s := w.s
	ld := w.ldBF16()
	bytes := int64(w.out) * int64(ld) * 2
	if w.bf16 != nil || bytes < 64<<20 || bytes > 4<<30 {
		return noop
	}
	// A copy that makes the device page (WDDM evicts other buffers to host memory once VRAM is full) costs far more than the decodes it saves:
	// pin only when the card has the copy plus a margin free (measured: a nearly full card made the head 6x slower).
	if mi, ok := s.G.Driver.(backend.MemoryInfoer); ok {
		free, _ := mi.FreeMemory()
		if free < bytes+pinMargin {
			return noop
		}
	}
	p, err := s.G.Driver.Alloc(bytes)
	if err != nil {
		return noop
	}
	cr := w.chunkRows()
	for lo := 0; lo < w.out; lo += cr {
		hi := min(lo+cr, w.out)
		w.syncIfStreamed()
		if derr := w.bf16RowsInto(p.Offset(int64(lo)*int64(ld)*2, int64(hi-lo)*int64(ld)*2), lo, hi, ld); derr != nil {
			_ = s.Sync()
			_ = s.G.Driver.Free(p)
			return noop
		}
	}
	w.bf16 = p
	s.pinCount++
	return func() {
		_ = s.Sync()
		_ = s.G.Driver.Free(p)
		w.bf16 = nil
	}
}

// mulTBF16 is y[m,out] = x[m,in] . W^T against the pinned bf16 copy.
func (w *Weight) mulTBF16(xp, yp backend.DevicePtr, m int) error {
	s := w.s
	ap, lda, _, err := s.prepBF16Op(xp, &s.abuf, opnd{rowK: true, rows: m, cols: w.in, ld: w.in, batches: 1})
	if err != nil {
		return err
	}
	return s.gemm2BF16(ap, w.bf16, yp, m, w.out, w.in, lda, w.ldBF16(), w.out, false, true, false, 1, 0, 0, 0, 1)
}

// mulBackBF16 is dx[m,in] = dy[m,out] . W against the pinned bf16 copy (one product over K = out, split over the grid by gemm2BF16).
func (w *Weight) mulBackBF16(dp, xp backend.DevicePtr, m int) error {
	s := w.s
	ap, lda, _, err := s.prepBF16Op(dp, &s.abuf, opnd{rowK: true, rows: m, cols: w.out, ld: w.out, batches: 1})
	if err != nil {
		return err
	}
	return s.gemm2BF16(ap, w.bf16, xp, m, w.in, w.out, lda, w.ldBF16(), w.in, false, false, false, 1, 0, 0, 0, 1)
}

// Pins is the number of successful PinBF16 calls so far.
func (s *Session) Pins() int { return s.pinCount }

// bf16Rows decodes rows [lo,hi) of the weight into bf16 scratch with row stride ldBF16 (dequantize_to_bf16_kernel: one pass, no f32 intermediate).
func (w *Weight) bf16Rows(lo, hi int) (backend.DevicePtr, error) {
	return w.bf16RowsLd(lo, hi, w.ldBF16(), 0)
}

// bf16RowsLd is bf16Rows with a row stride ldd >= in (room for appended adapter columns) and extra spare elements after the last row (appended rows).
func (w *Weight) bf16RowsLd(lo, hi, ldd int, extra int64) (backend.DevicePtr, error) {
	s := w.s
	if err := s.grow(&s.wbf, (int64(hi-lo)*int64(ldd)+extra)*2); err != nil {
		return nil, err
	}
	return s.wbf.ptr, w.bf16RowsInto(s.wbf.ptr, lo, hi, ldd)
}

// bf16RowsInto decodes rows [lo,hi) to bf16 at dst, row r at dst[(r-lo)*ldd].
func (w *Weight) bf16RowsInto(dst backend.DevicePtr, lo, hi, ldd int) error {
	s := w.s
	src, err := w.rawRows(lo, hi)
	if err != nil {
		return err
	}
	n := int64(hi-lo) * int64(w.in)
	if w.k == kF32 {
		if ldd == w.in {
			return s.cvtBF16(src, dst, n)
		}
		g := min((int64(hi-lo)*int64((w.in+3)/4)+255)/256, 1<<20)
		return s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_2d_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{src, dst}, []any{int32(1), intconv.To[int32](hi - lo), intconv.To[int32](w.in), intconv.To[int32](w.in), intconv.To[int32](ldd), uint64(0), uint64(0)})
	}
	g := min(((n+7)/8+255)/256, 1<<20)
	return s.G.Engine.DispatchKernel(s.ctx, "dequantize_to_bf16_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{src, dst}, []any{intconv.To[uint64](n), intconv.To[int32](w.qt), intconv.To[int32](w.in), intconv.To[int32](ldd)})
}

// mulTChunked is y[m,out] = x[m,in] . W^T on the bf16 path: x is converted once, every row chunk of W is decoded to bf16 and multiplied,
// the result columns land directly in y (ldc = out).
func (w *Weight) mulTChunked(xp, yp backend.DevicePtr, m int) error {
	s := w.s
	ap, lda, _, err := s.prepBF16Op(xp, &s.abuf, opnd{rowK: true, rows: m, cols: w.in, ld: w.in, batches: 1})
	if err != nil {
		return err
	}
	cr := w.chunkRows()
	for lo := 0; lo < w.out; lo += cr {
		hi := min(lo+cr, w.out)
		w.syncIfStreamed()
		wb, err := w.bf16Rows(lo, hi)
		if err != nil {
			return err
		}
		if err := s.gemm2BF16(ap, wb, yp.Offset(int64(lo)*4, yp.Size()-int64(lo)*4), m, hi-lo, w.in, lda, w.ldBF16(), w.out, false, true, false, 1, 0, 0, 0, 1); err != nil {
			return err
		}
	}
	return nil
}

// mulBackChunked is dx[m,in] = dy[m,out] . W on the bf16 path: per row chunk of W, the matching column slice of dy times the decoded chunk,
// accumulated into dx.
func (w *Weight) mulBackChunked(dp, xp backend.DevicePtr, m int) error {
	s := w.s
	cr := w.chunkRows()
	for lo := 0; lo < w.out; lo += cr {
		hi := min(lo+cr, w.out)
		n := hi - lo
		ap, lda, _, err := s.prepBF16Op(dp.Offset(int64(lo)*4, dp.Size()-int64(lo)*4), &s.abuf, opnd{rowK: true, rows: m, cols: n, ld: w.out, batches: 1})
		if err != nil {
			return err
		}
		w.syncIfStreamed()
		wb, err := w.bf16Rows(lo, hi)
		if err != nil {
			return err
		}
		if err := s.gemm2BF16(ap, wb, xp, m, w.in, n, lda, w.ldBF16(), w.in, false, false, lo > 0, 1, 0, 0, 0, 1); err != nil {
			return err
		}
	}
	return nil
}

// pinMargin is the free device memory that must remain after a pinned bf16 copy is allocated.
const pinMargin = 2 << 30
