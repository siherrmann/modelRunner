package device

import (
	"strings"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// The trainer's one dense GEMM (gpuer/platform/{rocm,cuda,metal}: training_gemm2.*): both operands are converted to bf16 once into
// scratch (cast_f32_bf16_kernel / cast_f32_bf16_2d_kernel; weights are decoded straight to bf16, see devweight.go), then
// gemm_bf16_{nt,nn,tn,tt}_kernel multiplies them in output tiles of backend.Gemm2Tile (128x128 on ROCm/CUDA, 64x64 on Metal); a long K
// with few output tiles is split over the grid and the partial products summed by gemm_splitk_reduce_kernel (deterministic, no
// atomics). bf16 round-to-nearest-even operands, fp32 accumulation. Precise products are ONE multiply over a 3x longer K (see gemm2Precise).

func roundUp8(n int) int { return (n + 7) &^ 7 }

// fusedAvailable reports whether a fused training kernel that exists on every platform (flash attention, LoRA folding) is in the loaded
// module.
func (s *Session) fusedAvailable(kernel string) bool { return s.hasKernel(kernel) }

// wmmaOnlyAvailable is fusedAvailable for the kernels that exist only as gfx12 WMMA kernels (delta_rule_*_wave_d128, hadamard_train_wave): other ROCm
// targets compile them as empty stubs, so the driver must report its matrix units as well.
func (s *Session) wmmaOnlyAvailable(kernel string) bool {
	d, ok := s.G.Driver.(interface{ DenseAttentionWMMA() bool })
	return ok && d.DenseAttentionWMMA() && s.hasKernel(kernel)
}

// flashExactHeads reports whether the flash kernels are gfx12's WMMA kernels, which run exactly the head sizes 64/128/256/512 (the Metal
// and portable kernels run any multiple of 8 up to 512).
func (s *Session) flashExactHeads() bool {
	d, ok := s.G.Driver.(interface{ DenseAttentionWMMA() bool })
	return ok && d.DenseAttentionWMMA() && s.G.Driver.Name() == "rocm"
}

// hasKernel reports whether the loaded module defines the named kernel. It launches the kernel on an empty grid.
func (s *Session) hasKernel(name string) bool {
	err := s.G.Engine.DispatchKernel(s.ctx, name, [3]uint32{0, 1, 1}, [3]uint32{256, 1, 1}, nil, nil)
	return err == nil || !strings.Contains(err.Error(), "not found")
}

// opnd describes one operand as stored: rows x cols elements per batch, element (r,c) at [z*stride + r*ld + c].
// Row-K operands have K along c (needs ld % 8 == 0), K-major ones K along r (needs ld % 4 == 0).
type opnd struct {
	rowK       bool
	rows, cols int
	ld         int
	stride     uint64
	batches    int
}

// prepBF16 converts the operand into scratch dst and returns the leading dimension and batch stride of the converted copy. A dense-enough
// operand is converted flat (same indexing); a thin slice of a wide matrix is gathered into a compact copy.
func (s *Session) prepBF16Op(src backend.DevicePtr, dst *scratch, o opnd) (backend.DevicePtr, int, uint64, error) {
	ld, st, err := s.prepBF16(src, dst, o)
	return dst.ptr, ld, st, err
}

func (s *Session) prepBF16(src backend.DevicePtr, dst *scratch, o opnd) (ld2 int, stride2 uint64, err error) {
	align := 4
	if o.rowK {
		align = 8
	}
	extent := int64(o.batches-1)*intconv.To[int64](o.stride) + int64(o.rows-1)*int64(o.ld) + int64(o.cols)
	data := int64(o.batches) * int64(o.rows) * int64(o.cols)
	if o.ld%align == 0 && (o.batches == 1 || intconv.To[int](o.stride)%align == 0) && extent <= data+data/2+4096 {
		if err = s.grow(dst, extent*2); err != nil {
			return
		}
		g := min((extent+4095)/4096, 65535)
		err = s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{src, dst.ptr}, []any{intconv.To[uint64](extent)})
		return o.ld, o.stride, err
	}
	ld2 = roundUp8(o.cols)
	stride2 = intconv.To[uint64](o.rows) * intconv.To[uint64](ld2)
	if err = s.grow(dst, 2*int64(o.batches)*intconv.To[int64](stride2)); err != nil {
		return
	}
	total := int64(o.batches) * int64(o.rows) * int64((o.cols+3)/4)
	g := min((total+255)/256, 1<<20)
	err = s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_2d_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{src, dst.ptr}, []any{intconv.To[int32](o.batches), intconv.To[int32](o.rows), intconv.To[int32](o.cols), intconv.To[int32](o.ld), intconv.To[int32](ld2), o.stride, stride2})
	return
}

// gemmOperands builds the stored-shape descriptions of A and B for a product.
func gemmOperands(m, n, k, lda, ldb int, transA, transB bool, batch, nb int, sa, sb uint64) (a, b opnd) {
	if transA {
		a = opnd{rowK: false, rows: k, cols: m, ld: lda, stride: sa, batches: batch}
	} else {
		a = opnd{rowK: true, rows: m, cols: k, ld: lda, stride: sa, batches: batch}
	}
	if transB {
		b = opnd{rowK: true, rows: n, cols: k, ld: ldb, stride: sb, batches: nb}
	} else {
		b = opnd{rowK: false, rows: k, cols: n, ld: ldb, stride: sb, batches: nb}
	}
	return
}

// gemm2 runs a product on f32 operands: they are converted to bf16 scratch in the layout the kernel loads (or packed into three bf16
// planes for precise) and multiplied by gemm2BF16. Every shape is accepted: operands that do not meet the kernel's alignment are
// gathered into a compact, aligned copy.
func (s *Session) gemm2(a, b, c backend.DevicePtr, m, n, k, lda, ldb, ldc int, transA, transB, accumulate, precise bool, batch int, sa, sb, sc uint64, bdiv int) error {
	nb := (batch-1)/bdiv + 1
	if precise {
		return s.gemm2Precise(a, b, c, m, n, k, lda, ldb, ldc, transA, transB, accumulate, batch, nb, sa, sb, sc, bdiv)
	}
	oa, ob := gemmOperands(m, n, k, lda, ldb, transA, transB, batch, nb, sa, sb)
	lda2, sa2, err := s.prepBF16(a, &s.abuf, oa)
	if err != nil {
		return err
	}
	ldb2, sb2, err := s.prepBF16(b, &s.bbuf, ob)
	if err != nil {
		return err
	}
	return s.gemm2BF16(s.abuf.ptr, s.bbuf.ptr, c, m, n, k, lda2, ldb2, ldc, transA, transB, accumulate, batch, sa2, sb2, sc, bdiv)
}

// gemm2Precise is the 3-term product xh.wh + xl.wh + xh.wl (see GemmArgs.Precise) as ONE multiply over a K three times longer: both operands are
// packed into bf16 scratch as [Xh | Xl | Xh] and [Wh | Wh | Wl] along K (cast_f32_bf16_p3_kernel), so it costs one pass over the output, not three.
func (s *Session) gemm2Precise(a, b, c backend.DevicePtr, m, n, k, lda, ldb, ldc int, transA, transB, accumulate bool, batch, nb int, sa, sb, sc uint64, bdiv int) error {
	pack := func(src backend.DevicePtr, dst *scratch, o opnd, loMask int) (ldd int, sD uint64, err error) {
		if !o.rowK { // K runs along the rows of the source: the three segments stack as row blocks
			ldd = roundUp8(o.cols)
			sD = intconv.To[uint64](3*o.rows) * intconv.To[uint64](ldd)
		} else {
			ldd = roundUp8(3 * o.cols)
			sD = intconv.To[uint64](o.rows) * intconv.To[uint64](ldd)
		}
		if err = s.grow(dst, 2*int64(o.batches)*intconv.To[int64](sD)); err != nil {
			return
		}
		total := int64(o.batches) * int64(o.rows) * int64(o.cols)
		g := min((total+255)/256, 1<<20)
		km := int32(0)
		if !o.rowK {
			km = 1
		}
		err = s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_p3_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{src, dst.ptr},
			[]any{intconv.To[int32](o.batches), intconv.To[int32](o.rows), intconv.To[int32](o.cols), intconv.To[int32](o.ld), intconv.To[int32](ldd), o.stride, sD, km, intconv.To[int32](loMask)})
		return
	}
	oa, ob := gemmOperands(m, n, k, lda, ldb, transA, transB, batch, nb, sa, sb)
	lda2, sa2, err := pack(a, &s.abuf, oa, 2)
	if err != nil {
		return err
	}
	ldb2, sb2, err := pack(b, &s.bbuf, ob, 4)
	if err != nil {
		return err
	}
	return s.gemm2BF16(s.abuf.ptr, s.bbuf.ptr, c, m, n, 3*k, lda2, ldb2, ldc, transA, transB, accumulate, batch, sa2, sb2, sc, bdiv)
}

// gemm2BF16 launches the multiply on bf16 operands already in device memory (layouts and alignment as prepBF16 produces them). A long K with
// too few output tiles to fill the machine is split over the grid; the partial products go to a compact workspace and are summed by a
// reduction kernel (which also applies accumulate).
func (s *Session) gemm2BF16(a, b, c backend.DevicePtr, m, n, k, lda, ldb, ldc int, transA, transB, accumulate bool, batch int, sa, sb, sc uint64, bdiv int) error {
	name := map[[2]bool]string{
		{false, true}:  "gemm_bf16_nt_kernel",
		{false, false}: "gemm_bf16_nn_kernel",
		{true, false}:  "gemm_bf16_tn_kernel",
		{true, true}:   "gemm_bf16_tt_kernel",
	}[[2]bool{transA, transB}]
	tile, threads := backend.Gemm2Tile(s.G.Driver.Name())
	tiles := ((n + tile - 1) / tile) * ((m + tile - 1) / tile)
	ksplit, kslice := 1, k
	// output area in 128 x 128 units (at least 1), so every platform splits alike
	if blocks := max(1, (tiles*batch*tile*tile+128*128-1)/(128*128)); blocks < 128 && k >= 1024 {
		ksplit = min(min(16, (192+blocks-1)/blocks), k/512)
		if ksplit > 1 {
			kslice = (((k + ksplit - 1) / ksplit) + 31) &^ 31
			ksplit = (k + kslice - 1) / kslice
		}
	}
	grid := [3]uint32{intconv.To[uint32](tiles), intconv.To[uint32](batch * ksplit), 1}
	eng := s.G.Engine
	acc := int32(0)
	if accumulate {
		acc = 1
	}
	if ksplit <= 1 {
		return eng.DispatchKernel(s.ctx, name, grid, [3]uint32{intconv.To[uint32](threads), 1, 1}, []backend.DevicePtr{a, b, c},
			[]any{intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), intconv.To[int32](lda), intconv.To[int32](ldb), intconv.To[int32](ldc), acc, sa, sb, sc, intconv.To[int32](bdiv), int32(1), intconv.To[int32](k), uint64(0)})
	}
	ldw := (n + 3) &^ 3
	sCw := intconv.To[uint64](m) * intconv.To[uint64](ldw)
	sSplit := intconv.To[uint64](batch) * sCw
	if err := s.grow(&s.kbuf, 4*int64(ksplit)*intconv.To[int64](sSplit)); err != nil {
		return err
	}
	if err := eng.DispatchKernel(s.ctx, name, grid, [3]uint32{intconv.To[uint32](threads), 1, 1}, []backend.DevicePtr{a, b, s.kbuf.ptr},
		[]any{intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), intconv.To[int32](lda), intconv.To[int32](ldb), intconv.To[int32](ldw), int32(0), sa, sb, sCw, intconv.To[int32](bdiv), int32(ksplit), intconv.To[int32](kslice), sSplit}); err != nil {
		return err
	}
	total := int64(batch) * int64(m) * int64(n)
	g := min((total+255)/256, 1<<20)
	return eng.DispatchKernel(s.ctx, "gemm_splitk_reduce_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{s.kbuf.ptr, c},
		[]any{intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](ldw), sCw, sSplit, intconv.To[int32](ldc), sc, acc, int32(ksplit), intconv.To[int32](batch)})
}

// cvtBF16 converts elems fp32 values at src into bf16 at dst (flat, same indexing).
func (s *Session) cvtBF16(src, dst backend.DevicePtr, elems int64) error {
	g := min((elems+4095)/4096, 65535)
	return s.G.Engine.DispatchKernel(s.ctx, "cast_f32_bf16_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{src, dst}, []any{intconv.To[uint64](elems)})
}
