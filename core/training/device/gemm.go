package device

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Dense GEMM. Every matrix product of the trainer runs on the gemm2 kernels (gpuer/platform/{rocm,cuda,metal}: training_gemm2.*):
// bf16 operands in device memory, fp32 accumulation, the platform's matrix units (WMMA on RDNA4, nvcuda::wmma on sm_80+, simdgroup
// MMA on Apple GPUs, a register-tiled multiply of the same tiles elsewhere). There is no second GEMM: f32 operands are converted (or
// packed into three bf16 planes for Precise) by the host side of gemm2 (gemm2.go), so the result does not depend on the platform beyond
// summation order.

// matMul is c = op(a) . op(b) on raw device pointers with natural strides: a is [m,k] ([k,m] when
// transA), b is [k,n] ([n,k] when transB), c is [m,n].
func (s *Session) matMul(a, b, c backend.DevicePtr, m, n, k int, transA, transB bool) error {
	lda, ldb := k, n
	if transA {
		lda = m
	}
	if transB {
		ldb = k
	}
	return s.dispatchGemm(a, b, c, m, n, k, lda, ldb, n, transA, transB, false, false, 1, 0, 0, 0, 1)
}

func (s *Session) dispatchGemm(a, b, c backend.DevicePtr, m, n, k, lda, ldb, ldc int, transA, transB, accumulate, precise bool, batch int, sa, sb, sc uint64, bdiv int) error {
	if m < 1 || n < 1 || batch < 1 {
		return nil
	}
	if k < 1 { // an empty sum: C = 0, or unchanged when accumulating
		if accumulate {
			return nil
		}
		if ldc != n || (batch > 1 && sc != uint64(m)*uint64(n)) {
			return fmt.Errorf("gpu: GEMM with K = 0 into a strided C (%dx%d, ldc %d, batch %d)", m, n, ldc, batch)
		}
		total := int64(batch) * int64(m) * int64(n)
		return s.G.Engine.DispatchKernel(s.ctx, "fill_kernel", [3]uint32{uint32(min(max((total+255)/256, 1), 65535)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{c}, []any{intconv.To[int32](total), float32(0)})
	}
	return s.gemm2(a, b, c, m, n, k, lda, ldb, ldc, transA, transB, accumulate, precise, batch, sa, sb, sc, bdiv)
}

// Gemm implements ops.Dev: a batched product on sub-matrices addressed by element offsets.
func (s *Session) Gemm(g ops.GemmArgs) error {
	pa, err := s.ptr(g.A)
	if err != nil {
		return err
	}
	pb, err := s.ptr(g.B)
	if err != nil {
		return err
	}
	pc, err := s.ptr(g.C)
	if err != nil {
		return err
	}
	sub := func(p backend.DevicePtr, t *tensor.T, off int) backend.DevicePtr {
		return p.Offset(int64(off)*4, int64(t.Size()-off)*4)
	}
	s.MarkWritten(g.C)
	return s.dispatchGemm(sub(pa, g.A, g.AOff), sub(pb, g.B, g.BOff), sub(pc, g.C, g.COff), g.M, g.N, g.K, g.LDA, g.LDB, g.LDC,
		g.TransA, g.TransB, g.Accumulate, g.Precise, max(g.Batch, 1), intconv.To[uint64](g.StrideA), intconv.To[uint64](g.StrideB), intconv.To[uint64](g.StrideC), max(g.BDiv, 1))
}
