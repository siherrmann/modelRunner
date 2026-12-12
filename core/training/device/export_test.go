package device

import "github.com/siherrmann/modelrunner/core/training/tensor"

// SetChunkElems lets tests shrink the scratch budget to force the chunked
// (huge LM head) code path on small matrices. It returns a restore function.
func SetChunkElems(n int) func() {
	old := maxChunkElems
	maxChunkElems = n
	return func() { maxChunkElems = old }
}

// ForceStreaming makes every following uploadWeight stream instead of going resident.
func (s *Session) ForceStreaming(on bool) { s.forceStream = on }

// Gemm2BF16Raw runs gemm2BF16 on tensors whose storage is reinterpreted as bf16 operands (benchmarks of the bare kernel: no conversion pass).
func (s *Session) Gemm2BF16Raw(a, b, c *tensor.T, m, n, k int, transA, transB bool) error {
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
	lda, ldb := k, k
	if transA {
		lda = m
	}
	if !transB {
		ldb = n
	}
	return s.gemm2BF16(pa, pb, pc, m, n, k, lda, ldb, n, transA, transB, false, 1, 0, 0, 0, 1)
}
