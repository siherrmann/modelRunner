package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

func bf16r(f float32) float64 {
	u := math.Float32bits(f)
	u += 0x7fff + ((u >> 16) & 1)
	return float64(math.Float32frombits(u & 0xffff0000))
}

// TestGemm2Layouts checks the second-generation GEMM against an fp64 product of the bf16-rounded operands, for the four transpose
// layouts, tile-edge shapes (M, N not multiples of the 128 tile, K not a multiple of the 32 step), batches with a shared B (GQA, bdiv),
// strided sub-matrices and accumulation. The operands are rounded identically on both sides, so only the fp32 summation order differs.
func TestGemm2Layouts(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(11))
	type sh struct{ m, n, k, batch, bdiv int }
	shapes := []sh{{128, 128, 32, 1, 1}, {130, 136, 40, 1, 1}, {257, 72, 104, 1, 1}, {64, 200, 24, 3, 1}, {96, 80, 56, 6, 3}, {300, 520, 1032, 1, 1}, {16, 2048, 16, 2, 2}, {64, 96, 8192, 1, 1}, {130, 40, 4104, 2, 1}, {32, 2560, 3000, 1, 1}}
	for _, p := range shapes {
		for combo := 0; combo < 4; combo++ {
			for _, accum := range []bool{false, true} {
				for _, prec := range []bool{false, true} {
					ta, tb := combo&1 == 1, combo&2 == 2
					nb := (p.batch-1)/p.bdiv + 1
					// stored layouts, leading dimension padded to a multiple of 8 (>= the logical width) plus a batch stride
					lda, ldb := roundUp(p.k, 8), roundUp(p.n, 8)
					arows, brows := p.m, p.k
					if ta {
						lda, arows = roundUp(p.m, 8), p.k
					}
					if tb {
						ldb, brows = roundUp(p.k, 8), p.n
					}
					sa, sb, sc := arows*lda, brows*ldb, p.m*roundUp(p.n, 4)
					ldc := roundUp(p.n, 4)
					aOff, bOff := 8, 16 // offset into the tensor: sub-matrix addressing
					A := tensor.New(aOff + p.batch*sa)
					B := tensor.New(bOff + nb*sb)
					C := tensor.New(p.batch * sc)
					for i := range A.Data {
						A.Data[i] = float32(rng.NormFloat64())
					}
					for i := range B.Data {
						B.Data[i] = float32(rng.NormFloat64())
					}
					for i := range C.Data {
						C.Data[i] = float32(rng.NormFloat64())
					}
					want := make([]float64, len(C.Data))
					for z := 0; z < p.batch; z++ {
						for i := 0; i < p.m; i++ {
							for j := 0; j < p.n; j++ {
								var acc float64
								for l := 0; l < p.k; l++ {
									var av, bv float32
									if ta {
										av = A.Data[aOff+z*sa+l*lda+i]
									} else {
										av = A.Data[aOff+z*sa+i*lda+l]
									}
									if tb {
										bv = B.Data[bOff+(z/p.bdiv)*sb+j*ldb+l]
									} else {
										bv = B.Data[bOff+(z/p.bdiv)*sb+l*ldb+j]
									}
									if prec {
										acc += float64(av) * float64(bv)
									} else {
										acc += bf16r(av) * bf16r(bv)
									}
								}
								idx := z*sc + i*ldc + j
								if accum {
									acc += float64(C.Data[idx])
								}
								want[idx] = acc
							}
						}
					}
					c0 := C.Clone()
					for _, x := range []*tensor.T{A, B, c0} {
						x.Transient = false
					}
					if err := s.Gemm(ops.GemmArgs{A: A, AOff: aOff, LDA: lda, B: B, BOff: bOff, LDB: ldb, C: c0, LDC: ldc, M: p.m, N: p.n, K: p.k,
						TransA: ta, TransB: tb, Accumulate: accum, Precise: prec, Batch: p.batch, StrideA: sa, StrideB: sb, StrideC: sc, BDiv: p.bdiv}); err != nil {
						t.Fatal(err)
					}
					got := c0.Host()
					var maxErr, maxRef float64
					for z := 0; z < p.batch; z++ {
						for i := 0; i < p.m; i++ {
							for j := 0; j < p.n; j++ {
								idx := z*sc + i*ldc + j
								maxErr = math.Max(maxErr, math.Abs(float64(got[idx])-want[idx]))
								maxRef = math.Max(maxRef, math.Abs(want[idx]))
							}
						}
					}
					tol := 2e-5
					if prec {
						tol = 3e-5 // hi+lo bf16: ~16 mantissa bits per operand
					}
					if maxErr > tol*maxRef+1e-4 {
						t.Errorf("shape %+v ta=%v tb=%v accum=%v precise=%v: max error %g (max abs ref %g)", p, ta, tb, accum, prec, maxErr, maxRef)
					}
				}
			}
		}
	}
}

func roundUp(n, m int) int { return (n + m - 1) / m * m }

// TestGemm2WideSlice: a thin column slice of a wide matrix (the head-loss chunks) goes through the compact 2-D conversion.
func TestGemm2WideSlice(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(5))
	const m, k, n, wide, off = 70, 72, 90, 4096, 136
	A := tensor.New(m, wide)
	B := tensor.New(n, k)
	for i := range A.Data {
		A.Data[i] = float32(rng.NormFloat64())
	}
	for i := range B.Data {
		B.Data[i] = float32(rng.NormFloat64())
	}
	C := s.Zeros(m, n)
	if err := s.Gemm(ops.GemmArgs{A: A, AOff: off, LDA: wide, B: B, LDB: k, C: C, LDC: n, M: m, N: n, K: k, TransB: true, Batch: 1}); err != nil {
		t.Fatal(err)
	}
	got := C.Host()
	var maxErr float64
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var acc float64
			for l := 0; l < k; l++ {
				acc += bf16r(A.Data[i*wide+off+l]) * bf16r(B.Data[j*k+l])
			}
			maxErr = math.Max(maxErr, math.Abs(float64(got[i*n+j])-acc))
		}
	}
	if maxErr > 1e-3 {
		t.Errorf("max error %g", maxErr)
	}
}
