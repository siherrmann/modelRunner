package device_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// bf16 operands, fp32 accumulation: about 4e-3 relative error per product; the device tests that go
// through a product compare with the host at this tolerance.
const fastTol = 1.5e-2

func TestGemmMatchesHost(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(3))
	type shape struct{ m, n, k int }
	for _, sh := range []shape{{1, 1, 1}, {17, 33, 5}, {256, 64, 32}, {300, 130, 70}, {2091, 100, 513}} {
		for combo := 0; combo < 4; combo++ {
			ta, tb := combo&1 == 1, combo&2 == 2
			A := gradcheck.Randn(rng, 1, sh.m, sh.k)
			B := gradcheck.Randn(rng, 1, sh.k, sh.n)
			C := tensor.New(sh.m, sh.n)
			lda, ldb := sh.k, sh.n
			if ta {
				lda = sh.m
			}
			if tb {
				ldb = sh.k
			}
			a, b := A.Clone(), B.Clone() // stored in the layout the flags say
			if ta {
				a = tensor.New(sh.k, sh.m)
				for i := 0; i < sh.m; i++ {
					for p := 0; p < sh.k; p++ {
						a.Data[p*sh.m+i] = A.Data[i*sh.k+p]
					}
				}
			}
			if tb {
				b = tensor.New(sh.n, sh.k)
				for p := 0; p < sh.k; p++ {
					for j := 0; j < sh.n; j++ {
						b.Data[j*sh.k+p] = B.Data[p*sh.n+j]
					}
				}
			}
			want := make([]float32, sh.m*sh.n)
			for i := 0; i < sh.m; i++ {
				for p := 0; p < sh.k; p++ {
					av := A.Data[i*sh.k+p]
					for j := 0; j < sh.n; j++ {
						want[i*sh.n+j] += av * B.Data[p*sh.n+j]
					}
				}
			}
			for _, x := range []*tensor.T{a, b, C} {
				x.Transient = true
			}
			if err := s.Gemm(ops.GemmArgs{A: a, B: b, C: C, M: sh.m, N: sh.n, K: sh.k, LDA: lda, LDB: ldb, LDC: sh.n, TransA: ta, TransB: tb, Batch: 1, BDiv: 1}); err != nil {
				t.Fatal(err)
			}
			if e := torchtest.RelRMS(C.Host(), want); e > fastTol {
				t.Errorf("%dx%dx%d transA=%v transB=%v: rel-RMS %.2e", sh.m, sh.n, sh.k, ta, tb, e)
			}
			for _, x := range []*tensor.T{a, b, C} {
				x.Free()
			}
		}
	}
}
