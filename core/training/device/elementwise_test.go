package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// TestElementwiseVectorPaths: the float4 paths (n % 4 == 0, aligned) and the scalar fallback of the elementwise kernels agree with a host
// evaluation for lengths on both sides of the vector condition.
func TestElementwiseVectorPaths(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(2))
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for _, n := range []int{1, 3, 4, 7, 64, 1023, 1024, 1025, 100003, 262144} {
		mkT := func() *tensor.T {
			x := tensor.New(n)
			for i := range x.Data {
				x.Data[i] = float32(rng.NormFloat64())
			}
			x.Transient = true
			return x
		}
		a, b, dy := mkT(), mkT(), mkT()
		run := func(kernel string, outs int, args ...any) []*tensor.T {
			o := make([]*tensor.T, outs)
			for i := range o {
				o[i] = s.Alloc(n)
			}
			// kernel signature: tensors first (inputs, then outputs), then n, then the scalar arguments
			full := make([]any, 0, len(args)+outs+1)
			for _, x := range args {
				if tt, ok := x.(*tensor.T); ok {
					full = append(full, tt)
				}
			}
			for _, x := range o {
				full = append(full, x)
			}
			full = append(full, int32(n))
			for _, x := range args {
				if _, ok := x.(*tensor.T); !ok {
					full = append(full, x)
				}
			}
			if err := s.Launch(kernel, [3]int{s.Grid1D(n), 1, 1}, [3]int{256, 1, 1}, full...); err != nil {
				t.Fatal(err)
			}
			return o
		}
		check := func(name string, got *tensor.T, want func(i int) float64) {
			h := got.Host()
			for i := range h {
				w := want(i)
				if math.Abs(float64(h[i])-w) > 2e-5*(1+math.Abs(w)) {
					t.Fatalf("%s n=%d i=%d: got %v want %v", name, n, i, h[i], w)
				}
			}
		}
		x, y, g := a.Host(), b.Host(), dy.Host()
		check("add", run("add_kernel", 1, a, b)[0], func(i int) float64 { return float64(x[i]) + float64(y[i]) })
		check("mul", run("mul_fwd_kernel", 1, a, b)[0], func(i int) float64 { return float64(x[i]) * float64(y[i]) })
		check("tscale", run("scale_kernel", 1, a, float32(0.5))[0], func(i int) float64 { return float64(x[i]) * 0.5 })
		check("act silu", run("activation_fwd_kernel", 1, a, int32(0))[0], func(i int) float64 { return float64(x[i]) * sig(float64(x[i])) })
		check("glu silu", run("glu_fwd_kernel", 1, a, b, int32(0))[0], func(i int) float64 { return float64(x[i]) * sig(float64(x[i])) * float64(y[i]) })
		mb := run("mul_bwd_kernel", 2, a, b, dy)
		check("mul_bwd da", mb[0], func(i int) float64 { return float64(g[i]) * float64(y[i]) })
		check("mul_bwd db", mb[1], func(i int) float64 { return float64(g[i]) * float64(x[i]) })
		gb := run("glu_bwd_kernel", 2, a, b, dy, int32(0))
		check("glu_bwd dup", gb[1], func(i int) float64 { return float64(g[i]) * float64(x[i]) * sig(float64(x[i])) })
		check("glu_bwd dgate", gb[0], func(i int) float64 {
			sg := sig(float64(x[i]))
			return float64(g[i]) * float64(y[i]) * sg * (1 + float64(x[i])*(1-sg))
		})
		// in place: add_scaled (unit and scaled), fill
		c := mkT()
		c0 := append([]float32(nil), c.Host()...)
		if err := s.Launch("add_scaled_kernel", [3]int{s.Grid1D(n), 1, 1}, [3]int{256, 1, 1}, c, a, c, int32(n), float32(1)); err != nil {
			t.Fatal(err)
		}
		s.MarkWritten(c)
		check("add_scaled unit", c, func(i int) float64 { return float64(c0[i]) + float64(x[i]) })
		if err := s.Launch("add_scaled_kernel", [3]int{s.Grid1D(n), 1, 1}, [3]int{256, 1, 1}, c, b, c, int32(n), float32(-1.5)); err != nil {
			t.Fatal(err)
		}
		s.MarkWritten(c)
		check("axpy", c, func(i int) float64 { return float64(c0[i]) + float64(x[i]) - 1.5*float64(y[i]) })
		if err := s.Launch("fill_kernel", [3]int{s.Grid1D(n), 1, 1}, [3]int{256, 1, 1}, c, int32(n), float32(3.25)); err != nil {
			t.Fatal(err)
		}
		s.MarkWritten(c)
		check("fill", c, func(i int) float64 { return 3.25 })
	}
}
