package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

func negParam(rng *rand.Rand, name string, n int, lo, hi float64) *ops.Param {
	t := tensor.New(n)
	for i := range t.Data {
		t.Data[i] = float32(lo + rng.Float64()*(hi-lo))
	}
	return &ops.Param{Name: name, W: t, Trainable: true}
}

func deltaOp(rng *rand.Rand, nv, nk, d, every int) *ops.GatedDeltaRule {
	return &ops.GatedDeltaRule{
		NV: nv, NK: nk, D: d, CheckpointEvery: every,
		A:      negParam(rng, "A", nv, -2, -0.1),
		DtBias: negParam(rng, "dt", nv, -1, 1),
	}
}

func deltaInputs(rng *rand.Rand, T, nv, nk, d int) []*tensor.T {
	return []*tensor.T{
		gradcheck.Randn(rng, 0.5, T, nk*d),
		gradcheck.Randn(rng, 0.5, T, nk*d),
		gradcheck.Randn(rng, 1, T, nv*d),
		gradcheck.Randn(rng, 1, T, nv),
		gradcheck.Randn(rng, 1, T, nv),
	}
}

func TestGatedDeltaRuleGradients(t *testing.T) {
	for _, c := range []struct {
		name         string
		T, nv, nk, d int
		every        int
	}{
		{"single_chunk", 5, 2, 1, 4, 16},
		{"chunked_remainder", 7, 4, 2, 5, 3},
		{"tiled_heads", 6, 6, 3, 4, 2},
		{"every_step", 4, 2, 2, 4, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(21))
			op := deltaOp(rng, c.nv, c.nk, c.d, c.every)
			gradcheck.Op(t, c.name, op, deltaInputs(rng, c.T, c.nv, c.nk, c.d), gradcheck.Options{MaxElems: 16, Eps: 2e-3, RTol: 3e-2, ATol: 3e-3})
		})
	}
}

// The backward pass must not depend on where the state checkpoints sit.
func TestGatedDeltaRuleCheckpointSpacingIsIrrelevant(t *testing.T) {
	const T, nv, nk, d = 11, 4, 2, 6
	rng := rand.New(rand.NewSource(22))
	in := deltaInputs(rng, T, nv, nk, d)
	dy := gradcheck.Randn(rng, 1, T, nv*d)
	run := func(every int) ([]*tensor.T, []float32) {
		op := deltaOp(rand.New(rand.NewSource(5)), nv, nk, d, every)
		out, saved := op.Forward(in)
		g := op.Backward(&ops.BackCtx{In: in, Out: out, Saved: saved, NeedIn: []bool{true, true, true, true, true}}, dy)
		return g, out.Data
	}
	g1, o1 := run(1)
	for _, every := range []int{2, 4, 5, 100} {
		g2, o2 := run(every)
		if e := torchtest.RelRMS(o2, o1); e > 1e-6 {
			t.Fatalf("every=%d: forward differs %.2e", every, e)
		}
		for i := range g1 {
			if e := torchtest.RelRMS(g2[i].Data, g1[i].Data); e > 1e-5 {
				t.Fatalf("every=%d: gradient %d differs %.2e", every, i, e)
			}
		}
	}
}

func TestQwen35SmallOpsGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	t.Run("gated_rmsnorm", func(t *testing.T) {
		n := &ops.GatedRMSNorm{D: 6, Eps: 1e-6, Weight: negParam(rng, "w", 6, 0.5, 1.5)}
		gradcheck.Op(t, "gated_rmsnorm", n, []*tensor.T{gradcheck.Randn(rng, 1, 5, 18), gradcheck.Randn(rng, 1, 5, 18)}, gradcheck.Options{})
	})
	t.Run("l2norm", func(t *testing.T) {
		gradcheck.Op(t, "l2norm", &ops.L2Norm{Dim: 6, Eps: 1e-6}, []*tensor.T{gradcheck.Randn(rng, 1, 5, 12)}, gradcheck.Options{})
	})
	t.Run("causal_conv1d_silu", func(t *testing.T) {
		c := &ops.CausalConv1D{C: 7, K: 4, Weight: negParam(rng, "w", 28, -1, 1), Act: ops.ActSiLU}
		gradcheck.Op(t, "conv", c, []*tensor.T{gradcheck.Randn(rng, 1, 9, 7)}, gradcheck.Options{})
	})
	t.Run("causal_conv1d_plain_k1", func(t *testing.T) {
		c := &ops.CausalConv1D{C: 5, K: 1, Weight: negParam(rng, "w", 5, -1, 1)}
		gradcheck.Op(t, "conv", c, []*tensor.T{gradcheck.Randn(rng, 1, 4, 5)}, gradcheck.Options{})
	})
	t.Run("head_slice", func(t *testing.T) {
		for _, off := range []int{0, 4} {
			gradcheck.Op(t, "head_slice", &ops.HeadSlice{NHeads: 3, Stride: 8, Offset: off, Len: 4}, []*tensor.T{gradcheck.Randn(rng, 1, 4, 24)}, gradcheck.Options{})
		}
	})
	t.Run("sigmoid", func(t *testing.T) {
		gradcheck.Op(t, "sigmoid", &ops.Act{Fn: ops.ActSigmoid}, []*tensor.T{gradcheck.Randn(rng, 2, 4, 6)}, gradcheck.Options{})
	})
}

func hadamardSigns(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = 1
		if rng.Intn(2) == 0 {
			s[i] = -1
		}
	}
	return s
}

func TestHadamardGradientsAndOrthogonality(t *testing.T) {
	rng := rand.New(rand.NewSource(24))
	const w = 32
	signs := hadamardSigns(rng, w)
	for _, c := range []struct {
		name string
		op   *ops.Hadamard
	}{
		{"before", &ops.Hadamard{Block: 8, Mode: ops.HadamardSignsBefore, Signs: signs}},
		{"after", &ops.Hadamard{Block: 8, Mode: ops.HadamardSignsAfter, Signs: signs}},
		{"both", &ops.Hadamard{Block: 16, Mode: 3, Signs: signs}},
		{"plain", &ops.Hadamard{Block: 4}},
		// hd=2, nk=2, rep=2 over width 32: a gather permutation of the 16 column pairs
		// the permutation is a bijection only when width == hd*nk*rep (Bonsai: 128*16*3 = 6144)
		{"grouped_perm", &ops.Hadamard{Block: 8, Mode: ops.HadamardSignsBefore, Signs: signs[:24], Perm: 2 | 4<<12 | 3<<22}},
	} {
		t.Run(c.name, func(t *testing.T) {
			width := w
			if len(c.op.Signs) > 0 && len(c.op.Signs) < w {
				width = len(c.op.Signs)
			}
			x := gradcheck.Randn(rng, 1, 3, width)
			gradcheck.Op(t, c.name, c.op, []*tensor.T{x}, gradcheck.Options{})
			// orthogonal: the norm of every row is preserved
			y, _ := c.op.Forward([]*tensor.T{x})
			var nx, ny float64
			for i := range x.Data {
				nx += float64(x.Data[i]) * float64(x.Data[i])
				ny += float64(y.Data[i]) * float64(y.Data[i])
			}
			if d := (nx - ny) / nx; d > 1e-5 || d < -1e-5 {
				t.Fatalf("not norm preserving: %v vs %v", nx, ny)
			}
		})
	}
}

// TestHadamardRoundTrip: rotating back with the inverse mode recovers the input,
// which is how the token embedding of a folded checkpoint is undone.
func TestHadamardRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(25))
	const w = 64
	signs := hadamardSigns(rng, w)
	x := gradcheck.Randn(rng, 1, 2, w)
	fwd := &ops.Hadamard{Block: 16, Mode: ops.HadamardSignsBefore, Signs: signs}
	back := &ops.Hadamard{Block: 16, Mode: ops.HadamardSignsAfter, Signs: signs}
	y, _ := fwd.Forward([]*tensor.T{x})
	z, _ := back.Forward([]*tensor.T{y})
	if e := torchtest.RelRMS(z.Data, x.Data); e > 1e-6 {
		t.Fatalf("round trip error %.2e", e)
	}
}
