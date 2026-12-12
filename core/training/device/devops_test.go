package device_test

import (
	"fmt"
	"math/rand"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// opCase is one op configuration. mk must build identical ops on every call (each
// run needs its own parameter gradients).
type opCase struct {
	name string
	mk   func() ops.Op
	in   func(rng *rand.Rand) []*tensor.T
	tol  float64
}

func param(rng *rand.Rand, name string, std float64, shape ...int) *ops.Param {
	return &ops.Param{Name: name, W: gradcheck.Randn(rng, std, shape...), Trainable: true}
}

func cloneAll(in []*tensor.T) []*tensor.T {
	out := make([]*tensor.T, len(in))
	for i, t := range in {
		out[i] = t.Clone()
		out[i].IDs = t.IDs
		out[i].Transient = true // the test frees their device copies
	}
	return out
}

// runBoth executes the op on the host and on the device and compares everything.
func runBoth(t *testing.T, s *device.Session, c opCase) {
	t.Helper()
	tol := c.tol
	if tol == 0 {
		tol = 2e-4
	}
	rng := rand.New(rand.NewSource(11))
	in := c.in(rng)
	hostOp, devOp := c.mk(), c.mk()
	dop, ok := ops.AsDevOp(devOp)
	if !ok {
		t.Fatalf("%s has no device implementation", c.name)
	}
	need := make([]bool, len(in))
	for i, x := range in {
		need[i] = x.IDs == nil
	}

	// host reference
	hin := cloneAll(in)
	hout, hsaved := hostOp.Forward(hin)
	dy := gradcheck.Randn(rng, 1, hout.Shape...)
	hgrads := hostOp.Backward(&ops.BackCtx{In: hin, Out: hout, Saved: hsaved, NeedIn: need}, dy.Clone())

	// device
	base := s.LiveBuffers()
	din := cloneAll(in)
	dyd := dy.Clone()
	dyd.Transient = true
	dout, dsaved := dop.ForwardDev(s, din)
	if e := torchtest.RelRMS(dout.Host(), hout.Data); e > tol {
		t.Errorf("%s forward: rel-RMS %.2e > %.0e", c.name, e, tol)
	}
	dgrads := dop.BackwardDev(s, &ops.BackCtx{In: din, Out: dout, Saved: dsaved, NeedIn: need}, dyd)
	for i := range hgrads {
		switch {
		case hgrads[i] == nil && (i >= len(dgrads) || dgrads[i] == nil):
		case hgrads[i] == nil || i >= len(dgrads) || dgrads[i] == nil:
			t.Errorf("%s: gradient %d present on one side only", c.name, i)
		default:
			if e := torchtest.RelRMS(dgrads[i].Host(), hgrads[i].Data); e > tol {
				t.Errorf("%s: d(input %d) rel-RMS %.2e > %.0e", c.name, i, e, tol)
			}
		}
	}
	hp, dp := hostOp.Params(), devOp.Params()
	for i := range hp {
		if !hp[i].Trainable || hp[i].G == nil {
			continue
		}
		if dp[i].G == nil {
			t.Errorf("%s: parameter %s got no device gradient", c.name, hp[i].Name)
			continue
		}
		if e := torchtest.RelRMS(dp[i].G.Host(), hp[i].G.Data); e > tol {
			t.Errorf("%s: d(param %s) rel-RMS %.2e > %.0e", c.name, hp[i].Name, e, tol)
		}
	}

	// leak check: free everything the run produced, plus the uploaded copies
	if rel, ok := dsaved.(ops.Releaser); ok {
		rel.Release()
	}
	seen := map[*tensor.T]bool{}
	free := func(x *tensor.T) {
		if x != nil && !seen[x] {
			seen[x] = true
			x.Free()
		}
	}
	free(dout)
	free(dyd)
	for _, g := range dgrads {
		free(g)
	}
	for _, x := range din {
		free(x)
	}
	if r, ok := devOp.(interface{ ReleaseDevice() }); ok {
		r.ReleaseDevice()
	}
	for _, p := range dp {
		for _, x := range []*tensor.T{p.W, p.G} {
			if x != nil {
				x.Transient = true
				free(x)
			}
		}
	}
	if live := s.LiveBuffers(); live != base {
		t.Errorf("%s: %d device buffers leaked", c.name, live-base)
	}
}

func rnd(std float64, shape ...int) func(*rand.Rand) *tensor.T {
	return func(rng *rand.Rand) *tensor.T { return gradcheck.Randn(rng, std, shape...) }
}

func ins(gen ...func(*rand.Rand) *tensor.T) func(*rand.Rand) []*tensor.T {
	return func(rng *rand.Rand) []*tensor.T {
		out := make([]*tensor.T, len(gen))
		for i, g := range gen {
			out[i] = g(rng)
		}
		return out
	}
}

func TestDevOpsPointwise(t *testing.T) {
	s := session(t)
	var cases []opCase
	for _, k := range []ops.ActKind{ops.ActSiLU, ops.ActGELU, ops.ActGELUTanh, ops.ActReLU, ops.ActSigmoid} {
		k := k
		cases = append(cases,
			opCase{"act_" + string(k), func() ops.Op { return &ops.Act{Fn: k} }, ins(rnd(2, 37, 129)), 0},
			opCase{"glu_" + string(k), func() ops.Op { return &ops.GLU{Act: k} }, ins(rnd(2, 37, 129), rnd(1, 37, 129)), 0})
	}
	cases = append(cases,
		opCase{"softcap", func() ops.Op { return &ops.Softcap{Cap: 30} }, ins(rnd(20, 5, 1000)), 0},
		opCase{"mul", func() ops.Op { return &ops.Mul{} }, ins(rnd(1, 9, 257), rnd(1, 9, 257)), 0},
		opCase{"scale", func() ops.Op { return &ops.Scale{Factor: 0.37} }, ins(rnd(1, 9, 257)), 0},
		opCase{"add3", func() ops.Op { return &ops.Add{} }, ins(rnd(1, 9, 257), rnd(1, 9, 257), rnd(1, 9, 257)), 0},
		opCase{"slice_cols", func() ops.Op { return &ops.SliceCols{Start: 100, Len: 300} }, ins(rnd(1, 11, 640)), 0},
		opCase{"head_slice_q", func() ops.Op { return &ops.HeadSlice{NHeads: 24, Stride: 512, Offset: 0, Len: 256} }, ins(rnd(1, 7, 24*512)), 0},
		opCase{"head_slice_gate", func() ops.Op { return &ops.HeadSlice{NHeads: 24, Stride: 512, Offset: 256, Len: 256} }, ins(rnd(1, 7, 24*512)), 0},
	)
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runBoth(t, s, c) })
	}
}

func TestDevOpsNorms(t *testing.T) {
	s := session(t)
	mkW := func(n int, std float64, off float64) func() *ops.Param {
		return func() *ops.Param {
			p := param(rand.New(rand.NewSource(5)), "w", std, n)
			for i := range p.W.Data {
				p.W.Data[i] += float32(off)
			}
			return p
		}
	}
	cases := []opCase{
		{"rmsnorm_hidden", func() ops.Op { return &ops.RMSNorm{Dim: 2560, Eps: 1e-6, Weight: mkW(2560, 0.3, 1)()} }, ins(rnd(1, 9, 2560)), 0},
		{"rmsnorm_gemma_offset", func() ops.Op { return &ops.RMSNorm{Dim: 640, Eps: 1e-6, Weight: mkW(640, 0.3, 0)(), Offset: 1} }, ins(rnd(1, 9, 640)), 0},
		{"rmsnorm_per_head", func() ops.Op { return &ops.RMSNorm{Dim: 256, Eps: 1e-6, Weight: mkW(256, 0.3, 1)()} }, ins(rnd(1, 11, 24*256)), 0},
		{"rmsnorm_unscaled", func() ops.Op { return &ops.RMSNorm{Dim: 512, Eps: 1e-6} }, ins(rnd(1, 7, 4*512)), 0},
		{"rmsnorm_frozen_weight", func() ops.Op {
			p := mkW(384, 0.3, 1)()
			p.Trainable = false
			return &ops.RMSNorm{Dim: 384, Eps: 1e-6, Weight: p}
		}, ins(rnd(1, 7, 384)), 0},
		{"l2norm", func() ops.Op { return &ops.L2Norm{Dim: 128, Eps: 1e-6} }, ins(rnd(1, 13, 16*128)), 0},
		{"gated_rmsnorm", func() ops.Op { return &ops.GatedRMSNorm{D: 128, Eps: 1e-6, Weight: mkW(128, 0.3, 1)()} }, ins(rnd(1, 9, 6*128), rnd(2, 9, 6*128)), 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runBoth(t, s, c) })
	}
}

func TestDevOpsRopeAndHadamard(t *testing.T) {
	s := session(t)
	signs := func(n int) []float32 {
		rng := rand.New(rand.NewSource(3))
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(1 - 2*rng.Intn(2))
		}
		return v
	}
	cases := []opCase{
		{"rope_neox", func() ops.Op { return &ops.RoPE{NHeads: 8, HeadDim: 256, Theta: 1e6, Style: ops.RoPENeoX} }, ins(rnd(1, 70, 8*256)), 1e-4},
		{"rope_interleaved", func() ops.Op { return &ops.RoPE{NHeads: 4, HeadDim: 64, Theta: 10000, Style: ops.RoPEInterleaved} }, ins(rnd(1, 70, 4*64)), 1e-4},
		{"rope_partial_qwen35", func() ops.Op {
			return &ops.RoPE{NHeads: 24, HeadDim: 256, RotaryDim: 64, Theta: 1e7, Style: ops.RoPENeoX}
		}, ins(rnd(1, 130, 24*256)), 1e-4},
		{"rope_pos_offset", func() ops.Op { return &ops.RoPE{NHeads: 2, HeadDim: 32, Theta: 10000, PosOffset: 100} }, ins(rnd(1, 9, 64)), 1e-4},
		{"hadamard_before", func() ops.Op { return &ops.Hadamard{Block: 1024, Mode: ops.HadamardSignsBefore, Signs: signs(5120)} }, ins(rnd(1, 5, 5120)), 1e-4},
		{"hadamard_after", func() ops.Op { return &ops.Hadamard{Block: 1024, Mode: ops.HadamardSignsAfter, Signs: signs(5120)} }, ins(rnd(1, 5, 5120)), 1e-4},
		{"hadamard_both_small", func() ops.Op { return &ops.Hadamard{Block: 16, Mode: 3, Signs: signs(64)} }, ins(rnd(1, 4, 64)), 1e-4},
		// the Bonsai ssm_out geometry: 128 * 16 * 3 = 6144
		{"hadamard_grouped_v", func() ops.Op {
			return &ops.Hadamard{Block: 1024, Mode: ops.HadamardSignsBefore, Signs: signs(6144), Perm: 128 | 16<<12 | 3<<22}
		}, ins(rnd(1, 5, 6144)), 1e-4},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runBoth(t, s, c) })
	}
}

func TestDevOpsAttention(t *testing.T) {
	s := session(t)
	att := func(nh, nkv, hd, window int, cap, scale float32, bidir bool) func() ops.Op {
		return func() ops.Op {
			return &ops.Attention{NHeads: nh, NKV: nkv, HeadDim: hd, Window: window, Softcap: cap, Scale: scale, Bidirectional: bidir}
		}
	}
	gen := func(T, nh, nkv, hd int) func(*rand.Rand) []*tensor.T {
		return ins(rnd(1, T, nh*hd), rnd(1, T, nkv*hd), rnd(1, T, nkv*hd))
	}
	cases := []opCase{
		{"mha_small", att(2, 2, 64, 0, 0, 0, false), gen(40, 2, 2, 64), attentionTol},
		{"qwen35_gqa_24x4_hd256", att(24, 4, 256, 0, 0, 0, false), gen(100, 24, 4, 256), attentionTol},
		{"gemma_global_8x2_hd512", att(8, 2, 512, 0, 0, 1, false), gen(70, 8, 2, 512), attentionTol},
		{"gemma_local_window", att(8, 2, 256, 32, 0, 1, false), gen(150, 8, 2, 256), attentionTol},
		{"softcap", att(4, 2, 128, 0, 20, 0, false), gen(64, 4, 2, 128), attentionTol},
		{"bidirectional", att(4, 1, 64, 0, 0, 0, true), gen(33, 4, 1, 64), attentionTol},
		{"long_seq_512", att(4, 2, 128, 0, 0, 0, false), gen(512, 4, 2, 128), attentionTol},
		{"long_seq_3000_no_limit", att(2, 1, 64, 0, 0, 0, false), gen(3000, 2, 1, 64), attentionTol},
		{"long_seq_2600_window", att(4, 2, 128, 700, 0, 1, false), gen(2600, 4, 2, 128), attentionTol},
		{"long_seq_2200_softcap_bidir", att(2, 2, 64, 0, 20, 0, true), gen(2200, 2, 2, 64), attentionTol},
		{"sink_gqa", sinkAtt(4, 2, 64, 0), gen(90, 4, 2, 64), attentionTol},
		{"segments_gqa", sinkAtt(4, 2, 64, 0), genSeg(90, 4, 2, 64, []int32{0, 31, 60}), attentionTol},
		{"segments_window", sinkAtt(8, 2, 128, 33), genSeg(300, 8, 2, 128, []int32{0, 120, 250}), attentionTol},
		{"sink_window_flint_shape", sinkAtt(8, 2, 128, 33), gen(300, 8, 2, 128), attentionTol},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runBoth(t, s, c) })
	}
}

func TestDevOpsDeltaNet(t *testing.T) {
	s := session(t)
	delta := func(nv, nk, d, every int) func() ops.Op {
		return func() ops.Op {
			rng := rand.New(rand.NewSource(8))
			a, dt := tensor.New(nv), tensor.New(nv)
			for i := range a.Data {
				a.Data[i] = float32(-2 + 1.9*rng.Float64())
				dt.Data[i] = float32(-1 + 2*rng.Float64())
			}
			return &ops.GatedDeltaRule{NV: nv, NK: nk, D: d, CheckpointEvery: every,
				A: &ops.Param{Name: "A", W: a, Trainable: true}, DtBias: &ops.Param{Name: "dt", W: dt, Trainable: true}}
		}
	}
	gen := func(T, nv, nk, d int) func(*rand.Rand) []*tensor.T {
		return func(rng *rand.Rand) []*tensor.T {
			return []*tensor.T{
				gradcheck.Randn(rng, 0.5, T, nk*d), gradcheck.Randn(rng, 0.5, T, nk*d), gradcheck.Randn(rng, 1, T, nv*d),
				gradcheck.Randn(rng, 1, T, nv), gradcheck.Randn(rng, 1, T, nv)}
		}
	}
	cases := []opCase{
		{"d64_single_chunk", delta(4, 2, 64, 16), gen(10, 4, 2, 64), 5e-4},
		{"d128_chunked", delta(6, 2, 128, 8), gen(37, 6, 2, 128), 5e-4},
		{"d128_qwen35_ratio3", delta(48, 16, 128, 16), gen(40, 48, 16, 128), 5e-4},
		{"conv_k4_silu", func() ops.Op {
			return &ops.CausalConv1D{C: 1024, K: 4, Weight: param(rand.New(rand.NewSource(2)), "w", 0.5, 1024*4), Act: ops.ActSiLU}
		}, ins(rnd(1, 50, 1024)), 2e-4},
		{"conv_plain_k3", func() ops.Op {
			return &ops.CausalConv1D{C: 96, K: 3, Weight: param(rand.New(rand.NewSource(2)), "w", 0.5, 96*3)}
		}, ins(rnd(1, 20, 96)), 2e-4},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runBoth(t, s, c) })
	}
}

var _ = fmt.Sprint

// TestDevAttentionScaling logs how forward+backward time grows with sequence length
// (Gemma-like 8/2 heads, head dim 256). It asserts nothing about speed.
func TestDevAttentionScaling(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(3))
	op := &ops.Attention{NHeads: 8, NKV: 2, HeadDim: 256, Scale: 1}
	for _, T := range []int{1024, 2048, 4096, 8192} {
		q, k, v := gradcheck.Randn(rng, 1, T, 8*256), gradcheck.Randn(rng, 1, T, 2*256), gradcheck.Randn(rng, 1, T, 2*256)
		dy := gradcheck.Randn(rng, 1, T, 8*256)
		in := []*tensor.T{q, k, v}
		o, saved := op.ForwardDev(s, in) // warm the pool and caches
		_ = s.Sync()
		o.Free()
		saved.(ops.Releaser).Release()
		t0 := time.Now()
		out, sv := op.ForwardDev(s, in)
		_ = s.Sync()
		fwd := time.Since(t0)
		t1 := time.Now()
		g := op.BackwardDev(s, &ops.BackCtx{In: in, Out: out, Saved: sv, NeedIn: []bool{true, true, true}}, dy)
		_ = s.Sync()
		bwd := time.Since(t1)
		t.Logf("T=%5d  forward %v  backward %v", T, fwd.Round(time.Millisecond), bwd.Round(time.Millisecond))
		out.Free()
		sv.(ops.Releaser).Release()
		for _, x := range g {
			x.Free()
		}
	}
}

// sinkAtt builds attention with one learned sink logit per query head (Recursive Flint).
func sinkAtt(nh, nkv, hd, window int) func() ops.Op {
	return func() ops.Op {
		rng := rand.New(rand.NewSource(77))
		sinks := make([]float32, nh)
		for i := range sinks {
			sinks[i] = float32(rng.NormFloat64())
		}
		return &ops.Attention{NHeads: nh, NKV: nkv, HeadDim: hd, Window: window, Sinks: sinks}
	}
}

// genSeg is gen plus a packed-batch segment input (segment starts as given, per row).
func genSeg(T, nh, nkv, hd int, starts []int32) func(*rand.Rand) []*tensor.T {
	return func(rng *rand.Rand) []*tensor.T {
		seg := make([]int32, T)
		cur := int32(0)
		for i := 0; i < T; i++ {
			for _, s := range starts {
				if int32(i) >= s {
					cur = s
				}
			}
			seg[i] = cur
		}
		return []*tensor.T{gradcheck.Randn(rng, 1, T, nh*hd), gradcheck.Randn(rng, 1, T, nkv*hd), gradcheck.Randn(rng, 1, T, nkv*hd), tensor.Ids(seg)}
	}
}

func att0(nh, nkv, hd int, cap float32) func() ops.Op {
	return func() ops.Op { return &ops.Attention{NHeads: nh, NKV: nkv, HeadDim: hd, Softcap: cap} }
}
