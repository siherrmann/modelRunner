package ops_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

func param(rng *rand.Rand, name string, std float64, shape ...int) *ops.Param {
	return &ops.Param{Name: name, W: gradcheck.Randn(rng, std, shape...), Trainable: true}
}

func TestLinearGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	x := gradcheck.Randn(rng, 1, 5, 7)

	t.Run("dense frozen+bias", func(t *testing.T) {
		w := param(rng, "w", 0.5, 6, 7)
		w.Trainable = false
		l := &ops.Linear{Name: "l", W: ops.NewDense(w), Bias: param(rng, "b", 0.5, 6)}
		gradcheck.Op(t, "linear", l, []*tensor.T{x}, gradcheck.Options{})
	})
	t.Run("dense trainable", func(t *testing.T) {
		l := &ops.Linear{Name: "l", W: ops.NewDense(param(rng, "w", 0.5, 6, 7))}
		gradcheck.Op(t, "linear-full", l, []*tensor.T{x}, gradcheck.Options{})
	})
	t.Run("lora", func(t *testing.T) {
		w := param(rng, "w", 0.5, 6, 7)
		w.Trainable = false
		l := &ops.Linear{Name: "l", W: ops.NewDense(w), LoRA: &ops.LoRA{
			A:       param(rng, "a", 0.5, 3, 7),
			B:       param(rng, "b", 0.5, 6, 3), // non-zero B so dA is exercised
			Scale:   2,
			Enabled: true,
		}}
		gradcheck.Op(t, "linear-lora", l, []*tensor.T{x}, gradcheck.Options{})
	})
}

func TestLoRAZeroBIsNoOp(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	w := param(rng, "w", 0.5, 6, 7)
	base := &ops.Linear{Name: "l", W: ops.NewDense(w)}
	lo := &ops.Linear{Name: "l", W: ops.NewDense(w), LoRA: &ops.LoRA{
		A: param(rng, "a", 0.5, 3, 7), B: &ops.Param{Name: "b", W: tensor.New(6, 3), Trainable: true}, Scale: 2, Enabled: true,
	}}
	x := gradcheck.Randn(rng, 1, 4, 7)
	a, _ := base.Forward([]*tensor.T{x})
	b, _ := lo.Forward([]*tensor.T{x})
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("fresh adapter changed the output at %d: %v vs %v", i, a.Data[i], b.Data[i])
		}
	}
}

func TestRMSNormGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	x := gradcheck.Randn(rng, 1, 4, 8)
	for _, tc := range []struct {
		name string
		n    *ops.RMSNorm
	}{
		{"scaled", &ops.RMSNorm{Dim: 8, Eps: 1e-5, Weight: param(rng, "w", 1, 8)}},
		{"gemma offset", &ops.RMSNorm{Dim: 8, Eps: 1e-6, Weight: param(rng, "w", 0.3, 8), Offset: 1}},
		{"unscaled", &ops.RMSNorm{Dim: 8, Eps: 1e-6}},
		{"per-head groups", &ops.RMSNorm{Dim: 4, Eps: 1e-6, Weight: param(rng, "w", 1, 4)}},
	} {
		t.Run(tc.name, func(t *testing.T) { gradcheck.Op(t, tc.name, tc.n, []*tensor.T{x}, gradcheck.Options{}) })
	}
}

func TestLayerNormGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	x := gradcheck.Randn(rng, 1, 4, 8)
	n := &ops.LayerNorm{Dim: 8, Eps: 1e-5, Weight: param(rng, "w", 1, 8), Bias: param(rng, "b", 1, 8)}
	gradcheck.Op(t, "layernorm", n, []*tensor.T{x}, gradcheck.Options{})
}

func TestRoPEGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	x := gradcheck.Randn(rng, 1, 6, 2*8)
	for _, tc := range []struct {
		name string
		r    *ops.RoPE
	}{
		{"neox", &ops.RoPE{NHeads: 2, HeadDim: 8, Theta: 10000, Style: ops.RoPENeoX}},
		{"interleaved", &ops.RoPE{NHeads: 2, HeadDim: 8, Theta: 10000, Style: ops.RoPEInterleaved}},
		{"partial rotary", &ops.RoPE{NHeads: 2, HeadDim: 8, RotaryDim: 4, Theta: 10000, Style: ops.RoPENeoX}},
	} {
		t.Run(tc.name, func(t *testing.T) { gradcheck.Op(t, tc.name, tc.r, []*tensor.T{x}, gradcheck.Options{}) })
	}
}

// TestRoPEIsRotation: position 0 is the identity and the rotation preserves norm.
func TestRoPEIsRotation(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	x := gradcheck.Randn(rng, 1, 3, 8)
	r := &ops.RoPE{NHeads: 1, HeadDim: 8, Theta: 10000}
	y, _ := r.Forward([]*tensor.T{x})
	for j := 0; j < 8; j++ {
		if y.Data[j] != x.Data[j] {
			t.Fatalf("position 0 must be unchanged, elem %d: %v vs %v", j, y.Data[j], x.Data[j])
		}
	}
	var nx, ny float64
	for j := 8; j < 16; j++ {
		nx += float64(x.Data[j] * x.Data[j])
		ny += float64(y.Data[j] * y.Data[j])
	}
	if d := nx - ny; d > 1e-4 || d < -1e-4 {
		t.Fatalf("rotation changed the norm: %v vs %v", nx, ny)
	}
}

func TestAttentionGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const T, hd = 6, 4
	for _, tc := range []struct {
		name        string
		nH, nKV     int
		window      int
		softcap     float32
		bidir       bool
		customScale float32
	}{
		{"mha", 2, 2, 0, 0, false, 0},
		{"gqa", 4, 2, 0, 0, false, 0},
		{"mqa window", 4, 1, 3, 0, false, 0},
		{"softcap", 2, 2, 0, 2, false, 0},
		{"bidirectional", 2, 1, 0, 0, true, 0},
		{"custom scale", 2, 2, 0, 0, false, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := gradcheck.Randn(rng, 1, T, tc.nH*hd)
			k := gradcheck.Randn(rng, 1, T, tc.nKV*hd)
			v := gradcheck.Randn(rng, 1, T, tc.nKV*hd)
			a := &ops.Attention{NHeads: tc.nH, NKV: tc.nKV, HeadDim: hd, Window: tc.window, Softcap: tc.softcap, Bidirectional: tc.bidir, Scale: tc.customScale}
			gradcheck.Op(t, tc.name, a, []*tensor.T{q, k, v}, gradcheck.Options{})
		})
	}
}

// TestAttentionCausal: changing a future key/value must not change an earlier output.
func TestAttentionCausal(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	const T, hd = 5, 4
	q, k, v := gradcheck.Randn(rng, 1, T, hd), gradcheck.Randn(rng, 1, T, hd), gradcheck.Randn(rng, 1, T, hd)
	a := &ops.Attention{NHeads: 1, NKV: 1, HeadDim: hd}
	before, _ := a.Forward([]*tensor.T{q, k, v})
	k.Data[(T-1)*hd] += 5
	v.Data[(T-1)*hd] += 5
	after, _ := a.Forward([]*tensor.T{q, k, v})
	for i := 0; i < (T-1)*hd; i++ {
		if before.Data[i] != after.Data[i] {
			t.Fatalf("future token leaked into position %d", i/hd)
		}
	}
}

func TestPointwiseGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	x := gradcheck.Randn(rng, 1, 3, 6)
	y := gradcheck.Randn(rng, 1, 3, 6)
	for _, k := range []ops.ActKind{ops.ActSiLU, ops.ActGELU, ops.ActGELUTanh} {
		t.Run("act "+string(k), func(t *testing.T) {
			gradcheck.Op(t, string(k), &ops.Act{Fn: k}, []*tensor.T{x}, gradcheck.Options{})
		})
		t.Run("glu "+string(k), func(t *testing.T) {
			gradcheck.Op(t, string(k), &ops.GLU{Act: k}, []*tensor.T{x, y}, gradcheck.Options{})
		})
	}
	t.Run("softcap", func(t *testing.T) {
		gradcheck.Op(t, "softcap", &ops.Softcap{Cap: 3}, []*tensor.T{x}, gradcheck.Options{})
	})
	t.Run("add", func(t *testing.T) { gradcheck.Op(t, "add", &ops.Add{}, []*tensor.T{x, y}, gradcheck.Options{}) })
	t.Run("scale", func(t *testing.T) {
		gradcheck.Op(t, "scale", &ops.Scale{Factor: 2.5}, []*tensor.T{x}, gradcheck.Options{})
	})
	t.Run("mul", func(t *testing.T) { gradcheck.Op(t, "mul", &ops.Mul{}, []*tensor.T{x, y}, gradcheck.Options{}) })
	t.Run("slicecols", func(t *testing.T) {
		gradcheck.Op(t, "slicecols", &ops.SliceCols{Start: 2, Len: 3}, []*tensor.T{x}, gradcheck.Options{})
	})
	t.Run("lastrow", func(t *testing.T) {
		gradcheck.Op(t, "lastrow", &ops.LastRow{Index: -1}, []*tensor.T{x}, gradcheck.Options{})
	})
}

func TestEmbeddingGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	e := &ops.Embedding{Table: ops.NewDense(param(rng, "emb", 1, 9, 5)), Scale: 2}
	ids := tensor.Ids([]int32{3, 1, 3, 8})
	gradcheck.Op(t, "embedding", e, []*tensor.T{ids}, gradcheck.Options{})
}

// headLossFD checks HeadLoss end to end, with and without softcap and with a
// masked row, against finite differences on the hidden state and (when
// trainable) the head weight.
func TestHeadLossGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	hidden := gradcheck.Randn(rng, 1, 5, 6)
	targets := &tensor.T{Shape: []int{5}, IDs: []int32{2, 0, 7, 3, 1}, Data: []float32{1, 0, 1, 2, 1}}
	for _, cap := range []float32{0, 4} {
		for _, trainHead := range []bool{false, true} {
			hp := param(rng, "head", 0.6, 8, 6)
			hp.Trainable = trainHead
			h := &ops.HeadLoss{W: ops.NewDense(hp), Softcap: cap, Chunk: 2}
			gradcheck.Op(t, "headloss", h, []*tensor.T{hidden, targets}, gradcheck.Options{})
		}
	}
}

// TestHeadLossMatchesNaive compares against an unfused softmax cross-entropy.
func TestHeadLossMatchesNaive(t *testing.T) {
	rng := rand.New(rand.NewSource(12))
	hidden := gradcheck.Randn(rng, 1, 4, 6)
	hp := param(rng, "head", 0.6, 8, 6)
	targets := &tensor.T{Shape: []int{4}, IDs: []int32{1, 2, 3, 4}, Data: []float32{1, 1, 1, 1}}
	h := &ops.HeadLoss{W: ops.NewDense(hp), Chunk: 3}
	out, _ := h.Forward([]*tensor.T{hidden, targets})

	lin := &ops.Linear{W: ops.NewDense(hp)}
	z, _ := lin.Forward([]*tensor.T{hidden})
	var want float64
	for i := 0; i < 4; i++ {
		row := z.Data[i*8 : (i+1)*8]
		var s float64
		for _, v := range row {
			s += exp(float64(v))
		}
		want += log(s) - float64(row[targets.IDs[i]])
	}
	if d := float64(out.Data[0]) - want; d > 1e-3 || d < -1e-3 {
		t.Fatalf("fused loss %v != naive %v", out.Data[0], want)
	}
	if h.LastWeight != 4 {
		t.Fatalf("LastWeight = %v, want 4", h.LastWeight)
	}
}

// TestAttentionSinkGradients checks the learned-sink softmax (a per-head logit in the denominator, no value) and its limits.
func TestAttentionSinkGradients(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	const T, hd, nH, nKV = 6, 4, 4, 2
	q := gradcheck.Randn(rng, 1, T, nH*hd)
	k := gradcheck.Randn(rng, 1, T, nKV*hd)
	v := gradcheck.Randn(rng, 1, T, nKV*hd)
	sinks := []float32{0.5, -1, 2, 0}
	for _, win := range []int{0, 3} {
		a := &ops.Attention{NHeads: nH, NKV: nKV, HeadDim: hd, Window: win, Sinks: sinks}
		gradcheck.Op(t, "sink", a, []*tensor.T{q, k, v}, gradcheck.Options{})
	}
	// a very negative sink is no sink
	plain, _ := (&ops.Attention{NHeads: nH, NKV: nKV, HeadDim: hd}).Forward([]*tensor.T{q, k, v})
	off, _ := (&ops.Attention{NHeads: nH, NKV: nKV, HeadDim: hd, Sinks: []float32{-1e9, -1e9, -1e9, -1e9}}).Forward([]*tensor.T{q, k, v})
	for i := range plain.Data {
		if d := plain.Data[i] - off.Data[i]; d > 1e-5 || d < -1e-5 {
			t.Fatalf("sink -1e9 differs from no sink at %d: %v vs %v", i, plain.Data[i], off.Data[i])
		}
	}
	// a huge sink takes all the mass: the output vanishes
	big, _ := (&ops.Attention{NHeads: nH, NKV: nKV, HeadDim: hd, Sinks: []float32{50, 50, 50, 50}}).Forward([]*tensor.T{q, k, v})
	for i := range big.Data {
		if big.Data[i] > 1e-6 || big.Data[i] < -1e-6 {
			t.Fatalf("huge sink left output %v at %d", big.Data[i], i)
		}
	}
}
