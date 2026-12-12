package arch_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

func tiny(name string) arch.Spec {
	return arch.Spec{
		Name: name, Vocab: 11, Hidden: 8, Layers: 3,
		NHeads: 2, NKV: 1, HeadDim: 4, FFN: 12, Eps: 1e-5,
		Norm: arch.NormRMS, Gated: true, Act: ops.ActSiLU, RopeTheta: 10000,
	}
}

// families covers the flag combinations the real presets use.
func families() map[string]arch.Spec {
	llama := tiny("llama")
	llama.RopeStyle = ops.RoPEInterleaved

	qwen2 := tiny("qwen2")
	qwen2.QKVBias = true

	qwen3 := tiny("qwen3")
	qwen3.QKNorm = true

	gemma2 := tiny("gemma2")
	gemma2.Norm = arch.NormRMSGemma
	gemma2.Act = ops.ActGELUTanh
	gemma2.PostAttnNorm, gemma2.PostFFNNorm = true, true
	gemma2.AttnSoftcap, gemma2.FinalSoftcap = 6, 8
	gemma2.EmbedScale = arch.Sqrt32(gemma2.Hidden)
	gemma2.TiedHead = true
	gemma2.PerLayer = []arch.LayerSpec{{Window: 3}, {}, {Window: 3}}

	gemma4ish := tiny("gemma4ish")
	gemma4ish.Norm = arch.NormRMSGemma
	gemma4ish.Act = ops.ActGELUTanh
	gemma4ish.QKNorm, gemma4ish.VNorm = true, true
	gemma4ish.PostAttnNorm, gemma4ish.PostFFNNorm = true, true
	gemma4ish.AttnScale = 1
	gemma4ish.LayerScale = 0.7
	gemma4ish.PerLayer = []arch.LayerSpec{
		{Window: 3, RopeTheta: 500},
		{HeadDim: 6, NHeads: 2, NKV: 2, RopeTheta: 1e6, RotaryDim: 4}, // global layer: wider heads, partial rotary
		{Window: 3, ShareKV: true, ShareKVFrom: 0},                    // KV shared with layer 0
	}

	gpt := tiny("gptlike")
	gpt.Norm = arch.NormLayer
	gpt.Gated = false
	gpt.Act = ops.ActGELU
	gpt.QKVBias, gpt.OutBias, gpt.MLPBias = true, true, true

	return map[string]arch.Spec{"llama": llama, "qwen2": qwen2, "qwen3": qwen3, "gemma2": gemma2, "gemma4ish": gemma4ish, "gptlike": gpt}
}

func batch(vocab, t int) (map[string]*tensor.T, int) {
	rng := rand.New(rand.NewSource(99))
	ids := make([]int32, t)
	tg := &tensor.T{Shape: []int{t}, IDs: make([]int32, t), Data: make([]float32, t)}
	for i := range ids {
		ids[i] = int32(rng.Intn(vocab))
		tg.IDs[i] = int32(rng.Intn(vocab))
		tg.Data[i] = 1
	}
	tg.Data[0] = 0 // a masked position
	return map[string]*tensor.T{arch.InIDs: tensor.Ids(ids), arch.InTargets: tg}, t - 1
}

// TestGraphGradients: finite differences through the whole assembled model,
// for every family variant, on every trainable parameter.
func TestGraphGradients(t *testing.T) {
	for name, spec := range families() {
		for _, ckpt := range []bool{false, true} {
			t.Run(name+map[bool]string{false: "", true: "/checkpoint"}[ckpt], func(t *testing.T) {
				w := &arch.Random{Seed: 5, Std: 0.4, TrainBase: true, Noise: 0.2}
				m, err := arch.Build(spec, w)
				if err != nil {
					t.Fatal(err)
				}
				in, _ := batch(spec.Vocab, 6)
				params := m.Graph.Trainable()
				xs := make([]*tensor.T, len(params))
				for i, p := range params {
					xs[i] = p.W
				}
				loss := func() float64 {
					r, err := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{Checkpoint: ckpt})
					if err != nil {
						t.Fatal(err)
					}
					return float64(r.Value(arch.OutLoss).Data[0])
				}
				analytic := func() []*tensor.T {
					m.Graph.ZeroGrad()
					r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{Checkpoint: ckpt})
					if err := r.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
						t.Fatal(err)
					}
					gs := make([]*tensor.T, len(params))
					for i, p := range params {
						gs[i] = p.G
					}
					return gs
				}
				gradcheck.Func(t, name, xs, loss, analytic, gradcheck.Options{MaxElems: 6, Eps: 1e-3, RTol: 5e-2, ATol: 5e-3})
			})
		}
	}
}

// TestCheckpointIsExact: recomputation must reproduce the stored-activation gradients bit for bit.
func TestCheckpointIsExact(t *testing.T) {
	spec := families()["gemma4ish"]
	grads := func(ckpt bool) [][]float32 {
		w := &arch.Random{Seed: 5, Std: 0.4, TrainBase: true, Noise: 0.2}
		m, _ := arch.Build(spec, w)
		in, _ := batch(spec.Vocab, 6)
		r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{Checkpoint: ckpt})
		_ = r.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)})
		var out [][]float32
		for _, p := range m.Graph.Trainable() {
			out = append(out, append([]float32(nil), p.G.Data...))
		}
		return out
	}
	a, b := grads(false), grads(true)
	for i := range a {
		for j := range a[i] {
			if a[i][j] != b[i][j] {
				t.Fatalf("param %d elem %d: %v vs %v", i, j, a[i][j], b[i][j])
			}
		}
	}
}

// TestFrozenBaseHasNoGradients: with nothing trainable, backward must not run any op.
func TestFrozenBaseHasNoGradients(t *testing.T) {
	spec := families()["llama"]
	m, _ := arch.Build(spec, &arch.Random{Seed: 1})
	in, _ := batch(spec.Vocab, 5)
	r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{})
	if err := r.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
		t.Fatal(err)
	}
	for _, p := range m.Graph.Params() {
		if p.G != nil {
			t.Fatalf("%s got a gradient buffer although nothing is trainable", p.Name)
		}
	}
}

// TestCausalLM: the loss at position i must not depend on tokens after i.
func TestCausalLM(t *testing.T) {
	for name, spec := range families() {
		t.Run(name, func(t *testing.T) {
			m, _ := arch.Build(spec, &arch.Random{Seed: 3, Std: 0.4})
			in, _ := batch(spec.Vocab, 6)
			// only score position 2
			for i := range in[arch.InTargets].Data {
				in[arch.InTargets].Data[i] = 0
			}
			in[arch.InTargets].Data[2] = 1
			run := func() float32 {
				r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{})
				return r.Value(arch.OutLoss).Data[0]
			}
			before := run()
			in[arch.InIDs].IDs[4] = (in[arch.InIDs].IDs[4] + 1) % int32(spec.Vocab)
			if after := run(); after != before {
				t.Fatalf("a future token changed the loss at position 2: %v -> %v", before, after)
			}
		})
	}
}

// TestUnknownLayerSharing: the builder rejects bad specs instead of building garbage.
func TestSpecValidation(t *testing.T) {
	bad := tiny("bad")
	bad.NKV = 3
	if _, err := arch.Build(bad, &arch.Random{}); err == nil {
		t.Fatal("heads not divisible by kv heads must be rejected")
	}
	bad = tiny("bad2")
	bad.PerLayer = []arch.LayerSpec{{}, {ShareKV: true, ShareKVFrom: 2}, {}}
	if _, err := arch.Build(bad, &arch.Random{}); err == nil {
		t.Fatal("sharing KV from a later layer must be rejected")
	}
}

// TestUniformInitLoss: a random model should start near ln(vocab).
func TestInitialLossNearUniform(t *testing.T) {
	spec := tiny("llama")
	spec.Vocab = 64
	m, _ := arch.Build(spec, &arch.Random{Seed: 2, Std: 0.02})
	in, n := batch(spec.Vocab, 8)
	r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{})
	mean := float64(r.Value(arch.OutLoss).Data[0]) / float64(n)
	if math.Abs(mean-math.Log(64)) > 0.3 {
		t.Fatalf("initial mean loss %.3f, want about ln(64)=%.3f", mean, math.Log(64))
	}
}
