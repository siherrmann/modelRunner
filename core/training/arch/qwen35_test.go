package arch_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// qwen35Meta describes a tiny hybrid: layers 1 and 3 are full attention, 0 and 2
// Gated DeltaNet; 4 value heads over 2 key heads (ratio 2, tiled).
func qwen35Meta(rotated bool) weightstest.Meta {
	m := weightstest.Meta{
		"general.architecture":                    "qwen35",
		"qwen35.block_count":                      5, // 4 real layers + 1 multi-token-prediction block
		"qwen35.nextn_predict_layers":             1,
		"qwen35.embedding_length":                 32,
		"qwen35.feed_forward_length":              32,
		"qwen35.attention.head_count":             4,
		"qwen35.attention.head_count_kv":          2,
		"qwen35.attention.key_length":             8,
		"qwen35.attention.layer_norm_rms_epsilon": 1e-6,
		"qwen35.rope.dimension_count":             4,
		"qwen35.rope.freq_base":                   10000.0,
		"qwen35.full_attention_interval":          2,
		"qwen35.ssm.conv_kernel":                  4,
		"qwen35.ssm.group_count":                  2,
		"qwen35.ssm.inner_size":                   32,
		"qwen35.ssm.state_size":                   8,
		"qwen35.ssm.time_step_rank":               4,
	}
	if rotated {
		rng := rand.New(rand.NewSource(3))
		signs := make([]int, 32)
		for i := range signs {
			signs[i] = 1 - 2*rng.Intn(2)
		}
		names := []string{"output.weight"}
		for l := 0; l < 4; l++ {
			p := "blk." + string(rune('0'+l)) + "."
			names = append(names, p+"ffn_up.weight", p+"ffn_gate.weight", p+"ffn_down.weight")
			if l%2 == 1 {
				names = append(names, p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight", p+"attn_output.weight")
			} else {
				names = append(names, p+"attn_qkv.weight", p+"attn_gate.weight", p+"ssm_out.weight")
			}
		}
		m["prism.hadamard.block_size"] = 8
		m["prism.hadamard.transform"] = "normalized-sylvester-walsh-hadamard"
		m["prism.hadamard.sign_mode"] = "explicit"
		m["prism.hadamard.axis"] = "input-last-dimension"
		m["prism.hadamard.sign_widths"] = []int{32}
		m["prism.hadamard.sign_values"] = signs
		m["prism.hadamard.weight_names"] = names
		m["prism.hadamard.inverse_weight_names"] = []string{"token_embd.weight"}
		m["prism.hadamard.gdn_v_grouped"] = true
	}
	return m
}

func buildQwen35(t *testing.T, rotated bool, w arch.Weights) *arch.Model {
	t.Helper()
	spec, err := weightstest.Spec(t, qwen35Meta(rotated), 24)
	if err != nil {
		t.Fatal(err)
	}
	if spec.Layers != 4 {
		t.Fatalf("the multi-token-prediction block must be excluded: %d layers", spec.Layers)
	}
	if (spec.Rot != nil) != rotated {
		t.Fatalf("rotation parsed: %v, want %v", spec.Rot != nil, rotated)
	}
	m, err := arch.Build(spec, w)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestQwen35GraphGradients(t *testing.T) {
	for _, rotated := range []bool{false, true} {
		for _, ckpt := range []bool{false, true} {
			name := map[bool]string{false: "plain", true: "hadamard"}[rotated] + map[bool]string{false: "", true: "/checkpoint"}[ckpt]
			t.Run(name, func(t *testing.T) {
				m := buildQwen35(t, rotated, &arch.Random{Seed: 7, Std: 0.4, TrainBase: true, Noise: 0.2})
				in, _ := batch(24, 6)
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
				gradcheck.Func(t, name, xs, loss, analytic, gradcheck.Options{MaxElems: 5, Eps: 1e-3, RTol: 6e-2, ATol: 6e-3})
			})
		}
	}
}

func TestQwen35CheckpointIsExact(t *testing.T) {
	grads := func(ckpt bool) [][]float32 {
		m := buildQwen35(t, true, &arch.Random{Seed: 7, Std: 0.4, TrainBase: true, Noise: 0.2})
		in, _ := batch(24, 6)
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

// A future token must not change an earlier loss: this is the test that catches a
// recurrence or convolution that peeks ahead.
func TestQwen35IsCausal(t *testing.T) {
	for _, rotated := range []bool{false, true} {
		m := buildQwen35(t, rotated, &arch.Random{Seed: 3, Std: 0.4, Noise: 0.2})
		in, _ := batch(24, 7)
		for i := range in[arch.InTargets].Data {
			in[arch.InTargets].Data[i] = 0
		}
		in[arch.InTargets].Data[2] = 1
		run := func() float32 {
			r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{})
			return r.Value(arch.OutLoss).Data[0]
		}
		before := run()
		in[arch.InIDs].IDs[5] = (in[arch.InIDs].IDs[5] + 1) % 24
		if after := run(); after != before {
			t.Fatalf("rotated=%v: a future token changed the loss at position 2: %v -> %v", rotated, before, after)
		}
	}
}

func TestQwen35InitialLossNearUniform(t *testing.T) {
	spec, _ := weightstest.Spec(t, qwen35Meta(false), 64)
	m, err := arch.Build(spec, &arch.Random{Seed: 2, Std: 0.02})
	if err != nil {
		t.Fatal(err)
	}
	in, n := batch(64, 8)
	r, _ := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{})
	if mean := float64(r.Value(arch.OutLoss).Data[0]) / float64(n); math.Abs(mean-math.Log(64)) > 0.3 {
		t.Fatalf("initial mean loss %.3f, want about ln(64)=%.3f", mean, math.Log(64))
	}
}

func Test_qwen35(t *testing.T) {
	t.Run("refuses value heads that do not fill the inner size", func(t *testing.T) {
		m := qwen35Meta(false)
		m["qwen35.ssm.inner_size"] = 24
		_, err := weightstest.Spec(t, m, 24)
		assert.ErrorContains(t, err, "inconsistent ssm metadata (group_count=2 state_size=8 time_step_rank=4 inner_size=24)")
	})
	for _, rotated := range []bool{false, true} {
		t.Run(map[bool]string{false: "plain", true: "hadamard"}[rotated]+" reports every damaged tensor", func(t *testing.T) {
			spec, err := weightstest.Spec(t, qwen35Meta(rotated), 24)
			require.NoError(t, err)
			requireEveryTensor(t, spec)
		})
	}
}
