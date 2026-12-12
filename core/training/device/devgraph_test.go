package device_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
)

func tinySpec(name string) arch.Spec {
	return arch.Spec{
		Name: name, Vocab: 96, Hidden: 64, Layers: 3, NHeads: 4, NKV: 2, HeadDim: 16, FFN: 96, Eps: 1e-6,
		Norm: arch.NormRMS, Gated: true, Act: ops.ActSiLU, RopeTheta: 10000,
	}
}

func familySpecs() map[string]arch.Spec {
	llama := tinySpec("llama")
	llama.RopeStyle = ops.RoPEInterleaved

	qwen3 := tinySpec("qwen3")
	qwen3.QKNorm = true

	gemma := tinySpec("gemma")
	gemma.Act = ops.ActGELUTanh
	gemma.QKNorm, gemma.VNorm, gemma.PostAttnNorm, gemma.PostFFNNorm = true, true, true, true
	gemma.AttnScale, gemma.AttnSoftcap, gemma.FinalSoftcap = 1, 8, 12
	gemma.EmbedScale = arch.Sqrt32(gemma.Hidden)
	gemma.TiedHead = true
	gemma.PerLayer = []arch.LayerSpec{{Window: 5}, {HeadDim: 32, NHeads: 4, NKV: 2}, {Window: 5, ShareKV: true, ShareKVFrom: 0}}
	return map[string]arch.Spec{"llama": llama, "qwen3": qwen3, "gemma_like": gemma}
}

func qwen35Spec(t *testing.T, rotated bool) arch.Spec {
	m := weightstest.Meta{
		"general.architecture": "qwen35", "qwen35.block_count": 5, "qwen35.nextn_predict_layers": 1,
		"qwen35.embedding_length": 64, "qwen35.feed_forward_length": 96,
		"qwen35.attention.head_count": 4, "qwen35.attention.head_count_kv": 2, "qwen35.attention.key_length": 16,
		"qwen35.attention.layer_norm_rms_epsilon": 1e-6, "qwen35.rope.dimension_count": 8, "qwen35.rope.freq_base": 10000.0,
		"qwen35.full_attention_interval": 2, "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.group_count": 2,
		"qwen35.ssm.inner_size": 128, "qwen35.ssm.state_size": 64, "qwen35.ssm.time_step_rank": 2 * 2,
	}
	// 4 value heads of 64 over 2 key heads: inner = 256
	m["qwen35.ssm.inner_size"] = 4 * 64
	if rotated {
		rng := rand.New(rand.NewSource(3))
		signs := make([]int, 64)
		wide := make([]int, 256) // valueDim = 4*64
		for i := range signs {
			signs[i] = 1 - 2*rng.Intn(2)
		}
		for i := range wide {
			wide[i] = 1 - 2*rng.Intn(2)
		}
		ffn := make([]int, 96)
		for i := range ffn {
			ffn[i] = 1 - 2*rng.Intn(2)
		}
		var names []string
		for l := 0; l < 4; l++ {
			p := "blk." + string(rune('0'+l)) + "."
			names = append(names, p+"ffn_up.weight", p+"ffn_gate.weight", p+"ffn_down.weight")
			if l%2 == 1 {
				names = append(names, p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight", p+"attn_output.weight")
			} else {
				names = append(names, p+"attn_qkv.weight", p+"attn_gate.weight", p+"ssm_out.weight")
			}
		}
		names = append(names, "output.weight")
		m["prism.hadamard.block_size"] = 32
		m["prism.hadamard.sign_widths"] = []int{64, 256, 96}
		m["prism.hadamard.sign_values"] = append(append(signs, wide...), ffn...)
		m["prism.hadamard.weight_names"] = names
		m["prism.hadamard.inverse_weight_names"] = []string{"token_embd.weight"}
		m["prism.hadamard.gdn_v_grouped"] = true
	}
	spec, err := weightstest.Spec(t, m, 96)
	if err != nil {
		t.Fatal(err)
	}
	return spec
}

// buildOn builds spec with random frozen weights, optionally on the device, and
// attaches a LoRA whose B is non-zero so every factor receives a gradient.
func buildOn(t *testing.T, s *device.Session, spec arch.Spec) (*arch.Model, *lora.Adapter) {
	t.Helper()
	var w arch.Weights = &arch.Random{Seed: 21, Std: 0.3, Noise: 0.1}
	if s != nil {
		w = s.Provider(w)
	}
	m, err := arch.Build(spec, w)
	if err != nil {
		t.Fatal(err)
	}
	ad, err := lora.Apply(m, lora.Config{Rank: testLoRARank, Alpha: float32(2 * testLoRARank), Targets: []string{"attn", "ffn", "ssm"}, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(9))
	for _, p := range ad.Pairs {
		for i := range p.Layer.B.W.Data {
			p.Layer.B.W.Data[i] = float32(rng.NormFloat64() * 0.05)
		}
	}
	return m, ad
}

func example(vocab, n int) data.Example {
	rng := rand.New(rand.NewSource(77))
	e := data.Example{Tokens: make([]int32, n), Weights: make([]float32, n)}
	for i := range e.Tokens {
		e.Tokens[i] = int32(rng.Intn(vocab))
		e.Weights[i] = 1
	}
	e.Weights[3], e.Weights[4] = 0, 0 // some masked positions
	return e
}

// step runs one forward+backward and returns the loss and the flat adapter gradients.
func step(t *testing.T, m *arch.Model, ad *lora.Adapter, ex data.Example, dev ops.Dev, ckpt bool) (float64, [][]float32) {
	t.Helper()
	m.Graph.ZeroGrad()
	run, err := m.Graph.Forward(ex.Inputs(arch.InIDs, arch.InTargets), []string{arch.OutLoss}, autograd.Options{Checkpoint: ckpt, Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	loss := float64(run.Value(arch.OutLoss).Host()[0])
	if err := run.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
		t.Fatal(err)
	}
	run.Close()
	var gs [][]float32
	for _, p := range ad.Params() {
		if p.G == nil {
			gs = append(gs, nil)
			continue
		}
		gs = append(gs, append([]float32(nil), p.G.Host()...))
	}
	return loss, gs
}

func TestDeviceGraphMatchesHost(t *testing.T) {
	s := session(t)
	specs := familySpecs()
	specs["qwen35_hybrid"] = qwen35Spec(t, false)
	specs["qwen35_hadamard"] = qwen35Spec(t, true)
	for name, spec := range specs {
		for _, ckpt := range []bool{false, true} {
			t.Run(name+map[bool]string{false: "", true: "/checkpoint"}[ckpt], func(t *testing.T) {
				ex := example(spec.Vocab, 24)
				hm, had := buildOn(t, nil, spec)
				hostLoss, hostG := step(t, hm, had, ex, nil, ckpt)

				dm, dad := buildOn(t, s, spec)
				devLoss, devG := step(t, dm, dad, ex, s, ckpt)
				if d := (devLoss - hostLoss) / hostLoss; d > graphLossTol || d < -graphLossTol {
					t.Fatalf("loss: device %.6f vs host %.6f", devLoss, hostLoss)
				}
				var checked int
				for i := range hostG {
					if hostG[i] == nil {
						continue
					}
					checked++
					if devG[i] == nil {
						t.Fatalf("adapter tensor %d has no device gradient", i)
					}
					if e := torchtest.RelRMS(devG[i], hostG[i]); e > graphGradTol {
						t.Fatalf("adapter gradient %d (%s): rel-RMS %.2e", i, dad.Params()[i].Name, e)
					}
				}
				if checked == 0 {
					t.Fatal("no gradients compared")
				}

				// a second step must not grow the live set: no leaks
				warm := s.LiveBuffers()
				step(t, dm, dad, ex, s, ckpt)
				if live := s.LiveBuffers(); live != warm {
					t.Fatalf("device buffers leaked: %d -> %d", warm, live)
				}
			})
		}
	}
}

// TestDeviceGraphChunkedWeights forces every projection and the LM head through the
// row-chunked paths (what a 262k-vocabulary head needs) and requires the same result.
func TestDeviceGraphChunkedWeights(t *testing.T) {
	s := session(t)
	defer device.SetChunkElems(2000)() // 31 rows of a 64-wide matrix per chunk
	spec := familySpecs()["gemma_like"]
	ex := example(spec.Vocab, 24)
	hm, had := buildOn(t, nil, spec)
	hostLoss, hostG := step(t, hm, had, ex, nil, true)
	dm, dad := buildOn(t, s, spec)
	devLoss, devG := step(t, dm, dad, ex, s, true)
	if d := (devLoss - hostLoss) / hostLoss; d > graphLossTol || d < -graphLossTol {
		t.Fatalf("loss: device %.6f vs host %.6f", devLoss, hostLoss)
	}
	for i := range hostG {
		if hostG[i] != nil {
			if e := torchtest.RelRMS(devG[i], hostG[i]); e > graphGradTol {
				t.Fatalf("chunked: adapter gradient %d rel-RMS %.2e", i, e)
			}
		}
	}
}

// testLoRARank is the adapter rank of buildOn (4: the unfused device ops; a multiple of 8 on 16-aligned shapes takes the folded path).
var testLoRARank = 4

// TestDeviceGraphFoldedLoRA runs the whole-graph device-vs-host comparison with rank-8 adapters, so the projections of the tiny models whose widths
// are multiples of 16 take the folded LoRA path (ops.LoRAFolder), in stored and checkpointed mode.
func TestDeviceGraphFoldedLoRA(t *testing.T) {
	old := testLoRARank
	testLoRARank = 8
	defer func() { testLoRARank = old }()
	before := device.TotalLoRACalls()
	TestDeviceGraphMatchesHost(t)
	if device.TotalLoRACalls() == before {
		t.Log("note: no projection of these tiny models qualified for the folded LoRA path")
	}
}
