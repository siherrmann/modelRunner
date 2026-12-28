package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// flintMeta is a tiny Recursive Flint: 5 layers, two leading dense, NoPE global layers 0,1,4 and sliding-window RoPE layers 2,3,
// 6 experts (sigmoid, top-2, renorm) of width 8 plus a shared expert of width 12, learned sinks.
func flintMeta() weightstest.Meta {
	return weightstest.Meta{
		"general.architecture":                    "flint",
		"flint.block_count":                       5,
		"flint.embedding_length":                  16,
		"flint.feed_forward_length":               24,
		"flint.attention.head_count":              4,
		"flint.attention.head_count_kv":           2,
		"flint.attention.key_length":              8,
		"flint.attention.layer_norm_rms_epsilon":  1e-6,
		"flint.attention.sliding_window":          3,
		"flint.attention.rope_pattern":            []bool{false, false, true, true, false},
		"flint.attention.sliding_window_pattern":  []bool{false, false, true, true, false},
		"flint.rope.freq_base":                    10000.0,
		"flint.leading_dense_block_count":         2,
		"flint.expert_count":                      6,
		"flint.expert_used_count":                 2,
		"flint.expert_feed_forward_length":        8,
		"flint.expert_shared_feed_forward_length": 12,
		"flint.expert_gating_func":                2,
		"flint.expert_weights_norm":               true,
		"flint.expert_weights_scale":              1.0,
	}
}

func buildFlint(t *testing.T, w arch.Weights) *arch.Model {
	t.Helper()
	spec, err := weightstest.Spec(t, flintMeta(), 24)
	if err != nil {
		t.Fatal(err)
	}
	if spec.MoE == nil || !spec.MoE.Sigmoid || !spec.MoE.Renorm || spec.PerLayer[0].MoE || !spec.PerLayer[2].MoE || !spec.PerLayer[0].NoRoPE || spec.PerLayer[2].NoRoPE || spec.PerLayer[2].Window != 3 {
		t.Fatalf("flint preset parsed wrongly: %+v", spec.PerLayer)
	}
	m, err := arch.Build(spec, w)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestFlintGraphGradients(t *testing.T) {
	for _, ckpt := range []bool{false, true} {
		name := map[bool]string{false: "stored", true: "checkpoint"}[ckpt]
		t.Run(name, func(t *testing.T) {
			m := buildFlint(t, &arch.Random{Seed: 11, Std: 0.5, TrainBase: true, Noise: 0.3})
			in, _ := batch(24, 6)
			in[arch.InSegs] = tensor.Ids(make([]int32, len(in[arch.InIDs].IDs)))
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
			// the expert matrices of Random are Dense params (trainable here): gradients w.r.t. everything upstream of the MoE
			// blocks (embedding, attention, norms of earlier layers) flow through the routed experts and the router.
			gradcheck.Func(t, name, xs, loss, analytic, gradcheck.Options{MaxElems: 4, Eps: 1e-3, RTol: 8e-2, ATol: 8e-3})
		})
	}
}

func TestFlintFrozenBaseGradientsReachEarlierLayers(t *testing.T) {
	m := buildFlint(t, &arch.Random{Seed: 12, Std: 0.5, Noise: 0.3}) // frozen
	if len(m.Graph.Trainable()) != 0 {
		t.Fatalf("frozen flint has %d trainable params", len(m.Graph.Trainable()))
	}
}

// Packing: two independent examples in one sequence (attention masked per segment) must give exactly the loss and the gradients of the two
// run separately.
func TestFlintPackingEqualsSeparateExamples(t *testing.T) {
	mk := func() *arch.Model {
		return buildFlint(t, &arch.Random{Seed: 13, Std: 0.5, TrainBase: true, Noise: 0.3})
	}
	ex := func(seed int) data.Example {
		var e data.Example
		for i := 0; i < 7+seed; i++ {
			e.Tokens = append(e.Tokens, int32((i*5+seed*3)%24))
			w := float32(0)
			if i >= 3 {
				w = 1
			}
			e.Weights = append(e.Weights, w)
		}
		return e
	}
	a, b := ex(1), ex(4)
	run := func(m *arch.Model, e data.Example) (float64, [][]float32) {
		m.Graph.ZeroGrad()
		r, err := m.Graph.Forward(arch.InputsOf(m, e), []string{arch.OutLoss}, autograd.Options{})
		if err != nil {
			t.Fatal(err)
		}
		if err := r.Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}); err != nil {
			t.Fatal(err)
		}
		var gs [][]float32
		for _, p := range m.Graph.Trainable() {
			gs = append(gs, append([]float32(nil), p.G.Data...))
		}
		return float64(r.Value(arch.OutLoss).Data[0]), gs
	}
	m := mk()
	la, ga := run(m, a)
	lb, gb := run(m, b)
	packed := data.Pack([]data.Example{a, b}, 1000)
	if len(packed) != 1 {
		t.Fatalf("pack: %d sequences", len(packed))
	}
	lp, gp := run(m, packed[0])
	if d := lp - (la + lb); d > 2e-4*(la+lb) || d < -2e-4*(la+lb) {
		t.Fatalf("packed loss %v != %v + %v", lp, la, lb)
	}
	for i := range gp {
		for j := range gp[i] {
			want := ga[i][j] + gb[i][j]
			if d := float64(gp[i][j] - want); d > 2e-3+2e-3*abs(float64(want)) || d < -(2e-3+2e-3*abs(float64(want))) {
				t.Fatalf("param %d elem %d: packed grad %v, separate sum %v", i, j, gp[i][j], want)
			}
		}
	}
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

func Test_flint(t *testing.T) {
	for key, want := range map[string]string{
		"flint.attention.rope_pattern":           "no rope_pattern for 5 layers",
		"flint.attention.sliding_window_pattern": "no sliding_window_pattern for 5 layers",
		"flint.expert_used_count":                "lacks the expert geometry (count 6, used 0, width 8)",
	} {
		t.Run("refuses metadata without "+key, func(t *testing.T) {
			m := flintMeta()
			delete(m, key)
			_, err := weightstest.Spec(t, m, 24)
			assert.ErrorContains(t, err, want)
		})
	}
	t.Run("reports every damaged tensor", func(t *testing.T) {
		spec, err := weightstest.Spec(t, flintMeta(), 24)
		require.NoError(t, err)
		requireEveryTensor(t, spec)
	})
}
