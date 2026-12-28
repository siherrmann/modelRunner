package arch_test

import (
	"math"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gemma4Meta is Gemma 4 E-shaped metadata: five sliding-window layers and one global layer with a wider head, the last two layers
// (one of each kind) sharing the KV of the last earlier layer of their kind, per-layer embeddings and a final softcap.
func gemma4Meta() weightstest.Meta {
	return weightstest.Meta{
		"general.architecture":                    "gemma4",
		"gemma4.block_count":                      6,
		"gemma4.embedding_length":                 32,
		"gemma4.feed_forward_length":              64,
		"gemma4.attention.head_count":             4,
		"gemma4.attention.head_count_kv":          1,
		"gemma4.attention.key_length":             16,
		"gemma4.attention.key_length_swa":         8,
		"gemma4.attention.layer_norm_rms_epsilon": 1e-6,
		"gemma4.attention.sliding_window":         5,
		"gemma4.attention.sliding_window_pattern": []bool{true, true, true, true, true, false},
		"gemma4.attention.shared_kv_layers":       2,
		"gemma4.rope.dimension_count":             16,
		"gemma4.rope.dimension_count_swa":         8,
		"gemma4.rope.freq_base":                   1e6,
		"gemma4.rope.freq_base_swa":               1e4,
		"gemma4.embedding_length_per_layer_input": 4,
		"gemma4.final_logit_softcapping":          30.0,
	}
}

func TestGemma4Preset(t *testing.T) {
	s, err := weightstest.Spec(t, gemma4Meta(), 48)
	require.NoError(t, err)
	require.NoError(t, s.Validate())
	require.Equal(t, "gemma4", s.Name)
	require.Equal(t, []int{48, 32, 6, 4, 1, 16, 64}, []int{s.Vocab, s.Hidden, s.Layers, s.NHeads, s.NKV, s.HeadDim, s.FFN})
	require.True(t, s.QKNorm && s.VNorm && s.PostAttnNorm && s.PostFFNNorm && s.TiedHead)
	require.Equal(t, float32(1), s.AttnScale)
	require.Equal(t, float32(30), s.FinalSoftcap)
	require.InDelta(t, 1e6, s.RopeTheta, 1)
	require.Equal(t, 16, s.RotaryDim)
	require.NotNil(t, s.Hooks.AfterEmbed, "per-layer embeddings")

	swa := arch.LayerSpec{Window: 5, HeadDim: 8, RotaryDim: 8, RopeTheta: 1e4}
	require.Equal(t, swa, s.PerLayer[0])
	require.Equal(t, swa, s.PerLayer[3])
	require.Equal(t, arch.LayerSpec{Window: 5, HeadDim: 8, RotaryDim: 8, RopeTheta: 1e4, ShareKV: true, ShareKVFrom: 2}, s.PerLayer[4])
	require.Equal(t, arch.LayerSpec{ShareKV: true, ShareKVFrom: 3}, s.PerLayer[5], "the global layer inherits the model-wide head and rope")

	m := gemma4Meta()
	delete(m, "gemma4.attention.sliding_window_pattern")
	_, err = weightstest.Spec(t, m, 48)
	require.ErrorContains(t, err, "sliding_window_pattern")
}

// TestGemma4PerLayerFFN: Gemma 4 E2B states feed_forward_length as an array (wider FFN in later layers).
func TestGemma4PerLayerFFN(t *testing.T) {
	m := gemma4Meta()
	m["gemma4.feed_forward_length"] = []int{64, 64, 64, 96, 96, 96}
	s, err := weightstest.Spec(t, m, 48)
	require.NoError(t, err)
	require.NoError(t, s.Validate())
	got := make([]int, s.Layers)
	for i := range got {
		got[i] = s.LayerAt(i).FFN
	}
	require.Equal(t, []int{64, 64, 64, 96, 96, 96}, got)
	require.True(t, s.PerLayer[4].ShareKV, "per-layer FFN keeps the other per-layer settings")
}

func Test_gemma4(t *testing.T) {
	// global layers 3 and 5, so that the shared global layer finds the KV of a global one
	meta := gemma4Meta()
	meta["gemma4.attention.sliding_window_pattern"] = []bool{true, true, true, false, true, false}
	spec, err := weightstest.Spec(t, meta, 48)
	require.NoError(t, err)
	const pleDim = 4
	t.Run("builds the per-layer embeddings from the projection and the token table", func(t *testing.T) {
		w := &arch.Random{Seed: 5, Std: 0.3, Noise: 0.2}
		m, err := arch.Build(spec, w)
		require.NoError(t, err)
		in, _ := batch(spec.Vocab, 3)
		r, err := m.Graph.Forward(in, []string{"ple"}, autograd.Options{})
		require.NoError(t, err)

		width, hidden := spec.Layers*pleDim, spec.Hidden
		mat := func(name string, out, in int) []float32 {
			x, err := w.Matrix(name, out, in)
			require.NoError(t, err)
			return x.(*ops.Dense).P.W.Data
		}
		embd, proj, table := mat("token_embd.weight", 48, hidden), mat("per_layer_model_proj.weight", width, hidden), mat("per_layer_token_embd.weight", 48, width)
		norm, err := w.Vector("per_layer_proj_norm.weight", pleDim, 1)
		require.NoError(t, err)
		var want []float32
		for _, id := range in[arch.InIDs].IDs {
			for l := 0; l < spec.Layers; l++ {
				// the embedding scale sqrt(hidden) and the projection scale 1/sqrt(hidden) cancel
				var p [pleDim]float64
				var ss float64
				for j := range p {
					for h := 0; h < hidden; h++ {
						p[j] += float64(proj[(l*pleDim+j)*hidden+h]) * float64(embd[int(id)*hidden+h])
					}
					ss += p[j] * p[j]
				}
				for j := range p {
					normed := p[j] / math.Sqrt(ss/pleDim+1e-6) * float64(norm.W.Data[j])
					tok := float64(table[int(id)*width+l*pleDim+j]) * math.Sqrt(pleDim)
					want = append(want, float32((normed+tok)/math.Sqrt2))
				}
			}
		}
		assert.InDeltaSlice(t, want, r.Value("ple").Data, 1e-4)
	})
	t.Run("the highway of every layer has the gradient of finite differences", func(t *testing.T) {
		m, err := arch.Build(spec, &arch.Random{Seed: 5, Std: 0.3, TrainBase: true, Noise: 0.2})
		require.NoError(t, err)
		in, _ := batch(spec.Vocab, 5)
		var xs []*tensor.T
		var params []*ops.Param
		for _, p := range m.Graph.Trainable() {
			switch p.Name {
			case "per_layer_model_proj.weight", "per_layer_proj_norm.weight", "per_layer_token_embd.weight",
				"blk.0.inp_gate.weight", "blk.0.proj.weight", "blk.0.post_norm.weight", "blk.5.inp_gate.weight", "blk.2.attn_k.weight":
				params, xs = append(params, p), append(xs, p.W)
			}
		}
		require.Len(t, params, 8)
		pass := func() *autograd.Run {
			r, err := m.Graph.Forward(in, []string{arch.OutLoss}, autograd.Options{Checkpoint: true})
			require.NoError(t, err)
			return r
		}
		gradcheck.Func(t, "gemma4", xs, func() float64 { return float64(pass().Value(arch.OutLoss).Data[0]) }, func() []*tensor.T {
			m.Graph.ZeroGrad()
			require.NoError(t, pass().Backward(map[string]*tensor.T{arch.OutLoss: tensor.FromData([]float32{1}, 1)}))
			gs := make([]*tensor.T, len(params))
			for i, p := range params {
				gs[i] = p.G
			}
			return gs
		}, gradcheck.Options{MaxElems: 6, Eps: 1e-3, RTol: 6e-2, ATol: 6e-3})
	})
	t.Run("a unit layer output scale adds no op", func(t *testing.T) {
		scales := func(noise float64) int {
			m, err := arch.Build(spec, &arch.Random{Seed: 5, Noise: noise})
			require.NoError(t, err)
			n := 0
			for _, node := range m.Graph.Nodes {
				if s, ok := node.Op.(*ops.Scale); ok && strings.HasSuffix(s.Name, "layer_output_scale") {
					n++
				}
			}
			return n
		}
		assert.Equal(t, 0, scales(0))
		assert.Equal(t, spec.Layers, scales(0.2))
	})
	t.Run("reports every damaged tensor", func(t *testing.T) {
		requireEveryTensor(t, spec)
	})
}
