package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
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
