package safetensors

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// qwen4TestConfig is a two-layer Qwen4 config in the shape of Qwen/Qwen4-35B-A3B's config.json.
func qwen4TestConfig(t *testing.T, edit func(m map[string]any)) []byte {
	t.Helper()
	text := map[string]any{
		"model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16,
		"num_key_value_heads": 2, "head_dim": 256, "vocab_size": 248320, "max_position_embeddings": 1048576,
		"rms_norm_eps": 1e-6, "layer_types": []string{"linear_attention", "full_attention"}, "partial_rotary_factor": 0.25,
		"rope_parameters": map[string]any{"rope_theta": 1e7}, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
		"linear_value_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "output_gate_type": "sigmoid",
		"num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
		"hc_count": 4, "hc_lowrank": 256, "ple_layer_ids": []int{2}, "ngram_size": 3, "heads_per_ngram": 8,
		"ngram_vocab_size_base": 10000000, "ple_embed_dim": 2048, "ple_conv_kernel_size": 4, "eos_token_id": 248044,
		"indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
	}
	if edit != nil {
		edit(text)
	}
	b, err := json.Marshal(map[string]any{"model_type": "qwen4_moe", "text_config": text})
	require.NoError(t, err)
	return b
}

func TestIsQwen4ModelType(t *testing.T) {
	t.Run("the multimodal and the text model type", func(t *testing.T) {
		assert.True(t, isQwen4ModelType("qwen4_moe"))
		assert.True(t, isQwen4ModelType("Qwen4_MoE_text"))
	})
	t.Run("other Qwen generations are not", func(t *testing.T) {
		assert.False(t, isQwen4ModelType("qwen3_5_moe"))
		assert.False(t, isQwen4ModelType("qwen4"))
	})
}

func TestQwen4Config(t *testing.T) {
	t.Run("reads the shapes of the text config", func(t *testing.T) {
		cfg, err := qwen4Config(qwen4TestConfig(t, nil))
		require.NoError(t, err)
		assert.Equal(t, "qwen4", cfg.Architecture)
		assert.Equal(t, []uint32{2048, 2, 16, 2, 256}, []uint32{cfg.EmbeddingDim, cfg.BlockCount, cfg.HeadCount, cfg.KVHeadCount, cfg.HeadDim})
		assert.Equal(t, []bool{true, false}, cfg.LayerIsLinearAttn)
		assert.Equal(t, []bool{true, true}, cfg.LayerIsMoE)
		assert.Equal(t, []uint32{64, 64}, cfg.LayerRotaryDims)
		assert.Equal(t, float32(1e7), cfg.RopeTheta)
		assert.Equal(t, []uint32{256, 8, 512, 512}, []uint32{cfg.RoutedExperts, cfg.RoutedExpertsUsed, cfg.RoutedExpertFF, cfg.SharedExpertFF})
		assert.True(t, cfg.RouterRenorm)
		assert.False(t, cfg.RouterSigmoid)
		assert.Equal(t, []uint32{4, 16, 4096, 128, 32}, []uint32{cfg.SSMConvKernel, cfg.SSMGroupCount, cfg.SSMInnerSize, cfg.SSMStateSize, cfg.SSMTimeStepRank})
		require.NotNil(t, cfg.Qwen4)
		assert.Equal(t, []int{1}, cfg.Qwen4.PLELayers, "ple_layer_ids is 1-based")
		assert.Equal(t, uint64(qwen4Seed), cfg.Qwen4.Seed)
		assert.Equal(t, uint32(248044), cfg.Qwen4.EOS)
		assert.Equal(t, []int{4, 256, 3, 8, 2048, 4}, []int{cfg.Qwen4.HCCount, cfg.Qwen4.HCLowRank, cfg.Qwen4.NgramSize, cfg.Qwen4.HeadsPerNgram, cfg.Qwen4.PLEEmbedDim, cfg.Qwen4.PLEConvKernel})
		assert.Equal(t, []int{4, 128, 2048, 4}, []int{cfg.Qwen4.IndexerHeads, cfg.Qwen4.IndexerHeadDim, cfg.Qwen4.IndexerBudget, cfg.Qwen4.IndexerCompress})
	})
	t.Run("a stated seed wins over the default", func(t *testing.T) {
		cfg, err := qwen4Config(qwen4TestConfig(t, func(m map[string]any) { m["seed"] = 7 }))
		require.NoError(t, err)
		assert.Equal(t, uint64(7), cfg.Qwen4.Seed)
	})
	t.Run("a layer type list of the wrong length is refused", func(t *testing.T) {
		_, err := qwen4Config(qwen4TestConfig(t, func(m map[string]any) { m["layer_types"] = []string{"full_attention"} }))
		assert.Error(t, err)
	})
	t.Run("an unknown layer type is refused", func(t *testing.T) {
		_, err := qwen4Config(qwen4TestConfig(t, func(m map[string]any) { m["layer_types"] = []string{"full_attention", "mamba"} }))
		assert.Error(t, err)
	})
	t.Run("a silu output gate is refused", func(t *testing.T) {
		_, err := qwen4Config(qwen4TestConfig(t, func(m map[string]any) { m["output_gate_type"] = "silu" }))
		assert.Error(t, err)
	})
	t.Run("a ple layer outside the stack is refused", func(t *testing.T) {
		_, err := qwen4Config(qwen4TestConfig(t, func(m map[string]any) { m["ple_layer_ids"] = []int{0} }))
		assert.Error(t, err)
	})
	t.Run("broken json is an error", func(t *testing.T) {
		_, err := qwen4Config([]byte("{"))
		assert.Error(t, err)
	})
}

func TestQwen4EOS(t *testing.T) {
	t.Run("a number", func(t *testing.T) {
		v, err := qwen4EOS(float64(5))
		require.NoError(t, err)
		assert.Equal(t, uint32(5), v)
	})
	t.Run("the first entry of a list", func(t *testing.T) {
		v, err := qwen4EOS([]any{float64(9), float64(3)})
		require.NoError(t, err)
		assert.Equal(t, uint32(9), v)
	})
	t.Run("missing is an error", func(t *testing.T) {
		_, err := qwen4EOS(nil)
		assert.Error(t, err)
	})
}
