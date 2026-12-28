package gguf

import (
	"math"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// cfgOf builds a synthetic file and returns the extractor config.
func cfgOf(t *testing.T, meta map[string]any, tensors []syntheticTensor) formats.ModelConfig {
	t.Helper()
	return NewGGUFExtractor(parseSynthetic(t, meta, tensors)).GetModelConfig()
}

// llamaExtractor builds the standard two block llama extractor.
func llamaExtractor(t *testing.T) *GGUFExtractor {
	t.Helper()
	f := f32Bytes(1, 2, 3, 4)
	meta := map[string]any{
		"general.architecture":                   "llama",
		"llama.context_length":                   uint32(4096),
		"llama.embedding_length":                 uint32(2048),
		"llama.block_count":                      uint32(2),
		"llama.attention.head_count":             uint32(16),
		"llama.attention.head_count_kv":          uint32(4),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
		"llama.attention.rope.freq_base":         float32(500000.0),
		"llama.attention.rope.scaling.factor":    float32(1.0),
		"llama.attention.sliding_window":         uint32(2048),
		"llama.vocab_size":                       uint32(32000),
		"llama.feed_forward_length":              uint32(5632),
		"llama.embedding_length_per_layer_input": uint32(256),
		"llama.attention.shared_kv_layers":       uint32(2),
		"llama.final_logit_softcapping":          float32(30.0),
		"general.alignment":                      uint64(32),
	}
	tensors := []syntheticTensor{
		{Name: "token_embd.weight", Dims: []uint64{4}, Type: 0, Data: f},
		{Name: "output_norm.weight", Dims: []uint64{4}, Type: 0, Data: f},
		{Name: "output.weight", Dims: []uint64{4}, Type: 0, Data: f},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
		{Name: "blk.0.attn_k.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
		{Name: "blk.1.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
	}
	return NewGGUFExtractor(parseSynthetic(t, meta, tensors))
}

func TestNewGGUFExtractor(t *testing.T) {
	f := f32Bytes(1, 2, 3, 4)

	t.Run("full llama metadata", func(t *testing.T) {
		cfg := llamaExtractor(t).GetModelConfig()
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, uint32(4096), cfg.ContextLength)
		assert.Equal(t, uint32(2048), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Equal(t, uint32(2), cfg.TotalBlockCount)
		assert.Equal(t, uint32(16), cfg.HeadCount)
		assert.Equal(t, uint32(4), cfg.KVHeadCount)
		assert.Equal(t, uint32(32000), cfg.VocabularySize)
		assert.Equal(t, uint32(5632), cfg.IntermediateDim)
		assert.Equal(t, []uint32{5632, 5632}, cfg.LayerIntermediateDims)
		assert.Equal(t, float32(1e-5), cfg.RMSNormEPS)
		assert.Equal(t, float32(500000.0), cfg.RopeTheta)
		assert.Equal(t, float32(1.0), cfg.ScalingFactor)
		assert.Equal(t, uint32(2048), cfg.SlidingWindow)
		assert.Equal(t, float32(30.0), cfg.FinalLogitSoftcapping)
		assert.Equal(t, "swiglu", cfg.ActivationType)
		assert.Equal(t, float32(1.0), cfg.EmbeddingScale)
	})
	t.Run("defaults when metadata is empty", func(t *testing.T) {
		cfg := cfgOf(t, nil, nil)
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, float32(1e-5), cfg.RMSNormEPS)
		assert.Equal(t, float32(10000.0), cfg.RopeTheta)
		assert.Equal(t, float32(1.0), cfg.ScalingFactor)
		assert.Equal(t, uint32(0), cfg.BlockCount)
		assert.Equal(t, uint32(0), cfg.IntermediateDim)
		assert.Empty(t, cfg.LayerIntermediateDims)
		assert.Nil(t, cfg.LayerIsLinearAttn)
		assert.Equal(t, "swiglu", cfg.ActivationType)
	})
	t.Run("default and fallback metadata for gemma", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture":               "gemma",
			"gemma.embedding_length":             uint32(1024),
			"gemma.block_count":                  uint32(1),
			"gemma.attention.head_count":         uint32(8),
			"gemma.attention.layer_norm_epsilon": float32(1e-6),
		}, []syntheticTensor{
			{Name: "blk.0.attn_q_norm.weight", Dims: []uint64{128}, Type: 0, Data: make([]byte, 128*4)},
			{Name: "blk.0.attn_q.weight", Dims: []uint64{8, 1024}, Type: 0, Data: make([]byte, 8*1024*4)},
		})
		assert.Equal(t, "gemma", cfg.Architecture)
		assert.Equal(t, uint32(1024), cfg.EmbeddingDim)
		assert.Equal(t, uint32(8), cfg.KVHeadCount, "kv heads default to head count")
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, float32(1e-6), cfg.RMSNormEPS)
		assert.Equal(t, "geglu", cfg.ActivationType)
		assert.InDelta(t, 32.0, cfg.EmbeddingScale, 1e-4, "sqrt of embedding dim for gemma")
		assert.Equal(t, uint32(2730), cfg.IntermediateDim, "8/3 of embedding dim")
	})
	t.Run("array feed forward length", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture":           "starcoder",
			"starcoder.embedding_length":     uint32(1024),
			"starcoder.block_count":          uint32(2),
			"starcoder.attention.head_count": uint32(8),
			"starcoder.feed_forward_length":  []float32{4096.0, 4096.0},
		}, []syntheticTensor{{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: make([]byte, 16)}})
		assert.Equal(t, "starcoder", cfg.Architecture)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Len(t, cfg.LayerIntermediateDims, 2)
	})
	t.Run("per layer uint32 and int32 feed forward arrays", func(t *testing.T) {
		for name, arr := range map[string]any{"uint32": []uint32{100, 200}, "int32": []int32{100, 200}} {
			cfg := cfgOf(t, map[string]any{
				"general.architecture": "x", "x.block_count": uint32(2), "x.feed_forward_length": arr,
			}, nil)
			assert.Equal(t, []uint32{100, 200}, cfg.LayerIntermediateDims, name)
			assert.Equal(t, uint32(200), cfg.IntermediateDim, "%s: the model width is its widest layer, which the activation buffers are sized for", name)
		}
	})
	t.Run("general metadata fallbacks", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture":             "custom",
			"general.context_length":           uint32(1024),
			"custom.embedding_length":          uint32(256),
			"custom.block_count":               uint32(1),
			"custom.attention.head_count":      uint32(4),
			"general.vocab_size":               uint32(1000),
			"embedding_length_per_layer_input": uint32(64),
			"attention.shared_kv_layers":       uint32(1),
			"final_logit_softcapping":          float32(15.0),
			"attention.attn_logit_softcapping": float32(50.0),
			"attention.sliding_window":         uint32(512),
		}, []syntheticTensor{{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: make([]byte, 16)}})
		assert.Equal(t, "custom", cfg.Architecture)
		assert.Equal(t, uint32(1024), cfg.ContextLength)
		assert.Equal(t, uint32(1000), cfg.VocabularySize)
		assert.Equal(t, uint32(64), cfg.EmbeddingLengthPerLayerInput)
		assert.Equal(t, uint32(1), cfg.SharedKVLayers)
		assert.Equal(t, float32(15.0), cfg.FinalLogitSoftcapping)
		assert.Equal(t, float32(50.0), cfg.AttnSoftcapping)
		assert.Equal(t, uint32(512), cfg.SlidingWindow)
	})
	t.Run("vocab size from tokenizer tokens", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{"tokenizer.ggml.tokens": []string{"a", "b", "c"}}, nil)
		assert.Equal(t, uint32(3), cfg.VocabularySize)
	})
	t.Run("head dim sources", func(t *testing.T) {
		assert.Equal(t, uint32(64), cfgOf(t, map[string]any{"general.architecture": "x", "x.attention.head_dim": uint32(64)}, nil).HeadDim)
		assert.Equal(t, uint32(80), cfgOf(t, map[string]any{"general.architecture": "x", "x.attention.key_length": uint32(80)}, nil).HeadDim)
		assert.Equal(t, uint32(96), cfgOf(t, map[string]any{"general.architecture": "x", "x.attention.value_length": uint32(96)}, nil).HeadDim)
		derived := cfgOf(t, map[string]any{"general.architecture": "x", "x.embedding_length": uint32(512), "x.attention.head_count": uint32(8)}, nil)
		assert.Equal(t, uint32(64), derived.HeadDim, "embedding dim divided by head count")
		fromTensor := cfgOf(t, map[string]any{"general.architecture": "x", "x.attention.head_count": uint32(4)},
			[]syntheticTensor{{Name: "blk.0.attn_q.weight", Dims: []uint64{16, 32}, Type: 0, Data: make([]byte, 16*32*4)}})
		assert.Equal(t, uint32(8), fromTensor.HeadDim, "q projection output dim divided by head count")
	})
	t.Run("per layer head counts from tensors", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "x", "x.block_count": uint32(2), "x.attention.head_count": uint32(8),
			"x.attention.head_count_kv": uint32(2), "x.attention.key_length": uint32(64),
		}, []syntheticTensor{
			{Name: "blk.0.attn_q.weight", Dims: []uint64{4, 256}, Type: 0, Data: make([]byte, 4*256*4)},
			{Name: "blk.0.attn_k.weight", Dims: []uint64{4, 128}, Type: 0, Data: make([]byte, 4*128*4)},
		})
		assert.Equal(t, []uint32{4, 8}, cfg.LayerHeadCounts, "layer 1 has no tensors and keeps the default")
		assert.Equal(t, []uint32{2, 2}, cfg.LayerKVHeadCounts)
	})
	t.Run("layer output scales", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{"general.architecture": "x", "x.block_count": uint32(5)}, []syntheticTensor{
			{Name: "blk.0.layer_output_scale.weight", Dims: []uint64{1}, Type: 0, Data: f32Bytes(0.5)},
			{Name: "blk.1.layer_output_scale.weight", Dims: []uint64{1}, Type: 1, Data: f16Bytes(0x3800)},
			{Name: "blk.2.layer_output_scale.weight", Dims: []uint64{1}, Type: 0, Data: f32Bytes(20)},
			{Name: "blk.3.layer_output_scale.weight", Dims: []uint64{1}, Type: 0, Data: f32Bytes(-1)},
		})
		assert.Equal(t, []float32{0.5, 0.5, 1, 1, 1}, cfg.LayerOutputScales)
	})
	t.Run("gemma4 layer pattern", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "gemma4", "gemma4.block_count": uint32(6),
			"gemma4.embedding_length": uint32(128), "gemma4.attention.head_count": uint32(4),
			"gemma4.attention.sliding_window_pattern": []bool{true, true, true, true, true, false},
		}, nil)
		assert.Equal(t, "gemma4", cfg.Architecture)
		assert.Equal(t, "geglu", cfg.ActivationType)
		assert.Equal(t, float32(1.0), cfg.EmbeddingScale, "gemma4 does not scale embeddings")
		assert.Equal(t, []bool{true, true, true, true, true, false}, cfg.LayerIsSWA)
		assert.Equal(t, []uint32{256, 256, 256, 256, 256, 512}, cfg.LayerHeadDims)
		assert.Equal(t, []uint32{256, 256, 256, 256, 256, 128}, cfg.LayerRotaryDims)
		assert.Equal(t, float32(10000), cfg.LayerRoPEThetas[0])
		assert.InDelta(t, math.Pow(1e6, 0.25), float64(cfg.LayerRoPEThetas[5]), 1e-2)
	})
	t.Run("gemma4 E2B attends globally every fifth layer, as its pattern states", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "gemma4", "gemma4.block_count": uint32(10),
			"gemma4.embedding_length": uint32(128), "gemma4.attention.head_count": uint32(4),
			"gemma4.attention.sliding_window_pattern": []bool{true, true, true, true, false, true, true, true, true, false},
		}, nil)
		assert.Equal(t, []bool{true, true, true, true, false, true, true, true, true, false}, cfg.LayerIsSWA)
		assert.Equal(t, []uint32{256, 256, 256, 256, 512, 256, 256, 256, 256, 512}, cfg.LayerHeadDims)
		assert.Equal(t, []uint32{256, 256, 256, 256, 128, 256, 256, 256, 256, 128}, cfg.LayerRotaryDims)
		assert.InDelta(t, math.Pow(1e6, 0.25), float64(cfg.LayerRoPEThetas[4]), 1e-2)
		assert.Equal(t, float32(10000), cfg.LayerRoPEThetas[5])
	})
	t.Run("per layer input embedding without architecture promotes to gemma4", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{"llama.embedding_length_per_layer_input": uint32(64)}, nil)
		assert.Equal(t, "gemma4", cfg.Architecture)
		assert.Equal(t, uint32(64), cfg.EmbeddingLengthPerLayerInput)
	})
	t.Run("non gemma layers follow rope and sliding window metadata", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "x", "x.block_count": uint32(2), "x.attention.head_count": uint32(4),
			"x.attention.key_length": uint32(64), "x.rope.dimension_count": uint32(32),
			"x.rope.freq_base": float32(1e6), "x.attention.sliding_window": uint32(128),
		}, nil)
		assert.Equal(t, []uint32{64, 64}, cfg.LayerHeadDims)
		assert.Equal(t, []uint32{32, 32}, cfg.LayerRotaryDims)
		assert.Equal(t, []float32{1e6, 1e6}, cfg.LayerRoPEThetas)
		assert.Equal(t, []bool{true, true}, cfg.LayerIsSWA)
		assert.Equal(t, float32(1e6), cfg.RopeTheta)
	})
	t.Run("rope dimension count at or above head dim is clamped", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "x", "x.block_count": uint32(1), "x.attention.head_count": uint32(1),
			"x.attention.key_length": uint32(64), "x.rope.dimension_count": uint32(128),
		}, nil)
		assert.Equal(t, []uint32{64}, cfg.LayerRotaryDims)
		assert.Equal(t, []bool{false}, cfg.LayerIsSWA)
	})
	t.Run("shared kv start index", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "x", "x.block_count": uint32(6), "x.attention.shared_kv_layers": uint32(2),
		}, nil)
		assert.Equal(t, uint32(2), cfg.SharedKVLayers)
		assert.Equal(t, uint32(4), cfg.SharedKVLayerIndex)
		assert.Equal(t, uint32(0), cfgOf(t, map[string]any{"general.architecture": "x", "x.block_count": uint32(6)}, nil).SharedKVLayerIndex)
	})
	t.Run("explicit embedding scale overrides gemma default", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "gemma", "gemma.embedding_length": uint32(1024), "gemma.embedding_scale": float32(3),
		}, nil)
		assert.Equal(t, float32(3), cfg.EmbeddingScale)
	})
	t.Run("attention softcapping", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "x", "x.attention.attn_logit_softcapping": float32(50), "x.final_logit_softcapping": float32(30),
		}, nil)
		assert.Equal(t, float32(50), cfg.AttnSoftcapping)
		assert.Equal(t, float32(30), cfg.FinalLogitSoftcapping)
	})
	t.Run("hybrid linear attention", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture":           "qwen35",
			"qwen35.context_length":          uint32(262144),
			"qwen35.embedding_length":        uint32(2048),
			"qwen35.block_count":             uint32(2),
			"qwen35.attention.head_count":    uint32(24),
			"qwen35.attention.head_count_kv": uint32(4),
			"qwen35.feed_forward_length":     uint32(4096),
			"qwen35.full_attention_interval": uint32(4),
			"qwen35.ssm.conv_kernel":         uint32(4),
			"qwen35.ssm.group_count":         uint32(16),
			"qwen35.ssm.inner_size":          uint32(6144),
			"qwen35.ssm.state_size":          uint32(128),
			"qwen35.ssm.time_step_rank":      uint32(48),
		}, []syntheticTensor{
			{Name: "token_embd.weight", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.0.ssm_conv1d.weight", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.0.ssm_a", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.1.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
			{Name: "blk.1.attn_k.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
		})
		assert.Equal(t, "qwen35", cfg.Architecture)
		require.Len(t, cfg.LayerIsLinearAttn, 2)
		assert.True(t, cfg.LayerIsLinearAttn[0], "layer 0 has ssm_conv1d.weight")
		assert.False(t, cfg.LayerIsLinearAttn[1], "layer 1 is regular full attention")
		assert.Equal(t, uint32(4), cfg.SSMConvKernel)
		assert.Equal(t, uint32(16), cfg.SSMGroupCount)
		assert.Equal(t, uint32(6144), cfg.SSMInnerSize)
		assert.Equal(t, uint32(128), cfg.SSMStateSize)
		assert.Equal(t, uint32(48), cfg.SSMTimeStepRank)
	})
	t.Run("non hybrid architecture has no linear attention layers", func(t *testing.T) {
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "llama", "llama.context_length": uint32(4096), "llama.embedding_length": uint32(2048),
			"llama.block_count": uint32(1), "llama.attention.head_count": uint32(16),
		}, []syntheticTensor{
			{Name: "token_embd.weight", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
		})
		assert.Nil(t, cfg.LayerIsLinearAttn)
		assert.Equal(t, uint32(0), cfg.SSMStateSize)
	})
	t.Run("MTP layers are excluded from the main stack", func(t *testing.T) {
		tensorSet := []syntheticTensor{
			{Name: "token_embd.weight", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.0.ssm_conv1d.weight", Dims: []uint64{4}, Type: 0, Data: f},
			{Name: "blk.1.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
			{Name: "blk.2.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
			{Name: "blk.2.ffn_up.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
			{Name: "blk.2.nextn.eh_proj.weight", Dims: []uint64{2, 2}, Type: 0, Data: f},
			{Name: "blk.2.nextn.enorm.weight", Dims: []uint64{4}, Type: 0, Data: f},
		}
		baseMeta := func() map[string]any {
			return map[string]any{
				"general.architecture": "qwen35", "qwen35.context_length": uint32(262144),
				"qwen35.embedding_length": uint32(2048), "qwen35.block_count": uint32(3),
				"qwen35.attention.head_count": uint32(24), "qwen35.attention.head_count_kv": uint32(4),
				"qwen35.feed_forward_length": uint32(4096), "qwen35.ssm.conv_kernel": uint32(4),
				"qwen35.ssm.group_count": uint32(16), "qwen35.ssm.inner_size": uint32(6144),
				"qwen35.ssm.state_size": uint32(128), "qwen35.ssm.time_step_rank": uint32(48),
			}
		}
		t.Run("nextn_predict_layers is subtracted from the main stack depth", func(t *testing.T) {
			meta := baseMeta()
			meta["qwen35.nextn_predict_layers"] = uint32(1)
			cfg := cfgOf(t, meta, tensorSet)
			assert.Equal(t, uint32(2), cfg.BlockCount)
			assert.Equal(t, uint32(1), cfg.MTPPredictLayers)
			assert.Equal(t, uint32(3), cfg.TotalBlockCount)
			require.Len(t, cfg.LayerIsLinearAttn, 2)
		})
		t.Run("no nextn metadata leaves the block count untouched", func(t *testing.T) {
			cfg := cfgOf(t, baseMeta(), tensorSet)
			assert.Equal(t, uint32(3), cfg.BlockCount)
			assert.Equal(t, uint32(0), cfg.MTPPredictLayers)
			assert.Equal(t, cfg.BlockCount, cfg.TotalBlockCount)
		})
		t.Run("nextn_predict_layers of 0 is inert", func(t *testing.T) {
			meta := baseMeta()
			meta["qwen35.nextn_predict_layers"] = uint32(0)
			cfg := cfgOf(t, meta, tensorSet)
			assert.Equal(t, uint32(3), cfg.BlockCount)
			assert.Equal(t, uint32(0), cfg.MTPPredictLayers)
		})
		t.Run("a nonsensical nextn count is ignored rather than underflowing", func(t *testing.T) {
			for _, bogus := range []uint32{3, 4, 99} {
				meta := baseMeta()
				meta["qwen35.nextn_predict_layers"] = bogus
				cfg := cfgOf(t, meta, tensorSet)
				assert.Equal(t, uint32(3), cfg.BlockCount, "bogus count %d", bogus)
				assert.Equal(t, uint32(0), cfg.MTPPredictLayers, "bogus count %d", bogus)
			}
		})
	})
	t.Run("routed experts with sinks and a rope pattern", func(t *testing.T) {
		router := func(i string) syntheticTensor {
			return syntheticTensor{Name: "blk." + i + ".ffn_gate_inp.weight", Dims: []uint64{1}, Data: f32Bytes(1)}
		}
		cfg := cfgOf(t, map[string]any{
			"general.architecture": "flint", "flint.block_count": uint32(3), "flint.feed_forward_length": uint32(40), "flint.leading_dense_block_count": uint32(1),
			"flint.expert_count": uint32(16), "flint.expert_used_count": uint32(6), "flint.expert_feed_forward_length": uint32(8), "flint.expert_shared_feed_forward_length": uint32(24),
			"flint.expert_gating_func": uint32(2), "flint.expert_weights_norm": true, "flint.expert_weights_scale": float32(2.5),
			"flint.attention.rope_pattern": []bool{true, false, true}, "flint.attention.sliding_window_pattern": []bool{true, false, true},
		}, []syntheticTensor{router("0"), router("2"), {Name: "blk.0.attn_sinks.weight", Dims: []uint64{1}, Data: f32Bytes(1)}})
		assert.Equal(t, [4]uint32{16, 6, 8, 24}, [4]uint32{cfg.RoutedExperts, cfg.RoutedExpertsUsed, cfg.RoutedExpertFF, cfg.SharedExpertFF})
		assert.True(t, cfg.RouterSigmoid && cfg.RouterRenorm && cfg.HasAttnSinks)
		assert.Equal(t, float32(2.5), cfg.RouterScale)
		assert.Equal(t, []bool{false, false, true}, cfg.LayerIsMoE, "a leading dense block and a block without a router are dense")
		assert.Equal(t, []uint32{40, 40, 24}, cfg.LayerIntermediateDims)
		assert.Equal(t, []bool{false, true, false}, cfg.LayerNoRoPE)
		assert.Equal(t, []bool{true, false, true}, cfg.LayerIsSWA)
	})
}

func TestGGUFExtractor_Reader(t *testing.T) {
	t.Run("returns the wrapped reader", func(t *testing.T) {
		r := parseSynthetic(t, nil, nil)
		assert.Same(t, r, NewGGUFExtractor(r).Reader())
	})
}

func TestGGUFExtractor_GetModelConfig(t *testing.T) {
	t.Run("returns the computed config", func(t *testing.T) {
		ext := llamaExtractor(t)
		assert.Equal(t, ext.config, ext.GetModelConfig())
		assert.Equal(t, "llama", ext.GetModelConfig().Architecture)
	})
}

func TestGGUFExtractor_ExtractLayerWeights(t *testing.T) {
	ext := llamaExtractor(t)
	t.Run("layer 0", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(0)
		require.NoError(t, err)
		assert.Len(t, w, 2)
		assert.Contains(t, w, "blk.0.attn_q.weight")
		assert.Contains(t, w, "blk.0.attn_k.weight")
		assert.Equal(t, f32Bytes(1, 2, 3, 4), w["blk.0.attn_q.weight"])
	})
	t.Run("layer 1", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Len(t, w, 1)
		assert.Contains(t, w, "blk.1.attn_q.weight")
	})
	t.Run("out of bounds", func(t *testing.T) {
		for _, idx := range []int{-1, 2, 99} {
			_, err := ext.ExtractLayerWeights(idx)
			assert.ErrorContains(t, err, "out of bounds", "idx %d", idx)
		}
	})
	t.Run("unknown block count allows any non negative index", func(t *testing.T) {
		e := NewGGUFExtractor(parseSynthetic(t, nil, []syntheticTensor{
			{Name: "blk.7.x.weight", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)},
		}))
		w, err := e.ExtractLayerWeights(7)
		require.NoError(t, err)
		assert.Contains(t, w, "blk.7.x.weight")
	})
	t.Run("MTP layer remains extractable via total block count", func(t *testing.T) {
		e := NewGGUFExtractor(parseSynthetic(t, map[string]any{
			"general.architecture": "x", "x.block_count": uint32(3), "x.nextn_predict_layers": uint32(1),
		}, []syntheticTensor{{Name: "blk.2.nextn.enorm.weight", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)}}))
		w, err := e.ExtractLayerWeights(2)
		require.NoError(t, err)
		assert.Contains(t, w, "blk.2.nextn.enorm.weight")
	})
	t.Run("layer without tensors is empty", func(t *testing.T) {
		e := NewGGUFExtractor(parseSynthetic(t, map[string]any{"general.architecture": "x", "x.block_count": uint32(2)}, nil))
		w, err := e.ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Empty(t, w)
	})
}

func TestGGUFExtractor_GetNonLayerWeights(t *testing.T) {
	t.Run("excludes per layer tensors", func(t *testing.T) {
		w, err := llamaExtractor(t).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Len(t, w, 3)
		assert.Contains(t, w, "token_embd.weight")
		assert.Contains(t, w, "output_norm.weight")
		assert.Contains(t, w, "output.weight")
		assert.NotContains(t, w, "blk.0.attn_q.weight")
	})
	t.Run("no tensors", func(t *testing.T) {
		w, err := NewGGUFExtractor(parseSynthetic(t, nil, nil)).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Empty(t, w)
	})
	t.Run("alternate layer prefixes are treated as layers", func(t *testing.T) {
		e := NewGGUFExtractor(parseSynthetic(t, nil, []syntheticTensor{
			{Name: "model.layers.3.mlp.weight", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)},
			{Name: "lm_head.weight", Dims: []uint64{4}, Type: 0, Data: f32Bytes(1, 2, 3, 4)},
		}))
		w, err := e.GetNonLayerWeights()
		require.NoError(t, err)
		assert.Len(t, w, 1)
		assert.Contains(t, w, "lm_head.weight")
	})
}

func Test_parseLayerIndex(t *testing.T) {
	cases := []struct {
		name   string
		in     string
		idx    int
		wantOK bool
	}{
		{"blk prefix", "blk.42.attn_v.weight", 42, true},
		{"layers prefix", "model.layers.12.mlp.weight", 12, true},
		{"layer prefix", "layer.5.norm", 5, true},
		{"h prefix", "transformer.h.7.attn", 7, true},
		{"index as last element is ignored", "blk.0", 0, true},
		{"non layer tensor", "token_embd.weight", -1, false},
		{"non numeric index", "blk.x.weight", -1, false},
		{"prefix without index", "blk", -1, false},
		{"empty", "", -1, false},
		{"first matching prefix wins", "blk.1.layers.2.w", 1, true},
		{"skips non numeric then matches later", "blk.x.layers.4.w", 4, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			idx, ok := parseLayerIndex(tc.in)
			assert.Equal(t, tc.wantOK, ok)
			assert.Equal(t, tc.idx, idx)
		})
	}
}

func TestGGUFExtractor_GetTensorInfo(t *testing.T) {
	ext := llamaExtractor(t)
	t.Run("existing tensor", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("token_embd.weight")
		require.True(t, ok)
		assert.Equal(t, "token_embd.weight", info.Name)
		assert.Equal(t, []uint64{4}, info.Dims)
		assert.Equal(t, uint32(0), info.Type)
		assert.Equal(t, uint64(16), info.SizeInBytes)
		assert.Equal(t, f32Bytes(1, 2, 3, 4), info.Data)
	})
	t.Run("offset is preserved", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("output_norm.weight")
		require.True(t, ok)
		assert.Equal(t, uint64(16), info.Offset)
	})
	t.Run("missing tensor", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("nonexistent")
		assert.False(t, ok)
		assert.Equal(t, formats.TensorInfo{}, info)
	})
}

func Test_readInklingConfig(t *testing.T) {
	meta := func(more map[string]any) map[string]any {
		m := map[string]any{
			"general.architecture": "inkling2", "inkling2.block_count": uint32(2), "inkling2.embedding_length": uint32(64),
			"inkling2.attention.head_count": []uint32{4, 8}, "inkling2.attention.head_count_kv": []uint32{2, 4}, "inkling2.attention.key_length": uint32(16),
			"inkling2.vocab_size": uint32(128), "inkling2.vocab_size_unpadded": uint32(100),
			"inkling2.expert_count": uint32(4), "inkling2.expert_used_count": uint32(2), "inkling2.expert_feed_forward_length": uint32(96),
			"inkling2.attn_res.block_size": uint32(6), "inkling2.shortconv.l_cache": uint32(4), "inkling2.attention.relative_length": uint32(12),
			"inkling2.attention.relative_extent": uint32(1024), "inkling2.attention.qk_clip": float32(1.5), "inkling2.attention.relative_clip": float32(2.5),
			"inkling2.attention.log_scale_floor": uint32(3), "inkling2.attention.log_scale_alpha": float32(0.25),
			"inkling2.activation.situ_beta": float32(5), "inkling2.activation.situ_linear_beta": float32(7),
		}
		for k, v := range more {
			m[k] = v
		}
		return m
	}
	want := formats.InklingConfig{
		BlockSize: 6, ConvKernel: 4, RelLength: 12, RelExtent: 1024, QKClip: 1.5, RelClip: 2.5, LogFloor: 3, LogAlpha: 0.25,
		SituBeta: 5, SituLinBeta: 7, VocabPadded: 128, VocabUnpadded: 100,
	}
	t.Run("reads every key", func(t *testing.T) {
		assert.Equal(t, &want, readInklingConfig(parseSynthetic(t, meta(nil), nil), "inkling2"))
	})
	t.Run("accepts the log scale floor as a float", func(t *testing.T) {
		c := want
		c.LogFloor = 0.5
		assert.Equal(t, &c, readInklingConfig(parseSynthetic(t, meta(map[string]any{"inkling2.attention.log_scale_floor": float32(0.5)}), nil), "inkling2"))
	})
	t.Run("reads the looped core", func(t *testing.T) {
		c := want
		c.Loop, c.LoopStart, c.LoopEnd, c.LoopPass, c.GateRank = true, 1, 2, 3, 8
		assert.Equal(t, &c, readInklingConfig(parseSynthetic(t, meta(map[string]any{
			"inkling2.loop.start": uint32(1), "inkling2.loop.end": uint32(2), "inkling2.loop.count": uint32(3), "inkling2.loop.gate_rank": uint32(8),
		}), nil), "inkling2"))
	})
	t.Run("shapes the model config", func(t *testing.T) {
		matrix := func(name string, rows int) syntheticTensor {
			return syntheticTensor{Name: name, Dims: []uint64{64, uint64(rows)}, Data: make([]byte, 4*64*rows)}
		}
		cfg := cfgOf(t, meta(nil), []syntheticTensor{ // the projections state the heads: rows / 16
			matrix("blk.0.attn_q.weight", 64), matrix("blk.0.attn_k.weight", 32), matrix("blk.1.attn_q.weight", 128), matrix("blk.1.attn_k.weight", 64),
		})
		assert.Equal(t, &want, cfg.Inkling)
		assert.Equal(t, uint32(100), cfg.VocabularySize, "the real vocabulary, not the padded rows")
		assert.Equal(t, [2]uint32{4, 2}, [2]uint32{cfg.HeadCount, cfg.KVHeadCount}, "the heads of the first layer")
		assert.Equal(t, []uint32{4, 8}, cfg.LayerHeadCounts)
		assert.Equal(t, []uint32{2, 4}, cfg.LayerKVHeadCounts)
		assert.True(t, cfg.RouterSigmoid && cfg.RouterRenorm)
		assert.Equal(t, uint32(96), cfg.IntermediateDim)
		assert.Equal(t, []uint32{96, 96}, cfg.LayerIntermediateDims)
	})
}
