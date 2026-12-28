package safetensors

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors/mocks"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// llamaTensors is a small llama-style checkpoint (dim 128, vocab 50, 2 layers).
func llamaTensors() map[string]synthTensor {
	return map[string]synthTensor{
		"model.embed_tokens.weight":              f32Zeros(50, 128),
		"model.norm.weight":                      f32Zeros(128),
		"lm_head.weight":                         f32Zeros(50, 128),
		"model.layers.0.input_layernorm.weight":  f32Zeros(128),
		"model.layers.0.self_attn.q_proj.weight": f32Zeros(128, 128),
		"model.layers.0.self_attn.k_proj.weight": f32Zeros(128, 128),
		"model.layers.0.mlp.gate_proj.weight":    f32Zeros(256, 128),
		"model.layers.1.input_layernorm.weight":  f32Zeros(128),
		"model.layers.1.self_attn.q_proj.weight": f32Zeros(128, 128),
		"model.layers.1.mlp.gate_proj.weight":    f32Zeros(256, 128),
	}
}

func readerFor(t *testing.T, tensors map[string]synthTensor) *Reader {
	t.Helper()
	r, err := ParseBytes(createSyntheticSafetensors(t, tensors))
	require.NoError(t, err)
	t.Cleanup(func() { r.Close() })
	return r
}

// extractorWithConfig writes config.json next to a safetensors file and builds an extractor.
func extractorWithConfig(t *testing.T, cfgJSON string, tensors map[string]synthTensor) *SafetensorsExtractor {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644))
	p := writeSafetensorsFile(t, dir, "model.safetensors", tensors)
	r, err := ParseFile(p)
	require.NoError(t, err)
	t.Cleanup(func() { r.Close() })
	return NewSafetensorsExtractor(r)
}

func TestNewSafetensorsExtractor(t *testing.T) {
	t.Run("maps tensors and config", func(t *testing.T) {
		ext := NewSafetensorsExtractor(readerFor(t, llamaTensors()))
		require.NotNil(t, ext)
		assert.Contains(t, ext.mappedTensors, "token_embd.weight")
		assert.Equal(t, uint32(2), ext.config.BlockCount)
	})
	t.Run("nil provider", func(t *testing.T) {
		ext := NewSafetensorsExtractor(nil)
		require.NotNil(t, ext)
		assert.Empty(t, ext.mappedTensors)
		assert.Equal(t, "llama", ext.config.Architecture)
	})
}

func TestSafetensorsExtractor_GetModelConfig(t *testing.T) {
	t.Run("inferred from tensors", func(t *testing.T) {
		cfg := NewSafetensorsExtractor(readerFor(t, llamaTensors())).GetModelConfig()
		assert.Equal(t, uint32(50), cfg.VocabularySize)
		assert.Equal(t, uint32(128), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
		assert.Equal(t, "llama", cfg.Architecture)
	})
	t.Run("from config.json", func(t *testing.T) {
		ext := extractorWithConfig(t, `{"model_type":"llama","hidden_size":64,"num_hidden_layers":3}`, llamaTensors())
		cfg := ext.GetModelConfig()
		assert.Equal(t, uint32(64), cfg.EmbeddingDim)
		assert.Equal(t, uint32(3), cfg.BlockCount)
	})
	t.Run("Qwen2.5-VL has the architecture name of its GGUF", func(t *testing.T) {
		ext := extractorWithConfig(t, `{"model_type":"qwen2_5_vl","hidden_size":64,"num_hidden_layers":3}`, llamaTensors())
		assert.Equal(t, "qwen2vl", ext.GetModelConfig().Architecture)
	})
}

func TestSafetensorsExtractor_GetMappedTensors(t *testing.T) {
	t.Run("llama names", func(t *testing.T) {
		m := NewSafetensorsExtractor(readerFor(t, llamaTensors())).GetMappedTensors()
		for _, k := range []string{"token_embd.weight", "output_norm.weight", "output.weight",
			"blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.1.attn_q.weight"} {
			assert.Contains(t, m, k)
		}
		assert.Equal(t, "model.layers.0.self_attn.q_proj.weight", m["blk.0.attn_q.weight"].Name)
	})
	t.Run("nil provider", func(t *testing.T) {
		assert.Empty(t, NewSafetensorsExtractor(nil).GetMappedTensors())
	})
}

func TestSafetensorsExtractor_GetTensorInfo(t *testing.T) {
	ext := NewSafetensorsExtractor(readerFor(t, llamaTensors()))
	t.Run("mapped name", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("blk.0.attn_q.weight")
		require.True(t, ok)
		assert.Equal(t, "model.layers.0.self_attn.q_proj.weight", info.Name)
	})
	t.Run("raw name via provider", func(t *testing.T) {
		info, ok := ext.GetTensorInfo("model.embed_tokens.weight")
		require.True(t, ok)
		assert.Equal(t, "model.embed_tokens.weight", info.Name)
	})
	t.Run("unknown", func(t *testing.T) {
		_, ok := ext.GetTensorInfo("nope")
		assert.False(t, ok)
	})
	t.Run("nil provider", func(t *testing.T) {
		_, ok := NewSafetensorsExtractor(nil).GetTensorInfo("x")
		assert.False(t, ok)
	})
}

func TestSafetensorsExtractor_ExtractLayerWeights(t *testing.T) {
	ext := NewSafetensorsExtractor(readerFor(t, llamaTensors()))
	t.Run("mapped layer", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(0)
		require.NoError(t, err)
		assert.Len(t, w, 4)
		assert.Contains(t, w, "blk.0.attn_q.weight")
		assert.Len(t, w["blk.0.attn_q.weight"], 128*128*4)
	})
	t.Run("second layer", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Len(t, w, 3)
	})
	t.Run("layer index does not prefix-match other layers", func(t *testing.T) {
		tensors := map[string]synthTensor{}
		for _, i := range []string{"1", "10"} {
			tensors["model.layers."+i+".input_layernorm.weight"] = f32Zeros(4)
		}
		w, err := NewSafetensorsExtractor(readerFor(t, tensors)).ExtractLayerWeights(1)
		require.NoError(t, err)
		assert.Len(t, w, 1)
	})
	t.Run("missing layer", func(t *testing.T) {
		w, err := ext.ExtractLayerWeights(99)
		assert.NoError(t, err)
		assert.Empty(t, w)
	})
	t.Run("raw fallback for unmapped tensors", func(t *testing.T) {
		e := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.layers.3.custom.weight": f32Zeros(2),
			"transformer.h.3.other.weight": f32Zeros(3),
			"layers.3.third.weight":        f32Zeros(1),
			"model.layers.4.custom.weight": f32Zeros(2),
		}))
		w, err := e.ExtractLayerWeights(3)
		require.NoError(t, err)
		assert.Len(t, w, 3)
		assert.Contains(t, w, "model.layers.3.custom.weight")
		assert.Len(t, w["transformer.h.3.other.weight"], 12)
	})
	t.Run("nil provider", func(t *testing.T) {
		w, err := NewSafetensorsExtractor(nil).ExtractLayerWeights(0)
		assert.NoError(t, err)
		assert.Empty(t, w)
	})
}

func TestSafetensorsExtractor_GetNonLayerWeights(t *testing.T) {
	t.Run("mapped", func(t *testing.T) {
		w, err := NewSafetensorsExtractor(readerFor(t, llamaTensors())).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Len(t, w, 3)
		assert.Contains(t, w, "token_embd.weight")
		assert.Contains(t, w, "output_norm.weight")
		assert.Contains(t, w, "output.weight")
	})
	t.Run("raw fallback via provider", func(t *testing.T) {
		p := mocks.NewMockTensorProvider(t)
		p.EXPECT().TensorNames().Return(nil)
		p.EXPECT().GetTensorInfo("model.embed_tokens.weight").Return(formats.TensorInfo{Name: "e", Data: []byte{1}}, true).Maybe()
		p.EXPECT().GetTensorInfo("lm_head.weight").Return(formats.TensorInfo{Name: "h", Data: []byte{2}}, true).Maybe()
		p.EXPECT().GetTensorInfo(mock.Anything).Return(formats.TensorInfo{}, false).Maybe()
		w, err := NewSafetensorsExtractor(p).GetNonLayerWeights()
		require.NoError(t, err)
		assert.Equal(t, []byte{1}, w["model.embed_tokens.weight"])
		assert.Equal(t, []byte{2}, w["lm_head.weight"])
	})
	t.Run("nil provider", func(t *testing.T) {
		w, err := NewSafetensorsExtractor(nil).GetNonLayerWeights()
		assert.NoError(t, err)
		assert.Empty(t, w)
	})
}

func TestSafetensorsExtractor_populateMappedTensors(t *testing.T) {
	t.Run("gemma per-layer and norm tensors", func(t *testing.T) {
		m := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.language_model.embed_tokens_per_layer.weight":            f32Zeros(2, 2),
			"model.language_model.layers.0.post_attention_layernorm.weight": f32Zeros(2),
			"model.language_model.layers.0.self_attn.q_norm.weight":         f32Zeros(2),
			"model.language_model.layers.0.laurel.linear_left.weight":       f32Zeros(2, 2),
		})).GetMappedTensors()
		assert.Contains(t, m, "per_layer_token_embd.weight")
		assert.Contains(t, m, "blk.0.post_attention_norm.weight")
		assert.Contains(t, m, "blk.0.attn_q_norm.weight")
		assert.Contains(t, m, "blk.0.laurel_left.weight")
	})
	t.Run("bert tensors keep attention and ffn outputs distinct", func(t *testing.T) {
		m := NewSafetensorsExtractor(readerFor(t, bertTensors())).GetMappedTensors()
		attnOut := m["blk.0.attn_output.weight"]
		ffnDown := m["blk.0.ffn_down.weight"]
		assert.Equal(t, uint64(8*8*4), attnOut.SizeInBytes)
		assert.Equal(t, uint64(8*16*4), ffnDown.SizeInBytes)
		assert.Equal(t, "bert.encoder.layer.0.attention.output.LayerNorm.weight", m["blk.0.attn_output_norm.weight"].Name)
		assert.Equal(t, "bert.encoder.layer.0.output.LayerNorm.weight", m["blk.0.ffn_output_norm.weight"].Name)
		for _, k := range []string{"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
			"blk.0.ffn_intermediate.weight", "token_embd.weight", "position_embd.weight",
			"token_type_embd.weight", "embd_norm.weight", "embd_norm.bias", "pooler_dense.weight", "pooler_dense.bias"} {
			assert.Contains(t, m, k)
		}
	})
	t.Run("vision and audio towers are skipped", func(t *testing.T) {
		m := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.vision_tower.layers.0.self_attn.q_proj.weight": f32Zeros(2, 2),
			"model.audio_tower.layers.0.self_attn.q_proj.weight":  f32Zeros(2, 2),
			"visual.layers.0.self_attn.q_proj.weight":             f32Zeros(2, 2),
			"model.layers.0.self_attn.q_proj.weight":              f32Zeros(2, 2),
		})).GetMappedTensors()
		require.Len(t, m, 1)
		assert.Equal(t, "model.layers.0.self_attn.q_proj.weight", m["blk.0.attn_q.weight"].Name)
	})
	t.Run("language_model tensors win over plain ones", func(t *testing.T) {
		for i := 0; i < 5; i++ {
			m := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
				"embed_tokens.weight":                      f32Zeros(2, 2),
				"model.language_model.embed_tokens.weight": f32Zeros(3, 2),
			})).GetMappedTensors()
			assert.Equal(t, "model.language_model.embed_tokens.weight", m["token_embd.weight"].Name)
		}
	})
	t.Run("unmapped tensors are ignored", func(t *testing.T) {
		m := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{"something.else": f32Zeros(1)})).GetMappedTensors()
		assert.Empty(t, m)
	})
	t.Run("name listed without info is skipped", func(t *testing.T) {
		p := mocks.NewMockTensorProvider(t)
		p.EXPECT().TensorNames().Return([]string{"model.norm.weight"})
		p.EXPECT().GetTensorInfo("model.norm.weight").Return(formats.TensorInfo{}, false).Once()
		p.EXPECT().GetTensorInfo(mock.Anything).Return(formats.TensorInfo{}, false).Maybe()
		assert.Empty(t, NewSafetensorsExtractor(p).GetMappedTensors())
	})
	t.Run("nil provider", func(t *testing.T) {
		e := &SafetensorsExtractor{mappedTensors: map[string]formats.TensorInfo{}}
		e.populateMappedTensors()
		assert.Empty(t, e.mappedTensors)
	})
}

func bertTensors() map[string]synthTensor {
	return map[string]synthTensor{
		"bert.embeddings.word_embeddings.weight":                 f32Zeros(30, 8),
		"bert.embeddings.position_embeddings.weight":             f32Zeros(10, 8),
		"bert.embeddings.token_type_embeddings.weight":           f32Zeros(2, 8),
		"bert.embeddings.LayerNorm.weight":                       f32Zeros(8),
		"bert.embeddings.LayerNorm.bias":                         f32Zeros(8),
		"bert.encoder.layer.0.attention.self.query.weight":       f32Zeros(8, 8),
		"bert.encoder.layer.0.attention.self.key.weight":         f32Zeros(8, 8),
		"bert.encoder.layer.0.attention.self.value.weight":       f32Zeros(8, 8),
		"bert.encoder.layer.0.attention.output.dense.weight":     f32Zeros(8, 8),
		"bert.encoder.layer.0.attention.output.LayerNorm.weight": f32Zeros(8),
		"bert.encoder.layer.0.intermediate.dense.weight":         f32Zeros(16, 8),
		"bert.encoder.layer.0.output.dense.weight":               f32Zeros(8, 16),
		"bert.encoder.layer.0.output.LayerNorm.weight":           f32Zeros(8),
		"bert.pooler.dense.weight":                               f32Zeros(8, 8),
		"bert.pooler.dense.bias":                                 f32Zeros(8),
	}
}

func TestSafetensorsExtractor_extractConfig(t *testing.T) {
	t.Run("gemma4 config.json", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{
			"model_type": "gemma4", "hidden_size": 2048, "num_hidden_layers": 16,
			"num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
			"global_head_dim": 512, "intermediate_size": 8192, "vocab_size": 256000,
			"max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
			"final_logit_softcapping": 30.0, "sliding_window": 4096, "num_kv_shared_layers": 2
		}`, llamaTensors()).GetModelConfig()
		assert.Equal(t, "gemma4", cfg.Architecture)
		assert.Equal(t, uint32(2048), cfg.EmbeddingDim)
		assert.Equal(t, uint32(16), cfg.BlockCount)
		assert.Equal(t, uint32(16), cfg.HeadCount)
		assert.Equal(t, uint32(4), cfg.KVHeadCount)
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, uint32(512), cfg.GlobalHeadDim)
		assert.Equal(t, uint32(8192), cfg.IntermediateDim)
		assert.Equal(t, uint32(256000), cfg.VocabularySize)
		assert.Equal(t, uint32(8192), cfg.ContextLength)
		assert.Equal(t, float32(1e-6), cfg.RMSNormEPS)
		assert.Equal(t, float32(1000000.0), cfg.RopeTheta)
		assert.Equal(t, float32(30.0), cfg.FinalLogitSoftcapping)
		assert.Equal(t, uint32(4096), cfg.SlidingWindow)
		assert.Equal(t, uint32(2), cfg.SharedKVLayers)
		assert.Equal(t, uint32(14), cfg.SharedKVLayerIndex)
		assert.Len(t, cfg.LayerIsSWA, 16)
	})
	t.Run("gemma3n architecture and text_config", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"architectures":["Gemma3nForConditionalGeneration"],
			"text_config":{"hidden_size":32,"num_hidden_layers":2}}`, llamaTensors()).GetModelConfig()
		assert.Equal(t, "gemma4", cfg.Architecture)
		assert.Equal(t, uint32(32), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
	})
	t.Run("an a2d model type is a block-diffusion model of the base architecture", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"a2d-qwen3","hidden_size":32}`, llamaTensors()).GetModelConfig()
		assert.True(t, cfg.BlockDiffusion)
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, uint32(32), cfg.EmbeddingDim)
	})
	t.Run("an autoregressive model type is not block diffusion", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"qwen3"}`, llamaTensors()).GetModelConfig()
		assert.False(t, cfg.BlockDiffusion)
	})
	t.Run("plain gemma", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"gemma2"}`, llamaTensors()).GetModelConfig()
		assert.Equal(t, "gemma", cfg.Architecture)
	})
	t.Run("head dim derived from hidden size and heads", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"hidden_size":96,"num_attention_heads":8}`, llamaTensors()).GetModelConfig()
		assert.Equal(t, uint32(12), cfg.HeadDim)
	})
	t.Run("defaults when config.json is sparse", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{}`, llamaTensors()).GetModelConfig()
		assert.Equal(t, "llama", cfg.Architecture)
		assert.Equal(t, uint32(2048), cfg.ContextLength)
		assert.Equal(t, float32(1e-5), cfg.RMSNormEPS)
		assert.Equal(t, float32(10000), cfg.RopeTheta)
		assert.Equal(t, float32(1), cfg.ScalingFactor)
	})
	t.Run("invalid config.json falls back to tensor inference", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{not json`, llamaTensors()).GetModelConfig()
		assert.Equal(t, uint32(128), cfg.EmbeddingDim)
		assert.Equal(t, uint32(2), cfg.BlockCount)
	})
	t.Run("bert config", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"bert","architectures":["BertModel"],
			"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16,
			"vocab_size":30,"max_position_embeddings":10,"type_vocab_size":2,"layer_norm_eps":1e-12}`,
			bertTensors()).GetModelConfig()
		assert.Equal(t, "bert", cfg.Architecture)
		assert.Equal(t, uint32(2), cfg.TypeVocabSize)
		assert.Equal(t, float32(1e-12), cfg.LayerNormEPS)
		assert.Equal(t, uint32(4), cfg.HeadDim)
		assert.Equal(t, uint32(0), cfg.PositionIDOffset)
	})
	t.Run("bert defaults LayerNormEPS", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"bert"}`, bertTensors()).GetModelConfig()
		assert.Equal(t, float32(1e-12), cfg.LayerNormEPS)
	})
	t.Run("explicit layer_norm_eps wins for bert", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"bert","layer_norm_eps":1e-5}`, bertTensors()).GetModelConfig()
		assert.Equal(t, float32(1e-5), cfg.LayerNormEPS)
	})
	t.Run("deberta config", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"deberta-v2","relative_attention":true,
			"position_buckets":256,"pos_att_type":"c2p|p2c","share_att_key":true,
			"norm_rel_ebd":"layer_norm"}`, bertTensors()).GetModelConfig()
		assert.Equal(t, "deberta", cfg.Architecture)
		assert.True(t, cfg.RelativeAttention)
		assert.Equal(t, uint32(256), cfg.PositionBuckets)
		assert.True(t, cfg.PosAttTypeC2P)
		assert.True(t, cfg.PosAttTypeP2C)
		assert.True(t, cfg.ShareAttKey)
		assert.True(t, cfg.PositionBiasedInput)
		assert.True(t, cfg.NormRelEmbeddings)
		assert.Equal(t, float32(1e-12), cfg.LayerNormEPS)
	})
	t.Run("deberta flags default off", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"deberta","position_biased_input":false,"pos_att_type":"c2p"}`, bertTensors()).GetModelConfig()
		assert.False(t, cfg.RelativeAttention)
		assert.False(t, cfg.PositionBiasedInput)
		assert.True(t, cfg.PosAttTypeC2P)
		assert.False(t, cfg.PosAttTypeP2C)
		assert.False(t, cfg.NormRelEmbeddings)
	})
	t.Run("roberta position offset and lookahead", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"xlm-roberta","num_hidden_layers":4,
			"pad_token_id":1,"lookahead":8,"lookahead_split_layers":2}`, bertTensors()).GetModelConfig()
		assert.Equal(t, "bert", cfg.Architecture)
		assert.Equal(t, uint32(2), cfg.PositionIDOffset)
		assert.True(t, cfg.HasLookaheadMask)
		assert.Equal(t, uint32(4), cfg.EffectiveLookahead)
	})
	t.Run("roberta defaults pad id and divides by block count", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"roberta","num_hidden_layers":4,"lookahead":8}`, bertTensors()).GetModelConfig()
		assert.Equal(t, uint32(2), cfg.PositionIDOffset)
		assert.Equal(t, uint32(2), cfg.EffectiveLookahead)
	})
	t.Run("custom pad token id", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"roberta","pad_token_id":5}`, bertTensors()).GetModelConfig()
		assert.Equal(t, uint32(6), cfg.PositionIDOffset)
		assert.False(t, cfg.HasLookaheadMask)
	})
	t.Run("plain bert has no position offset", func(t *testing.T) {
		cfg := extractorWithConfig(t, `{"model_type":"bert","pad_token_id":0,"lookahead":3}`, bertTensors()).GetModelConfig()
		assert.Equal(t, uint32(0), cfg.PositionIDOffset)
		assert.False(t, cfg.HasLookaheadMask)
	})
	t.Run("inference: heads, kv heads and intermediate from shapes", func(t *testing.T) {
		tensors := llamaTensors()
		tensors["model.layers.0.self_attn.k_proj.weight"] = f32Zeros(64, 128)
		cfg := NewSafetensorsExtractor(readerFor(t, tensors)).GetModelConfig()
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, uint32(1), cfg.HeadCount)
		assert.Equal(t, uint32(0), cfg.KVHeadCount)
		assert.Equal(t, uint32(256), cfg.IntermediateDim)
	})
	t.Run("inference: transposed projection shapes", func(t *testing.T) {
		cfg := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.embed_tokens.weight":              f32Zeros(50, 64),
			"model.layers.0.self_attn.q_proj.weight": f32Zeros(64, 192),
			"model.layers.0.mlp.gate_proj.weight":    f32Zeros(64, 160),
		})).GetModelConfig()
		assert.Equal(t, uint32(64), cfg.HeadDim)
		assert.Equal(t, uint32(3), cfg.HeadCount)
		assert.Equal(t, uint32(160), cfg.IntermediateDim)
	})
	t.Run("inference: fallbacks without attention tensors", func(t *testing.T) {
		cfg := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.embed_tokens.weight": f32Zeros(50, 96),
		})).GetModelConfig()
		assert.Equal(t, uint32(32), cfg.HeadCount)
		assert.Equal(t, uint32(128), cfg.HeadDim)
		assert.Equal(t, uint32(32), cfg.KVHeadCount)
		assert.Equal(t, uint32(256), cfg.IntermediateDim)
		assert.Equal(t, uint32(0), cfg.BlockCount)
	})
	t.Run("inference: block count from raw names when nothing mapped", func(t *testing.T) {
		cfg := NewSafetensorsExtractor(readerFor(t, map[string]synthTensor{
			"model.layers.6.custom.weight": f32Zeros(1),
		})).GetModelConfig()
		assert.Equal(t, uint32(7), cfg.BlockCount)
	})
	t.Run("inference: embedding from raw names when unmapped", func(t *testing.T) {
		p := mocks.NewMockTensorProvider(t)
		p.EXPECT().TensorNames().Return(nil)
		p.EXPECT().GetTensorInfo("model.embed_tokens.weight").Return(formats.TensorInfo{Dims: []uint64{10, 20}}, true)
		cfg := NewSafetensorsExtractor(p).GetModelConfig()
		assert.Equal(t, uint32(10), cfg.VocabularySize)
		assert.Equal(t, uint32(20), cfg.EmbeddingDim)
	})
}

func TestHfConfigJSON_check(t *testing.T) {
	t.Run("unset and negative values", func(t *testing.T) {
		assert.NoError(t, (&hfConfigJSON{HiddenSize: 768, PositionBuckets: -1}).check())
	})
	t.Run("size too large", func(t *testing.T) {
		assert.ErrorContains(t, (&hfConfigJSON{VocabSize: math.MaxInt32 + 1}).check(), "too large")
	})
	t.Run("optional value too large", func(t *testing.T) {
		pad := math.MaxInt32 + 1
		assert.ErrorContains(t, (&hfConfigJSON{PadTokenID: &pad}).check(), "too large")
	})
}

func Test_isBertFamilyModelType(t *testing.T) {
	cases := []struct {
		name  string
		mt    string
		archs []string
		want  bool
	}{
		{"bert", "bert", nil, true},
		{"uppercase", "BERT", nil, true},
		{"nomic", "nomic_bert", nil, true},
		{"substring", "gte-large", nil, true},
		{"arch only", "", []string{"XLMRobertaModel"}, true},
		{"subword xlm arch", "", []string{"SubwordXLMForTokenClassification"}, true},
		{"llama", "llama", []string{"LlamaForCausalLM"}, false},
		{"empty", "", nil, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, isBertFamilyModelType(c.mt, c.archs))
		})
	}
}

func Test_isRobertaFamilyModelType(t *testing.T) {
	cases := []struct {
		name  string
		mt    string
		archs []string
		want  bool
	}{
		{"roberta", "roberta", nil, true},
		{"xlm-roberta", "xlm-roberta", nil, true},
		{"camembert", "CamemBERT", nil, true},
		{"sat", "xlm-token", nil, true},
		{"arch only", "", []string{"CamembertModel"}, true},
		{"subword xlm arch", "", []string{"SubwordXLMForTokenClassification"}, true},
		{"plain bert", "bert", nil, false},
		{"nomic", "nomic_bert", []string{"NomicBertModel"}, false},
		{"empty", "", nil, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, isRobertaFamilyModelType(c.mt, c.archs))
		})
	}
}

func Test_isDebertaFamilyModelType(t *testing.T) {
	t.Run("model type", func(t *testing.T) { assert.True(t, isDebertaFamilyModelType("deberta-v2", nil)) })
	t.Run("uppercase", func(t *testing.T) { assert.True(t, isDebertaFamilyModelType("DeBERTa", nil)) })
	t.Run("architecture", func(t *testing.T) {
		assert.True(t, isDebertaFamilyModelType("", []string{"DebertaV2Model"}))
	})
	t.Run("bert is not deberta", func(t *testing.T) { assert.False(t, isDebertaFamilyModelType("bert", []string{"BertModel"})) })
	t.Run("empty", func(t *testing.T) { assert.False(t, isDebertaFamilyModelType("", nil)) })
}

func Test_populateGemma4LayerRoPE(t *testing.T) {
	// types is the layer_types of n layers where every period-th one is global.
	types := func(n, period int) []string {
		out := make([]string, n)
		for i := range out {
			out[i] = "sliding_attention"
			if (i+1)%period == 0 {
				out[i] = "full_attention"
			}
		}
		return out
	}
	globalTheta := float32(math.Pow(1000000.0, 0.25))
	for _, period := range []int{6, 5} {
		t.Run(fmt.Sprintf("a period-%d stack follows its layer types", period), func(t *testing.T) {
			cfg := formats.ModelConfig{BlockCount: 12}
			populateGemma4LayerRoPE(&cfg, types(12, period))
			require.Len(t, cfg.LayerHeadDims, 12)
			require.Len(t, cfg.LayerRotaryDims, 12)
			require.Len(t, cfg.LayerRoPEThetas, 12)
			require.Len(t, cfg.LayerIsSWA, 12)
			for i := 0; i < 12; i++ {
				if (i+1)%period == 0 {
					assert.Equal(t, uint32(512), cfg.LayerHeadDims[i], "layer %d", i)
					assert.Equal(t, uint32(128), cfg.LayerRotaryDims[i], "layer %d", i)
					assert.Equal(t, globalTheta, cfg.LayerRoPEThetas[i], "layer %d", i)
					assert.False(t, cfg.LayerIsSWA[i], "layer %d", i)
				} else {
					assert.Equal(t, uint32(256), cfg.LayerHeadDims[i], "layer %d", i)
					assert.Equal(t, uint32(256), cfg.LayerRotaryDims[i], "layer %d", i)
					assert.Equal(t, float32(10000), cfg.LayerRoPEThetas[i], "layer %d", i)
					assert.True(t, cfg.LayerIsSWA[i], "layer %d", i)
				}
			}
		})
	}
	t.Run("zero layers", func(t *testing.T) {
		var c formats.ModelConfig
		populateGemma4LayerRoPE(&c, nil)
		assert.Empty(t, c.LayerHeadDims)
	})
}

func scaleTensor(v float32) synthTensor {
	return synthTensor{Dtype: "F32", Shape: []uint64{1}, Raw: f32Bytes(v)}
}

func TestSafetensorsExtractor_populateLayerOutputScales(t *testing.T) {
	t.Run("zero block count", func(t *testing.T) {
		e := NewSafetensorsExtractor(nil)
		cfg := formats.ModelConfig{}
		e.populateLayerOutputScales(&cfg)
		assert.Nil(t, cfg.LayerOutputScales)
	})
	t.Run("no scale tensors", func(t *testing.T) {
		e := NewSafetensorsExtractor(readerFor(t, llamaTensors()))
		assert.Nil(t, e.config.LayerOutputScales)
	})
	t.Run("scales read, missing layers default to one", func(t *testing.T) {
		tensors := llamaTensors()
		tensors["model.layers.0.layer_scalar"] = scaleTensor(0.5)
		e := NewSafetensorsExtractor(readerFor(t, tensors))
		assert.Equal(t, []float32{0.5, 1}, e.config.LayerOutputScales)
	})
	t.Run("out of range value is replaced by one", func(t *testing.T) {
		tensors := llamaTensors()
		tensors["model.layers.0.layer_scalar"] = scaleTensor(20)
		tensors["model.layers.1.layer_scalar"] = scaleTensor(-1)
		e := NewSafetensorsExtractor(readerFor(t, tensors))
		assert.Equal(t, []float32{1, 1}, e.config.LayerOutputScales)
	})
	t.Run("undequantizable scale is ignored", func(t *testing.T) {
		tensors := llamaTensors()
		tensors["model.layers.0.layer_scalar"] = synthTensor{Dtype: "F8_E4M3", Shape: []uint64{1}, Raw: []byte{1}}
		e := NewSafetensorsExtractor(readerFor(t, tensors))
		assert.Nil(t, e.config.LayerOutputScales)
	})
	t.Run("explicit config", func(t *testing.T) {
		tensors := llamaTensors()
		tensors["model.layers.1.layer_scalar"] = scaleTensor(2)
		e := NewSafetensorsExtractor(readerFor(t, tensors))
		cfg := formats.ModelConfig{BlockCount: 3}
		e.populateLayerOutputScales(&cfg)
		assert.Equal(t, []float32{1, 2, 1}, cfg.LayerOutputScales)
	})
}

func Test_parseSafetensorsLayerIndex(t *testing.T) {
	cases := []struct {
		name string
		in   string
		idx  int
		ok   bool
	}{
		{"llama", "model.layers.3.self_attn.q_proj.weight", 3, true},
		{"gpt2", "transformer.h.7.attn.c_attn.weight", 7, true},
		{"bert", "bert.encoder.layer.2.output.dense.weight", 2, true},
		{"gguf style", "blk.5.attn_q.weight", 5, true},
		{"double digit", "model.layers.12.mlp.up_proj.weight", 12, true},
		{"no layer", "model.embed_tokens.weight", -1, false},
		{"non numeric", "model.layers.abc.weight", -1, false},
		{"marker at end", "model.layers", -1, false},
		{"vision tower", "model.vision_tower.layers.0.q.weight", -1, false},
		{"audio tower", "model.audio_tower.layers.0.q.weight", -1, false},
		{"visual prefix", "visual.layers.0.q.weight", -1, false},
		{"visual infix", "model.visual.layers.0.q.weight", -1, false},
		{"empty", "", -1, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			idx, ok := parseSafetensorsLayerIndex(c.in)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.idx, idx)
		})
	}
}
