package gguf

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core/formats"
)

func TestApplyNemoChonk(t *testing.T) {
	r := &Reader{metadata: map[string]MetadataValue{}, tensors: map[string]TensorInfo{
		"blk.0.ffn_norm.weight": {}, "blk.0.ssm_beta.weight": {Dims: []uint64{64, 12}}, "blk.1.ffn_norm.weight": {},
	}}
	for k, v := range map[string]any{
		"attention.head_count_kv": []any{uint32(0), uint32(1), uint32(0)}, "feed_forward_length": []any{uint32(96), uint32(0), uint32(0)},
		"expert_feed_forward_length": []any{uint32(0), uint32(32), uint32(0)}, "expert_shared_count": uint32(2), "hyper_connection.count": uint32(3),
		"attention.indexer.head_count": uint32(4), "attention.indexer.key_length": uint32(128), "attention.indexer.top_k": uint32(2048),
		"moe_latent_size": uint32(16), "ssm.decay_min": float32(-2), "attention.layer_norm_epsilon": float32(1e-6), "router_bias_space": "logit",
	} {
		r.metadata[formats.ArchNemoChonk+"."+k] = MetadataValue{Value: v}
	}
	cfg := formats.ModelConfig{Architecture: formats.ArchNemoChonk, BlockCount: 3, HeadCount: 16, VocabularySize: 300, SSMGroupCount: 4, LayerIsMoE: []bool{false, true, false}}
	applyNemoChonk(r, &cfg)
	t.Run("the heads of the layers that have some", func(t *testing.T) {
		assert.Equal(t, uint32(1), cfg.KVHeadCount)
		assert.Equal(t, []uint32{1, 1, 1}, cfg.LayerKVHeadCounts)
		assert.Equal(t, []uint32{16, 16, 16}, cfg.LayerHeadCounts)
	})
	t.Run("widths per layer", func(t *testing.T) {
		assert.Equal(t, []uint32{96, 64, 0}, cfg.LayerIntermediateDims)
		assert.Equal(t, [3]uint32{96, 32, 64}, [3]uint32{cfg.IntermediateDim, cfg.RoutedExpertFF, cfg.SharedExpertFF})
	})
	t.Run("attention selects single tokens", func(t *testing.T) {
		assert.Equal(t, [4]uint32{4, 128, 2048, 1}, [4]uint32{cfg.SparseHeads, cfg.SparseKeyDim, cfg.SparseTopK, cfg.SparseBlock})
		assert.Equal(t, []bool{true, true, true}, cfg.LayerNoRoPE)
	})
	t.Run("the fields of the architecture", func(t *testing.T) {
		assert.Equal(t, uint32(3), cfg.HyperStreams)
		assert.Equal(t, uint32(300), cfg.UnpaddedVocab)
		assert.Equal(t, &formats.NemoChonk{LatentDim: 16, Updates: 3, DecayMin: -2, IndexEPS: 1e-6, LogitBias: true, Activation: 16, LayerHasFFN: []bool{true, true, false}}, cfg.NemoChonk)
	})
}
