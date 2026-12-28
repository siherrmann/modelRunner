package gguf

import (
	"fmt"
	"slices"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// nemoChonkBound is the soft bound of the activation, which the metadata does not name.
const nemoChonkBound = 16

// applyNemoChonk fills the NemoChonk fields of cfg from <arch>.* metadata and overrides what the generic rules read differently: head counts and
// widths are arrays with a zero for the layers that have no such part, and no layer has rotary positions.
func applyNemoChonk(reader *Reader, cfg *formats.ModelConfig) {
	u32 := func(key string) uint32 {
		v, _ := reader.GetMetadataUint32(cfg.Architecture + "." + key)
		return v
	}
	f32 := func(key string) float32 {
		v, _ := reader.GetMetadataFloat32(cfg.Architecture + "." + key)
		return v
	}
	widest := func(key string) uint32 {
		v, _ := reader.GetMetadataUint32Slice(cfg.Architecture + "." + key)
		return slices.Max(append(slices.Clone(v), u32(key)))
	}
	has := func(layer int, role string) bool {
		_, ok := reader.Tensors()[fmt.Sprintf("blk.%d.%s", layer, role)]
		return ok
	}
	n := int(cfg.BlockCount)
	cfg.KVHeadCount = widest("attention.head_count_kv")
	cfg.LayerHeadCounts, cfg.LayerKVHeadCounts = slices.Repeat([]uint32{cfg.HeadCount}, n), slices.Repeat([]uint32{cfg.KVHeadCount}, n)
	cfg.LayerNoRoPE = slices.Repeat([]bool{true}, n)
	cfg.RoutedExpertFF = widest("expert_feed_forward_length")
	cfg.SharedExpertFF = cfg.RoutedExpertFF * u32("expert_shared_count")
	cfg.IntermediateDim = widest("feed_forward_length")
	cfg.LayerIntermediateDims = make([]uint32, n)
	cfg.UnpaddedVocab = cfg.VocabularySize // every row of the head is a token
	cfg.HyperStreams = u32("hyper_connection.count")
	cfg.SparseHeads, cfg.SparseKeyDim, cfg.SparseTopK, cfg.SparseBlock = u32("attention.indexer.head_count"), u32("attention.indexer.key_length"), u32("attention.indexer.top_k"), 1
	c := &formats.NemoChonk{LatentDim: int(u32("moe_latent_size")), DecayMin: f32("ssm.decay_min"), IndexEPS: f32("attention.layer_norm_epsilon"), Activation: nemoChonkBound, LayerHasFFN: make([]bool, n)}
	space, _ := reader.GetMetadataString(cfg.Architecture + ".router_bias_space")
	c.LogitBias = space == "logit"
	for l := range n {
		c.LayerHasFFN[l] = has(l, "ffn_norm.weight")
		switch {
		case l < len(cfg.LayerIsMoE) && cfg.LayerIsMoE[l]:
			cfg.LayerIntermediateDims[l] = cfg.SharedExpertFF
		case c.LayerHasFFN[l]:
			cfg.LayerIntermediateDims[l] = cfg.IntermediateDim
		}
		if beta, ok := reader.Tensors()[fmt.Sprintf("blk.%d.ssm_beta.weight", l)]; ok && len(beta.Dims) == 2 && cfg.SSMGroupCount > 0 {
			c.Updates = intconv.To[int](beta.Dims[1]) / int(cfg.SSMGroupCount)
		}
	}
	cfg.NemoChonk = c
}
