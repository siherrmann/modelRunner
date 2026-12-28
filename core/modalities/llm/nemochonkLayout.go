package llm

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// Layer blobs of NemoChonk (Mistral 5 Nano). The matrices keep their checkpoint format when a GEMM kernel reads it and become Q8_0 otherwise; what
// kernels read as plain floats (norms, the stream weights, the router, the convolution) is stored as fp32. Every tensor is an Extra role, named
// like the tensor. The routed experts live in the expert store.

// nemoChonkTensor is one tensor of a layer blob.
type nemoChonkTensor struct {
	name  string   // full GGUF name
	role  string   // key in TransformerWeightsLayout.Extra
	dims  [2]int64 // expected ne0, ne1 (1 for a vector)
	float bool     // read as raw fp32 by its kernel: any stored format is decoded
	tight bool     // starts right behind the previous tensor (no alignment gap)
}

// checkNemoChonk rejects a configuration the graph cannot represent.
func checkNemoChonk(cfg formats.ModelConfig) error {
	c := cfg.NemoChonk
	switch {
	case c == nil || c.LatentDim < 1 || c.Updates < 1 || cfg.HyperStreams < 1 || c.IndexEPS <= 0:
		return fmt.Errorf("nemochonk: incomplete metadata (%d streams, %+v)", cfg.HyperStreams, c)
	case c.LogitBias:
		return fmt.Errorf("nemochonk: a router bias on the logits is not supported")
	case cfg.SSMStateSize != gprogram.DELTA_PRODUCT_KEY || cfg.SSMInnerSize != cfg.SSMGroupCount*gprogram.DELTA_PRODUCT_VALUE || cfg.SSMConvKernel < 2:
		return fmt.Errorf("nemochonk: recurrence with %d heads, keys of %d, %d values and a convolution over %d tokens", cfg.SSMGroupCount, cfg.SSMStateSize, cfg.SSMInnerSize, cfg.SSMConvKernel)
	case cfg.RoutedExperts == 0 || cfg.RoutedExpertsUsed == 0 || cfg.RoutedExpertFF == 0 || cfg.SharedExpertFF == 0 || !cfg.RouterSigmoid || !cfg.RouterRenorm:
		return fmt.Errorf("nemochonk: experts %d, used %d, width %d, shared width %d, sigmoid %v, normalised %v", cfg.RoutedExperts, cfg.RoutedExpertsUsed, cfg.RoutedExpertFF, cfg.SharedExpertFF, cfg.RouterSigmoid, cfg.RouterRenorm)
	case cfg.DraftLayers > 1:
		return fmt.Errorf("nemochonk: a draft head of %d layers", cfg.DraftLayers)
	case cfg.SparseHeads == 0 || cfg.SparseKeyDim == 0 || cfg.SparseTopK == 0:
		return fmt.Errorf("nemochonk: attention index with %d heads, width %d, top %d", cfg.SparseHeads, cfg.SparseKeyDim, cfg.SparseTopK)
	}
	return nil
}

// nemoChonkLayerTensors lists what the blob of layer idx holds. The last layer of the trunk also carries the read-out of the
// streams, which includes the final norm. The draft head behind it has no streams, its blocks read and write a plain residual.
func nemoChonkLayerTensors(idx int, cfg formats.ModelConfig) []nemoChonkTensor {
	c := cfg.NemoChonk
	h, streams, latent := int64(cfg.EmbeddingDim), int64(cfg.HyperStreams), int64(c.LatentDim)
	var ts []nemoChonkTensor
	add := func(role string, ne0, ne1 int64) *nemoChonkTensor {
		ts = append(ts, nemoChonkTensor{name: fmt.Sprintf("blk.%d.%s", idx, role), role: role, dims: [2]int64{ne0, ne1}})
		return &ts[len(ts)-1]
	}
	raw := func(role string, ne0, ne1 int64) { add(role, ne0, ne1).float = true }
	draft := idx >= cfg.Trunk()
	block := func(part, norm string) {
		if raw(norm, h, 1); draft {
			return
		}
		raw(part+"_read.weight", streams, 1)
		raw(part+"_mix.weight", streams, streams)
		raw(part+"_write.weight", streams, 1)
	}
	if draft {
		add("nextn.eh_proj.weight", 2*h, h)
		raw("nextn.enorm.weight", h, 1)
		raw("nextn.hnorm.weight", h, 1)
		raw("nextn.shared_head_norm.weight", h, 1)
	}
	block("hc_attn", "attn_norm.weight")
	if cfg.LayerIsLinearAttn[idx] {
		heads, updates, value := int64(cfg.SSMGroupCount), int64(c.Updates), int64(cfg.SSMInnerSize)
		key := heads * int64(cfg.SSMStateSize)
		// Two products instead of six: the rows of each three matrices lie behind each other.
		add("attn_q.weight", h, key)
		add("attn_k.weight", h, updates*key).tight = true
		add("attn_v.weight", h, updates*value).tight = true
		add("ssm_alpha.weight", h, heads)
		add("ssm_beta.weight", h, updates*heads).tight = true
		add("attn_gate.weight", h, value).tight = true
		raw("ssm_conv1d.weight", int64(cfg.SSMConvKernel), key+updates*(key+value))
		raw("ssm_a.weight", heads, 1)
		raw("ssm_dt.bias", heads, 1)
		raw("ssm_norm.weight", value, 1)
		add("attn_output.weight", value, h)
	} else {
		q, kv, kd := int64(cfg.HeadCount*cfg.HeadDim), int64(cfg.KVHeadCount*cfg.HeadDim), int64(cfg.SparseKeyDim)
		add("attn_q.weight", h, q)
		add("attn_k.weight", h, kv)
		add("attn_v.weight", h, kv)
		add("attn_output.weight", q, h)
		add("indexer.attn_k.weight", h, kd)
		add("indexer.attn_q_b.weight", h, kd*int64(cfg.SparseHeads))
		add("indexer.proj.weight", h, int64(cfg.SparseHeads))
		raw("indexer.k_norm.weight", kd, 1)
		raw("indexer.k_norm.bias", kd, 1)
		raw("indexer.q_norm.weight", h, 1)
		raw("indexer.q_norm.bias", h, 1)
	}
	if c.LayerHasFFN[idx] {
		block("hc_ffn", "ffn_norm.weight")
		if cfg.LayerIsMoE[idx] {
			experts, shared := int64(cfg.RoutedExperts), int64(cfg.SharedExpertFF)
			if !draft {
				raw("hc_moe_read.weight", streams, 1)
			}
			raw("ffn_pre_exp_norm.weight", h, 1)
			raw("ffn_gate_inp.weight", h, experts)
			raw("exp_probs_b.bias", experts, 1)
			add("ffn_latent_down.weight", h, latent)
			raw("ffn_routed_norm.weight", latent, 1)
			add("ffn_latent_up.weight", latent, h)
			add("ffn_up_shexp.weight", h, shared)
			add("ffn_down_shexp.weight", shared, h)
		} else {
			add("ffn_up.weight", h, int64(cfg.IntermediateDim))
			add("ffn_down.weight", int64(cfg.IntermediateDim), h)
		}
	}
	if idx == cfg.Trunk()-1 {
		ts = append(ts, nemoChonkTensor{name: "hc_head_read.weight", role: "hc_head_read.weight", dims: [2]int64{streams, 1}, float: true},
			nemoChonkTensor{name: "output_norm.weight", role: "output_norm.weight", dims: [2]int64{h, 1}, float: true})
	}
	return ts
}

// stored is how a tensor is kept on the device.
func (t nemoChonkTensor) stored(ex formats.LayerWeightExtractor, quant weightQuant) (info formats.TensorInfo, kept deviceWeight, err error) {
	info, ok := ex.GetTensorInfo(t.name)
	if !ok {
		return info, kept, fmt.Errorf("tensor %s is missing", t.name)
	}
	n := tensorElems(info)
	if int64(n) != t.dims[0]*t.dims[1] || len(info.Dims) == 0 || intconv.To[int64](info.Dims[0]) != t.dims[0] {
		return info, kept, fmt.Errorf("tensor %s has shape %v, want %v", t.name, info.Dims, t.dims)
	}
	if t.float {
		return info, newDeviceWeight(0, n), nil
	}
	return info, quant.weight(info, int(t.dims[0])), nil
}

// computeNemoChonkLayout is computeLayerLayout for NemoChonk.
func computeNemoChonkLayout(ex formats.LayerWeightExtractor, l int, cfg formats.ModelConfig, quant weightQuant) (gkvcache.TransformerWeightsLayout, error) {
	if err := checkNemoChonk(cfg); err != nil {
		return gkvcache.TransformerWeightsLayout{}, err
	}
	lay := newRoleLayout(cfg, l, 0)
	lay.NormType, lay.NoRoPE, lay.IsLinearAttn, lay.IsMoE = 1, true, cfg.LayerIsLinearAttn[l], cfg.LayerIsMoE[l]
	var before backend.QuantType
	for _, t := range nemoChonkLayerTensors(l, cfg) {
		_, kept, err := t.stored(ex, quant)
		if err != nil {
			return lay, fmt.Errorf("nemochonk: %w", err)
		}
		if t.tight && kept.quant != before {
			return lay, fmt.Errorf("nemochonk: %s has another format than the matrix in front of it, with which it is read as one", t.name)
		}
		if before = kept.quant; !t.tight {
			lay.TotalBytes = alignBlob(lay.TotalBytes)
		}
		lay.Extra[t.role] = gkvcache.ExtraTensor{Offset: lay.TotalBytes, Quant: kept.quant}
		lay.TotalBytes += kept.bytes
	}
	if lay.IsMoE {
		lay.RouterOffset = lay.ExtraOffset("ffn_gate_inp.weight")
	}
	for role, at := range map[string]struct {
		off   *int64
		quant *backend.QuantType
	}{
		"attn_q.weight": {&lay.WqOffset, &lay.WqQuant}, "attn_k.weight": {&lay.WkOffset, &lay.WkQuant},
		"attn_v.weight": {&lay.WvOffset, &lay.WvQuant}, "attn_output.weight": {&lay.WoOffset, &lay.WoQuant},
	} {
		*at.off, *at.quant = lay.Extra[role].Offset, lay.Extra[role].Quant
	}
	return lay, nil
}

// packNemoChonkLayerData builds the layer blob of computeNemoChonkLayout.
func packNemoChonkLayerData(ex formats.LayerWeightExtractor, l int, cfg formats.ModelConfig, layout gkvcache.TransformerWeightsLayout, quant weightQuant) ([]byte, error) {
	buf := make([]byte, layout.TotalBytes)
	for _, t := range nemoChonkLayerTensors(l, cfg) {
		info, kept, err := t.stored(ex, quant)
		if err != nil {
			return nil, fmt.Errorf("nemochonk: %w", err)
		}
		if err := convertTensor(info, int(t.dims[0]), kept.typ, buf[layout.ExtraOffset(t.role):][:kept.bytes]); err != nil {
			return nil, fmt.Errorf("nemochonk: packing %s: %w", t.name, err)
		}
	}
	return buf, nil
}

// nemoChonkGraphConfig is the model part of graphs.NemoChonkConfig (the dispatch shape, the KV slots, the expert formats and the state
// offsets are set per call by the batched generator).
func nemoChonkGraphConfig(cfg formats.ModelConfig) graphs.NemoChonkConfig {
	c := graphs.NemoChonkConfig{
		HiddenDim: int(cfg.EmbeddingDim), Streams: int(cfg.HyperStreams), NHeads: int(cfg.HeadCount), NKVHeads: int(cfg.KVHeadCount), HeadDim: int(cfg.HeadDim),
		DeltaHeads: int(cfg.SSMGroupCount), ConvKernel: int(cfg.SSMConvKernel), DenseInter: int(cfg.IntermediateDim), SharedInter: int(cfg.SharedExpertFF),
		NumExperts: int(cfg.RoutedExperts), TopK: int(cfg.RoutedExpertsUsed), ExpertInter: int(cfg.RoutedExpertFF), RouterScale: cfg.RouterScale,
		IsMoE: cfg.LayerIsMoE, IsLinear: cfg.LayerIsLinearAttn,
		Sparse: graphs.TokenIndex{Heads: int(cfg.SparseHeads), KeyDim: int(cfg.SparseKeyDim), TopK: int(cfg.SparseTopK)},
	}
	if cfg.NemoChonk != nil {
		c.NemoChonk = *cfg.NemoChonk
	}
	return c
}

// denseAttentionRange is how many positions are attended densely by a model that selects tokens for its attention: up to its TopK the selection
// keeps every token, and dense attention gives the same result. Every other model attends densely everywhere.
func denseAttentionRange(cfg formats.ModelConfig) int {
	if cfg.NemoChonk == nil || cfg.SparseTopK == 0 {
		return math.MaxInt
	}
	return int(cfg.SparseTopK)
}
