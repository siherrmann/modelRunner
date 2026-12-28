package safetensors

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// qwen4TextConfigJSON is the text part of a Qwen4 MoE config.json (text_config of model_type "qwen4_moe").
type qwen4TextConfigJSON struct {
	HiddenSize            int      `json:"hidden_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	HeadDim               int      `json:"head_dim"`
	VocabSize             int      `json:"vocab_size"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	RMSNormEPS            float32  `json:"rms_norm_eps"`
	LayerTypes            []string `json:"layer_types"`
	PartialRotaryFactor   float32  `json:"partial_rotary_factor"`
	RopeParameters        struct {
		RopeTheta float32 `json:"rope_theta"`
	} `json:"rope_parameters"`
	LinearConvKernelDim      int     `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim         int     `json:"linear_key_head_dim"`
	LinearValueHeadDim       int     `json:"linear_value_head_dim"`
	LinearNumKeyHeads        int     `json:"linear_num_key_heads"`
	LinearNumValueHeads      int     `json:"linear_num_value_heads"`
	OutputGateType           string  `json:"output_gate_type"`
	NumExperts               int     `json:"num_experts"`
	NumExpertsPerTok         int     `json:"num_experts_per_tok"`
	MoEIntermediateSize      int     `json:"moe_intermediate_size"`
	SharedExpertIntermediate int     `json:"shared_expert_intermediate_size"`
	HCCount                  int     `json:"hc_count"`
	HCLowRank                int     `json:"hc_lowrank"`
	PLELayerIDs              []int   `json:"ple_layer_ids"`
	NgramSize                int     `json:"ngram_size"`
	HeadsPerNgram            int     `json:"heads_per_ngram"`
	NgramVocabSizeBase       int     `json:"ngram_vocab_size_base"`
	PLEEmbedDim              int     `json:"ple_embed_dim"`
	PLEConvKernelSize        int     `json:"ple_conv_kernel_size"`
	Seed                     *uint64 `json:"seed"`
	EOSTokenID               any     `json:"eos_token_id"`
	IndexerNHeads            int     `json:"indexer_n_heads"`
	IndexerKVHeads           int     `json:"indexer_kv_heads"`
	IndexerHeadDim           int     `json:"indexer_head_dim"`
	IndexerBudget            int     `json:"indexer_budget"`
	IndexerCompressRatio     int     `json:"indexer_compress_ratio"`
	TieWordEmbeddings        bool    `json:"tie_word_embeddings"`
}

// qwen4Seed is the hash seed of the n-gram multipliers when config.json does not state one (the reference default).
const qwen4Seed = 1234

// isQwen4ModelType reports whether a config.json model_type names the Qwen4 MoE family.
func isQwen4ModelType(modelType string) bool {
	return strings.HasPrefix(strings.ToLower(modelType), "qwen4_moe")
}

// qwen4Config reads a Qwen4 MoE config.json into a ModelConfig. Everything the engine needs is stated by the file;
// a missing or inconsistent value is an error rather than a default, because a guessed shape loads garbage.
func qwen4Config(data []byte) (formats.ModelConfig, error) {
	var top struct {
		TextConfig *qwen4TextConfigJSON `json:"text_config"`
	}
	if err := json.Unmarshal(data, &top); err != nil {
		return formats.ModelConfig{}, fmt.Errorf("qwen4: config.json: %w", err)
	}
	t := top.TextConfig
	if t == nil {
		var flat qwen4TextConfigJSON
		if err := json.Unmarshal(data, &flat); err != nil {
			return formats.ModelConfig{}, fmt.Errorf("qwen4: config.json: %w", err)
		}
		t = &flat
	}
	if t.HiddenSize <= 0 || t.NumHiddenLayers <= 0 || len(t.LayerTypes) != t.NumHiddenLayers || t.HCCount <= 0 ||
		t.NumExperts <= 0 || t.NumExpertsPerTok <= 0 || t.LinearNumKeyHeads <= 0 || t.LinearNumValueHeads%max(t.LinearNumKeyHeads, 1) != 0 ||
		t.LinearKeyHeadDim != t.LinearValueHeadDim || t.HeadDim <= 0 || t.NumAttentionHeads <= 0 || t.NumKeyValueHeads <= 0 {
		return formats.ModelConfig{}, fmt.Errorf("qwen4: config.json misses or contradicts a required shape (%+v)", *t)
	}
	eos, err := qwen4EOS(t.EOSTokenID)
	if err != nil {
		return formats.ModelConfig{}, err
	}
	cfg := formats.ModelConfig{
		Architecture: "qwen4", EmbeddingDim: intconv.To[uint32](t.HiddenSize), BlockCount: intconv.To[uint32](t.NumHiddenLayers),
		TotalBlockCount: intconv.To[uint32](t.NumHiddenLayers), HeadCount: intconv.To[uint32](t.NumAttentionHeads), KVHeadCount: intconv.To[uint32](t.NumKeyValueHeads),
		HeadDim: intconv.To[uint32](t.HeadDim), VocabularySize: intconv.To[uint32](t.VocabSize), ContextLength: intconv.To[uint32](t.MaxPositionEmbeddings),
		RMSNormEPS: t.RMSNormEPS, RopeTheta: t.RopeParameters.RopeTheta, PartialRotaryFactor: t.PartialRotaryFactor,
		ScalingFactor: 1, ActivationType: "silu",
		RoutedExperts: intconv.To[uint32](t.NumExperts), RoutedExpertsUsed: intconv.To[uint32](t.NumExpertsPerTok), RoutedExpertFF: intconv.To[uint32](t.MoEIntermediateSize),
		SharedExpertFF: intconv.To[uint32](t.SharedExpertIntermediate), RouterRenorm: true, RouterScale: 1,
		SSMConvKernel: intconv.To[uint32](t.LinearConvKernelDim), SSMGroupCount: intconv.To[uint32](t.LinearNumKeyHeads),
		SSMInnerSize: intconv.To[uint32](t.LinearNumValueHeads * t.LinearValueHeadDim), SSMStateSize: intconv.To[uint32](t.LinearKeyHeadDim),
		SSMTimeStepRank: intconv.To[uint32](t.LinearNumValueHeads),
		Qwen4: &formats.Qwen4Config{
			HCCount: t.HCCount, HCLowRank: t.HCLowRank, NgramSize: t.NgramSize, HeadsPerNgram: t.HeadsPerNgram,
			NgramVocabSizeBase: t.NgramVocabSizeBase, PLEEmbedDim: t.PLEEmbedDim, PLEConvKernel: t.PLEConvKernelSize,
			Seed: qwen4Seed, EOS: eos, IndexerHeads: t.IndexerNHeads, IndexerHeadDim: t.IndexerHeadDim,
			IndexerBudget: t.IndexerBudget, IndexerCompress: t.IndexerCompressRatio,
		},
	}
	if t.Seed != nil {
		cfg.Qwen4.Seed = *t.Seed
	}
	if cfg.RMSNormEPS <= 0 {
		cfg.RMSNormEPS = 1e-6
	}
	if t.OutputGateType != "" && t.OutputGateType != "sigmoid" {
		return formats.ModelConfig{}, fmt.Errorf("qwen4: output_gate_type %q is not supported (sigmoid is)", t.OutputGateType)
	}
	for _, id := range t.PLELayerIDs {
		if id < 1 || id > t.NumHiddenLayers {
			return formats.ModelConfig{}, fmt.Errorf("qwen4: ple_layer_ids entry %d is outside 1..%d", id, t.NumHiddenLayers)
		}
		cfg.Qwen4.PLELayers = append(cfg.Qwen4.PLELayers, id-1)
	}
	cfg.LayerIsLinearAttn = make([]bool, t.NumHiddenLayers)
	cfg.LayerIsMoE = make([]bool, t.NumHiddenLayers)
	cfg.LayerRotaryDims = make([]uint32, t.NumHiddenLayers)
	rot := uint32(float32(t.HeadDim) * t.PartialRotaryFactor)
	for l, lt := range t.LayerTypes {
		switch lt {
		case "linear_attention":
			cfg.LayerIsLinearAttn[l] = true
		case "full_attention":
		default:
			return formats.ModelConfig{}, fmt.Errorf("qwen4: layer %d has unknown type %q", l, lt)
		}
		cfg.LayerIsMoE[l] = true
		cfg.LayerRotaryDims[l] = rot
	}
	return cfg, nil
}

// qwen4EOS reads eos_token_id, a number or a list whose first entry is the segment token.
func qwen4EOS(v any) (uint32, error) {
	switch x := v.(type) {
	case float64:
		return uint32(x), nil
	case []any:
		if len(x) > 0 {
			if f, ok := x[0].(float64); ok {
				return uint32(f), nil
			}
		}
	}
	return 0, fmt.Errorf("qwen4: config.json has no usable eos_token_id (%v)", v)
}
