package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TensorProvider defines the interface for querying tensor data across single and sharded readers.
type TensorProvider interface {
	HasTensor(name string) bool
	TensorNames() []string
	GetTensorInfo(name string) (formats.TensorInfo, bool)
	GetTensorFloat32(name string) ([]float32, error)
}

// SafetensorsExtractor implements formats.LayerWeightExtractor for Safetensors models.
type SafetensorsExtractor struct {
	provider      TensorProvider
	config        formats.ModelConfig
	mappedTensors map[string]formats.TensorInfo
	// configErr is why config.json could not be turned into a ModelConfig for an architecture that needs every value
	// it states (Qwen4); nil otherwise.
	configErr error
}

// TODO: add comment
func NewSafetensorsExtractor(provider TensorProvider) *SafetensorsExtractor {
	ext := &SafetensorsExtractor{
		provider:      provider,
		mappedTensors: make(map[string]formats.TensorInfo),
	}

	ext.populateMappedTensors()
	ext.config = ext.extractConfig()
	return ext
}

func (e *SafetensorsExtractor) GetModelConfig() formats.ModelConfig {
	return e.config
}

// ConfigErr reports why config.json could not be read for an architecture whose config is required in full; nil when
// it was read (or the architecture falls back to what the tensors show).
func (e *SafetensorsExtractor) ConfigErr() error {
	return e.configErr
}

func (e *SafetensorsExtractor) GetMappedTensors() map[string]formats.TensorInfo {
	return e.mappedTensors
}

func (e *SafetensorsExtractor) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	if tInfo, ok := e.mappedTensors[name]; ok {
		return tInfo, true
	}
	if e.provider != nil {
		return e.provider.GetTensorInfo(name)
	}
	return formats.TensorInfo{}, false
}

func (e *SafetensorsExtractor) ExtractLayerWeights(layerIdx int) (map[string][]byte, error) {
	weights := make(map[string][]byte)
	prefix := fmt.Sprintf("blk.%d.", layerIdx)

	for name, tInfo := range e.mappedTensors {
		if strings.HasPrefix(name, prefix) {
			weights[name] = tInfo.Data
		}
	}

	if len(weights) == 0 && e.provider != nil {
		rawPrefixes := []string{
			fmt.Sprintf("model.layers.%d.", layerIdx),
			fmt.Sprintf("layers.%d.", layerIdx),
			fmt.Sprintf("transformer.h.%d.", layerIdx),
		}

		for _, name := range e.provider.TensorNames() {
			for _, pfx := range rawPrefixes {
				if strings.HasPrefix(name, pfx) {
					if info, ok := e.provider.GetTensorInfo(name); ok {
						weights[name] = info.Data
					}
					break
				}
			}
		}
	}

	return weights, nil
}

func (e *SafetensorsExtractor) GetNonLayerWeights() (map[string][]byte, error) {
	weights := make(map[string][]byte)
	nonLayerKeys := []string{"token_embd.weight", "output_norm.weight", "output.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight", "per_layer_proj_norm.weight"}

	for _, key := range nonLayerKeys {
		if tInfo, ok := e.mappedTensors[key]; ok {
			weights[key] = tInfo.Data
		}
	}

	if len(weights) == 0 && e.provider != nil {
		rawNonLayer := []string{
			"model.embed_tokens.weight",
			"embed_tokens.weight",
			"model.language_model.norm.weight",
			"model.norm.weight",
			"lm_head.weight",
		}
		for _, rawKey := range rawNonLayer {
			if info, ok := e.provider.GetTensorInfo(rawKey); ok {
				weights[rawKey] = info.Data
			}
		}
	}

	return weights, nil
}

func (e *SafetensorsExtractor) populateMappedTensors() {
	if e.provider == nil {
		return
	}

	nonLayerRules := []struct {
		suffixes []string
		gguf     string
	}{
		{[]string{"model.language_model.embed_tokens.weight", "language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight", "word_embeddings.weight"}, "token_embd.weight"},
		{[]string{"model.language_model.norm.weight", "language_model.norm.weight", "model.norm.weight", "norm.weight", "ln_f.weight"}, "output_norm.weight"},
		{[]string{"model.language_model.lm_head.weight", "language_model.lm_head.weight", "lm_head.weight", "output.weight"}, "output.weight"},
		{[]string{"model.language_model.embed_tokens_per_layer.weight", "language_model.embed_tokens_per_layer.weight", "per_layer_token_embd.weight", "embed_tokens_per_layer.weight"}, "per_layer_token_embd.weight"},
		{[]string{"model.language_model.per_layer_model_projection.weight", "language_model.per_layer_model_projection.weight", "per_layer_model_proj.weight", "per_layer_model_projection.weight"}, "per_layer_model_proj.weight"},
		{[]string{"model.language_model.per_layer_projection_norm.weight", "language_model.per_layer_projection_norm.weight", "per_layer_proj_norm.weight", "per_layer_projection_norm.weight"}, "per_layer_proj_norm.weight"},

		{[]string{"embeddings.position_embeddings.weight"}, "position_embd.weight"},
		{[]string{"embeddings.token_type_embeddings.weight"}, "token_type_embd.weight"},
		{[]string{"embeddings.LayerNorm.weight"}, "embd_norm.weight"},
		{[]string{"embeddings.LayerNorm.bias"}, "embd_norm.bias"},
		{[]string{"pooler.dense.weight"}, "pooler_dense.weight"},
		{[]string{"pooler.dense.bias"}, "pooler_dense.bias"},
		{[]string{"classifier.weight"}, "classifier_dense.weight"},
		{[]string{"classifier.bias"}, "classifier_dense.bias"},
		{[]string{"encoder.rel_embeddings.weight"}, "rel_embd.weight"},
		{[]string{"encoder.LayerNorm.weight"}, "rel_embd_norm.weight"},
		{[]string{"encoder.LayerNorm.bias"}, "rel_embd_norm.bias"},
	}

	layerRules := []struct {
		suffixes []string
		gguf     string
	}{
		{[]string{"input_layernorm.weight"}, "attn_norm.weight"},
		{[]string{"post_attention_layernorm.weight"}, "post_attention_norm.weight"},
		{[]string{"pre_feedforward_layernorm.weight"}, "ffn_norm.weight"},
		{[]string{"post_feedforward_layernorm.weight"}, "post_ffw_norm.weight"},
		{[]string{"self_attn.q_proj.weight", "attn.q_proj.weight"}, "attn_q.weight"},
		{[]string{"self_attn.k_proj.weight", "attn.k_proj.weight"}, "attn_k.weight"},
		{[]string{"self_attn.v_proj.weight", "attn.v_proj.weight"}, "attn_v.weight"},
		{[]string{"self_attn.o_proj.weight", "attn.o_proj.weight"}, "attn_output.weight"},
		{[]string{"self_attn.q_norm.weight", "attn.q_norm.weight"}, "attn_q_norm.weight"},
		{[]string{"self_attn.k_norm.weight", "attn.k_norm.weight"}, "attn_k_norm.weight"},
		{[]string{"mlp.gate_proj.weight"}, "ffn_gate.weight"},
		{[]string{"mlp.up_proj.weight"}, "ffn_up.weight"},
		{[]string{"mlp.down_proj.weight"}, "ffn_down.weight"},
		{[]string{"per_layer_input_gate.weight"}, "inp_gate.weight"},
		{[]string{"per_layer_projection.weight"}, "proj.weight"},
		{[]string{"post_per_layer_input_norm.weight"}, "post_norm.weight"},
		{[]string{"layer_output_scale.weight", "layer_scalar"}, "layer_output_scale.weight"},
		{[]string{"laurel.linear_left.weight"}, "laurel_left.weight"},
		{[]string{"laurel.linear_right.weight"}, "laurel_right.weight"},
		{[]string{"laurel.post_laurel_norm.weight"}, "laurel_norm.weight"},
		{[]string{"altup.correction_coefs.weight"}, "altup_correction.weight"},
		{[]string{"altup.prediction_coefs.weight"}, "altup_prediction.weight"},
		{[]string{"altup.modality_router.weight"}, "altup_router.weight"},
		{[]string{"altup.router_norm.weight"}, "altup_router_norm.weight"},
		{[]string{"altup.correct_output_scale"}, "altup_scale.weight"},

		{[]string{"attention.self.query.weight"}, "attn_q.weight"},
		{[]string{"attention.self.query.bias"}, "attn_q.bias"},
		{[]string{"attention.self.key.weight"}, "attn_k.weight"},
		{[]string{"attention.self.key.bias"}, "attn_k.bias"},
		{[]string{"attention.self.value.weight"}, "attn_v.weight"},
		{[]string{"attention.self.value.bias"}, "attn_v.bias"},
		{[]string{"attention.output.dense.weight"}, "attn_output.weight"},
		{[]string{"attention.output.dense.bias"}, "attn_output.bias"},
		{[]string{"attention.output.LayerNorm.weight"}, "attn_output_norm.weight"},
		{[]string{"attention.output.LayerNorm.bias"}, "attn_output_norm.bias"},
		{[]string{"intermediate.dense.weight"}, "ffn_intermediate.weight"},
		{[]string{"intermediate.dense.bias"}, "ffn_intermediate.bias"},
		{[]string{"output.dense.weight"}, "ffn_down.weight"},
		{[]string{"output.dense.bias"}, "ffn_down.bias"},
		{[]string{"output.LayerNorm.weight"}, "ffn_output_norm.weight"},
		{[]string{"output.LayerNorm.bias"}, "ffn_output_norm.bias"},

		{[]string{"attention.self.query_proj.weight"}, "attn_q.weight"},
		{[]string{"attention.self.query_proj.bias"}, "attn_q.bias"},
		{[]string{"attention.self.key_proj.weight"}, "attn_k.weight"},
		{[]string{"attention.self.key_proj.bias"}, "attn_k.bias"},
		{[]string{"attention.self.value_proj.weight"}, "attn_v.weight"},
		{[]string{"attention.self.value_proj.bias"}, "attn_v.bias"},
	}

	for _, name := range e.provider.TensorNames() {
		if strings.Contains(name, "audio_tower") || strings.Contains(name, "vision_tower") || strings.Contains(name, "audio_encoder") || strings.Contains(name, "vision_encoder") ||
			strings.HasPrefix(name, "visual.") || strings.Contains(name, ".visual.") {
			continue
		}
		info, ok := e.provider.GetTensorInfo(name)
		if !ok {
			continue
		}

		layerIdx, isLayer := parseSafetensorsLayerIndex(name)
		if !isLayer {
			for _, rule := range nonLayerRules {
				matched := false
				for _, sfx := range rule.suffixes {
					if name == sfx || strings.HasSuffix(name, "."+sfx) || strings.HasSuffix(name, "/"+sfx) {
						if _, exists := e.mappedTensors[rule.gguf]; !exists || strings.Contains(name, "language_model") {
							e.mappedTensors[rule.gguf] = info
						}
						matched = true
						break
					}
				}
				if matched {
					break
				}
			}
		} else {
			for _, rule := range layerRules {
				matched := false
				for _, sfx := range rule.suffixes {
					if name == sfx || strings.HasSuffix(name, "."+sfx) || strings.HasSuffix(name, "/"+sfx) {
						mappedName := fmt.Sprintf("blk.%d.%s", layerIdx, rule.gguf)
						if _, exists := e.mappedTensors[mappedName]; !exists || strings.Contains(name, "language_model") {
							e.mappedTensors[mappedName] = info
						}
						matched = true
						break
					}
				}
				if matched {
					break
				}
			}
		}
	}
}

type hfConfigJSON struct {
	ModelType             string        `json:"model_type"`
	Architectures         []string      `json:"architectures"`
	HiddenSize            int           `json:"hidden_size"`
	NumHiddenLayers       int           `json:"num_hidden_layers"`
	NumAttentionHeads     int           `json:"num_attention_heads"`
	NumKeyValueHeads      int           `json:"num_key_value_heads"`
	HeadDim               int           `json:"head_dim"`
	GlobalHeadDim         int           `json:"global_head_dim"`
	IntermediateSize      int           `json:"intermediate_size"`
	VocabSize             int           `json:"vocab_size"`
	MaxPositionEmbeddings int           `json:"max_position_embeddings"`
	RMSNormEPS            float32       `json:"rms_norm_eps"`
	RopeTheta             float32       `json:"rope_theta"`
	FinalLogitSoftcapping float32       `json:"final_logit_softcapping"`
	SlidingWindow         int           `json:"sliding_window"`
	NumKVSharedLayers     int           `json:"num_kv_shared_layers"`
	LayerTypes            []string      `json:"layer_types"`
	TextConfig            *hfConfigJSON `json:"text_config"`
	TypeVocabSize         int           `json:"type_vocab_size"`
	LayerNormEPS          float32       `json:"layer_norm_eps"`
	RelativeAttention     *bool         `json:"relative_attention"`
	PositionBuckets       int           `json:"position_buckets"`
	PosAttType            string        `json:"pos_att_type"`
	ShareAttKey           *bool         `json:"share_att_key"`
	NormRelEbd            string        `json:"norm_rel_ebd"`
	PositionBiasedInput   *bool         `json:"position_biased_input"`
	PadTokenID            *int          `json:"pad_token_id"`
	Lookahead             *int          `json:"lookahead"`
	LookaheadSplitLayers  *int          `json:"lookahead_split_layers"`
}

// check rejects sizes the 32 bit fields of a ModelConfig cannot hold.
func (c *hfConfigJSON) check() error {
	sizes := []int{c.HiddenSize, c.NumHiddenLayers, c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim, c.GlobalHeadDim, c.IntermediateSize, c.VocabSize,
		c.MaxPositionEmbeddings, c.SlidingWindow, c.NumKVSharedLayers, c.TypeVocabSize, c.PositionBuckets}
	for _, p := range []*int{c.PadTokenID, c.Lookahead, c.LookaheadSplitLayers} {
		if p != nil {
			sizes = append(sizes, *p)
		}
	}
	for _, v := range sizes {
		if v > math.MaxInt32 {
			return fmt.Errorf("config.json: the value %d is too large", v)
		}
	}
	return nil
}

// bertFamilyModelTypes/bertFamilyArchitectures name the bidirectional-encoder
// checkpoints (embedders, cross-encoder rerankers, GLiNER-style extractors)
// this extractor recognizes as the "bert" normalized architecture -- plain
// BERT layer shape (absolute position embeddings, LayerNorm, GELU FFN).
// DeBERTa's disentangled/relative attention is a materially different
// mechanism (see modelrunner/modalities/encoder's package doc) and is
// deliberately tagged separately so downstream code can refuse it loudly
// rather than silently mis-run it through the plain-BERT layer layout.
var bertFamilyModelTypes = []string{"bert", "nomic_bert", "roberta", "xlm-roberta", "camembert", "gte", "xlm-token"}

func isBertFamilyModelType(modelType string, architectures []string) bool {
	mt := strings.ToLower(modelType)
	for _, fam := range bertFamilyModelTypes {
		if mt == fam || strings.Contains(mt, fam) {
			return true
		}
	}
	for _, a := range architectures {
		la := strings.ToLower(a)
		for _, fam := range bertFamilyModelTypes {
			if strings.Contains(la, fam) {
				return true
			}
		}
		if strings.Contains(la, "subwordxlm") {
			return true
		}
	}
	return false
}

// robertaFamilyModelTypes is the subset of bertFamilyModelTypes whose real
// tokenizer/embeddings convention is RoBERTa's, not plain BERT's: absolute
// position indices start at pad_token_id+1 instead of 0 (see
// formats.ModelConfig.PositionIDOffset's doc comment), and (for "bert" and
// "nomic_bert", deliberately excluded here) share none of that. "xlm-token"
// is SaT's own model_type (architecture SubwordXLMForTokenClassification),
// built directly on an xlm-roberta-base backbone.
var robertaFamilyModelTypes = []string{"roberta", "xlm-roberta", "camembert", "xlm-token"}

func isRobertaFamilyModelType(modelType string, architectures []string) bool {
	mt := strings.ToLower(modelType)
	for _, fam := range robertaFamilyModelTypes {
		if mt == fam || strings.Contains(mt, fam) {
			return true
		}
	}
	for _, a := range architectures {
		la := strings.ToLower(a)
		for _, fam := range robertaFamilyModelTypes {
			if strings.Contains(la, fam) {
				return true
			}
		}
		if strings.Contains(la, "subwordxlm") {
			return true
		}
	}
	return false
}

func isDebertaFamilyModelType(modelType string, architectures []string) bool {
	mt := strings.ToLower(modelType)
	if strings.Contains(mt, "deberta") {
		return true
	}
	for _, a := range architectures {
		if strings.Contains(strings.ToLower(a), "deberta") {
			return true
		}
	}
	return false
}

func (e *SafetensorsExtractor) extractConfig() formats.ModelConfig {
	cfg := formats.ModelConfig{
		Architecture:  "llama",
		ContextLength: 2048,
		RMSNormEPS:    1e-5,
		RopeTheta:     10000.0,
		ScalingFactor: 1.0,
	}

	var configDir string
	if mr, ok := e.provider.(*MultiReader); ok && mr.baseDir != "" {
		configDir = mr.baseDir
	} else if r, ok := e.provider.(*Reader); ok && r.filePath != "" {
		configDir = filepath.Dir(r.filePath)
	}

	if configDir != "" {
		cfgPath := filepath.Join(configDir, "config.json")
		if data, err := os.ReadFile(cfgPath); err == nil { // #nosec G304 -- a file of the checkpoint the caller names
			var hf hfConfigJSON
			if errU := json.Unmarshal(data, &hf); errU == nil && isQwen4ModelType(hf.ModelType) {
				q, errQ := qwen4Config(data)
				if errQ != nil {
					e.configErr = errQ
				}
				return q
			}
			if errU := json.Unmarshal(data, &hf); errU == nil {
				target := &hf
				if hf.TextConfig != nil {
					target = hf.TextConfig
				}
				if err := target.check(); err != nil {
					e.configErr = err
					return cfg
				}
				if strings.Contains(strings.ToLower(hf.ModelType), "gemma4") || strings.Contains(strings.ToLower(hf.ModelType), "gemma3n") ||
					(len(hf.Architectures) > 0 && (strings.Contains(strings.ToLower(hf.Architectures[0]), "gemma4") || strings.Contains(strings.ToLower(hf.Architectures[0]), "gemma3n"))) {
					cfg.Architecture = "gemma4"
				} else if strings.Contains(strings.ToLower(hf.ModelType), "gemma") {
					cfg.Architecture = "gemma"
				} else if isDebertaFamilyModelType(hf.ModelType, hf.Architectures) {
					cfg.Architecture = "deberta"
				} else if isBertFamilyModelType(hf.ModelType, hf.Architectures) {
					cfg.Architecture = "bert"
				} else if hf.ModelType == "qwen2_5_vl" {
					cfg.Architecture = "qwen2vl" // the name GGUF files give this family
				}

				cfg.BlockDiffusion = strings.HasPrefix(strings.ToLower(hf.ModelType), "a2d-")

				if target.HiddenSize > 0 {
					cfg.EmbeddingDim = intconv.To[uint32](target.HiddenSize)
				}
				if target.NumHiddenLayers > 0 {
					cfg.BlockCount = intconv.To[uint32](target.NumHiddenLayers)
				}
				if target.NumAttentionHeads > 0 {
					cfg.HeadCount = intconv.To[uint32](target.NumAttentionHeads)
				}
				if target.NumKeyValueHeads > 0 {
					cfg.KVHeadCount = intconv.To[uint32](target.NumKeyValueHeads)
				}
				if target.HeadDim > 0 {
					cfg.HeadDim = intconv.To[uint32](target.HeadDim)
				} else if cfg.HeadCount > 0 && cfg.EmbeddingDim%cfg.HeadCount == 0 {
					cfg.HeadDim = cfg.EmbeddingDim / cfg.HeadCount
				}
				if target.GlobalHeadDim > 0 {
					cfg.GlobalHeadDim = intconv.To[uint32](target.GlobalHeadDim)
				}
				if target.IntermediateSize > 0 {
					cfg.IntermediateDim = intconv.To[uint32](target.IntermediateSize)
				}
				if target.VocabSize > 0 {
					cfg.VocabularySize = intconv.To[uint32](target.VocabSize)
				}
				if target.MaxPositionEmbeddings > 0 {
					cfg.ContextLength = intconv.To[uint32](target.MaxPositionEmbeddings)
				}
				if target.RMSNormEPS > 0 {
					cfg.RMSNormEPS = target.RMSNormEPS
				}
				if target.RopeTheta > 0 {
					cfg.RopeTheta = target.RopeTheta
				}
				if target.FinalLogitSoftcapping > 0 {
					cfg.FinalLogitSoftcapping = target.FinalLogitSoftcapping
				}
				if target.SlidingWindow > 0 {
					cfg.SlidingWindow = intconv.To[uint32](target.SlidingWindow)
				}
				if target.NumKVSharedLayers > 0 {
					cfg.SharedKVLayers = intconv.To[uint32](target.NumKVSharedLayers)
					if cfg.BlockCount > cfg.SharedKVLayers {
						cfg.SharedKVLayerIndex = cfg.BlockCount - cfg.SharedKVLayers
					}
				}
				if target.TypeVocabSize > 0 {
					cfg.TypeVocabSize = intconv.To[uint32](target.TypeVocabSize)
				}
				if target.LayerNormEPS > 0 {
					cfg.LayerNormEPS = target.LayerNormEPS
				} else if cfg.Architecture == "bert" || cfg.Architecture == "deberta" {
					cfg.LayerNormEPS = 1e-12
				}
				if cfg.Architecture == "deberta" {
					cfg.RelativeAttention = target.RelativeAttention != nil && *target.RelativeAttention
					cfg.PositionBuckets = intconv.Wrap[uint32](target.PositionBuckets) // -1 stands for "not set"
					for _, t := range strings.Split(target.PosAttType, "|") {
						switch strings.TrimSpace(strings.ToLower(t)) {
						case "c2p":
							cfg.PosAttTypeC2P = true
						case "p2c":
							cfg.PosAttTypeP2C = true
						}
					}
					cfg.ShareAttKey = target.ShareAttKey != nil && *target.ShareAttKey
					cfg.PositionBiasedInput = target.PositionBiasedInput == nil || *target.PositionBiasedInput
					for _, r := range strings.Split(target.NormRelEbd, "|") {
						if strings.TrimSpace(strings.ToLower(r)) == "layer_norm" {
							cfg.NormRelEmbeddings = true
						}
					}
				}
				if cfg.Architecture == "bert" && isRobertaFamilyModelType(hf.ModelType, hf.Architectures) {
					padTokenID := 1
					if target.PadTokenID != nil {
						padTokenID = *target.PadTokenID
					}
					cfg.PositionIDOffset = uint32(padTokenID + 1)

					if target.Lookahead != nil {
						cfg.HasLookaheadMask = true
						divideValue := cfg.BlockCount
						if target.LookaheadSplitLayers != nil && *target.LookaheadSplitLayers > 0 {
							divideValue = intconv.To[uint32](*target.LookaheadSplitLayers)
						}
						if divideValue > 0 {
							cfg.EffectiveLookahead = intconv.Wrap[uint32](*target.Lookahead) / divideValue
						}
					}
				}
				if cfg.Architecture == "gemma4" && cfg.BlockCount > 0 {
					populateGemma4LayerRoPE(&cfg, target.LayerTypes)
				}
				e.populateLayerOutputScales(&cfg)
				return cfg
			}
		}
	}

	if emb, ok := e.mappedTensors["token_embd.weight"]; ok && len(emb.Dims) == 2 {
		cfg.VocabularySize = intconv.To[uint32](emb.Dims[0])
		cfg.EmbeddingDim = intconv.To[uint32](emb.Dims[1])
	} else if e.provider != nil {
		for _, name := range []string{"model.embed_tokens.weight", "embed_tokens.weight", "model.language_model.embed_tokens.weight"} {
			if info, ok := e.provider.GetTensorInfo(name); ok && len(info.Dims) == 2 {
				cfg.VocabularySize = intconv.To[uint32](info.Dims[0])
				cfg.EmbeddingDim = intconv.To[uint32](info.Dims[1])
				break
			}
		}
	}

	maxLayer := -1
	for name := range e.mappedTensors {
		if strings.HasPrefix(name, "blk.") {
			parts := strings.Split(name, ".")
			if len(parts) >= 2 {
				idx, err := strconv.Atoi(parts[1])
				if err == nil && idx > maxLayer {
					maxLayer = idx
				}
			}
		}
	}
	if maxLayer < 0 && e.provider != nil {
		for _, name := range e.provider.TensorNames() {
			idx, ok := parseSafetensorsLayerIndex(name)
			if ok && idx > maxLayer {
				maxLayer = idx
			}
		}
	}
	if maxLayer >= 0 {
		cfg.BlockCount = uint32(maxLayer + 1)
	}

	if q, ok := e.mappedTensors["blk.0.attn_q.weight"]; ok && len(q.Dims) == 2 && cfg.EmbeddingDim > 0 {
		projDim := q.Dims[0]
		if intconv.To[uint32](q.Dims[1]) != cfg.EmbeddingDim {
			projDim = q.Dims[1]
		}
		headDim := uint32(64)
		if projDim%128 == 0 && projDim/128 > 0 {
			headDim = 128
		}
		cfg.HeadDim = headDim
		cfg.HeadCount = intconv.To[uint32](projDim) / headDim
		cfg.KVHeadCount = cfg.HeadCount

		if k, ok := e.mappedTensors["blk.0.attn_k.weight"]; ok && len(k.Dims) == 2 {
			kProjDim := k.Dims[0]
			if intconv.To[uint32](k.Dims[1]) != cfg.EmbeddingDim {
				kProjDim = k.Dims[1]
			}
			cfg.KVHeadCount = intconv.To[uint32](kProjDim) / headDim
		}
	} else {
		cfg.HeadCount = 32
		cfg.HeadDim = 128
		cfg.KVHeadCount = 32
	}

	if gate, ok := e.mappedTensors["blk.0.ffn_gate.weight"]; ok && len(gate.Dims) == 2 {
		if intconv.To[uint32](gate.Dims[0]) == cfg.EmbeddingDim {
			cfg.IntermediateDim = intconv.To[uint32](gate.Dims[1])
		} else {
			cfg.IntermediateDim = intconv.To[uint32](gate.Dims[0])
		}
	} else if cfg.EmbeddingDim > 0 {
		cfg.IntermediateDim = (cfg.EmbeddingDim * 8) / 3
	}

	e.populateLayerOutputScales(&cfg)
	return cfg
}

// populateGemma4LayerRoPE fills the per-layer attention shape of a Gemma 4
// stack from layer_types: a "sliding_attention" layer is windowed (head 256,
// full rotary, theta 10000), every other layer attends globally (head 512, a
// quarter rotary, proportional theta). The period of the two kinds differs by
// model size, so it is read, never assumed.
func populateGemma4LayerRoPE(cfg *formats.ModelConfig, layerTypes []string) {
	n := int(cfg.BlockCount)
	layerHeadDims := make([]uint32, n)
	layerRotaryDims := make([]uint32, n)
	layerRoPEThetas := make([]float32, n)
	layerIsSWA := make([]bool, n)
	globalTheta := float32(math.Pow(1000000.0, 128.0/512.0))
	for i := 0; i < n; i++ {
		if i < len(layerTypes) && layerTypes[i] == "sliding_attention" {
			layerHeadDims[i] = 256
			layerRotaryDims[i] = 256
			layerRoPEThetas[i] = 10000.0
			layerIsSWA[i] = true
		} else {
			layerHeadDims[i] = 512
			layerRotaryDims[i] = 128
			layerRoPEThetas[i] = globalTheta
			layerIsSWA[i] = false
		}
	}
	cfg.LayerHeadDims = layerHeadDims
	cfg.LayerRotaryDims = layerRotaryDims
	cfg.LayerRoPEThetas = layerRoPEThetas
	cfg.LayerIsSWA = layerIsSWA
}

// TODO: add comment
func (e *SafetensorsExtractor) populateLayerOutputScales(cfg *formats.ModelConfig) {
	if cfg.BlockCount == 0 {
		return
	}
	scales := make([]float32, cfg.BlockCount)
	found := false
	for i := 0; i < int(cfg.BlockCount); i++ {
		scales[i] = 1.0
		name := fmt.Sprintf("blk.%d.layer_output_scale.weight", i)
		info, ok := e.GetTensorInfo(name)
		if !ok || len(info.Data) == 0 {
			continue
		}
		var buf [4]byte
		if err := formats.DequantizeTensor(info, buf[:]); err == nil {
			v := math.Float32frombits(binary.LittleEndian.Uint32(buf[:]))
			if v > 0 && v <= 10.0 {
				scales[i] = v
			}
			found = true
		}
	}
	if found {
		cfg.LayerOutputScales = scales
	}
}

func parseSafetensorsLayerIndex(name string) (int, bool) {
	if strings.Contains(name, "audio_tower") || strings.Contains(name, "vision_tower") ||
		strings.HasPrefix(name, "visual.") || strings.Contains(name, ".visual.") {
		return -1, false
	}
	parts := strings.Split(name, ".")
	for i := 0; i < len(parts)-1; i++ {
		p := parts[i]
		if p == "layers" || p == "h" || p == "layer" || p == "blk" {
			idx, err := strconv.Atoi(parts[i+1])
			if err == nil {
				return idx, true
			}
		}
	}
	return -1, false
}
