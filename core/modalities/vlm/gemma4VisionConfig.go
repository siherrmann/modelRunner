package vlm

import (
	"encoding/json"
	"fmt"
	"os"
)

// gemma4HFConfig is the subset of a Hugging Face Gemma 4 config.json the
// vision and audio towers need. Pointer-free on purpose: a zero value means "absent",
// and Gemma4VisionSpecFromConfigJSON rejects zero for every required field.
type gemma4HFConfig struct {
	ModelType string `json:"model_type"`

	VisionSoftTokensPerImage int `json:"vision_soft_tokens_per_image"`

	TextConfig struct {
		HiddenSize int `json:"hidden_size"`
	} `json:"text_config"`

	VisionConfig struct {
		ModelType             string  `json:"model_type"`
		HiddenSize            int     `json:"hidden_size"`
		NumHiddenLayers       int     `json:"num_hidden_layers"`
		NumAttentionHeads     int     `json:"num_attention_heads"`
		HeadDim               int     `json:"head_dim"`
		IntermediateSize      int     `json:"intermediate_size"`
		PatchSize             int     `json:"patch_size"`
		PoolingKernelSize     int     `json:"pooling_kernel_size"`
		PositionEmbeddingSize int     `json:"position_embedding_size"`
		DefaultOutputLength   int     `json:"default_output_length"`
		RMSNormEps            float64 `json:"rms_norm_eps"`
		RopeParameters        struct {
			RopeTheta float64 `json:"rope_theta"`
		} `json:"rope_parameters"`
	} `json:"vision_config"`

	AudioConfig struct {
		ModelType               string  `json:"model_type"`
		HiddenSize              int     `json:"hidden_size"`
		NumHiddenLayers         int     `json:"num_hidden_layers"`
		NumAttentionHeads       int     `json:"num_attention_heads"`
		OutputProjDims          int     `json:"output_proj_dims"`
		ConvKernelSize          int     `json:"conv_kernel_size"`
		AttentionChunkSize      int     `json:"attention_chunk_size"`
		AttentionContextLeft    int     `json:"attention_context_left"`
		AttentionContextRight   int     `json:"attention_context_right"`
		AttentionLogitCap       float64 `json:"attention_logit_cap"`
		ResidualWeight          float64 `json:"residual_weight"`
		GradientClipping        float64 `json:"gradient_clipping"`
		RMSNormEps              float64 `json:"rms_norm_eps"`
		SubsamplingConvChannels []int   `json:"subsampling_conv_channels"`
		UseClippedLinears       bool    `json:"use_clipped_linears"`
	} `json:"audio_config"`
}

// Gemma4VisionSpecFromConfigJSON derives the vision tower's VisionEncoderSpec
// from a Hugging Face Gemma 4 config.json (the one sitting next to
// model.safetensors), so every Gemma 4 size -- E2B, E4B, and whatever follows
// -- is described by its own checkpoint instead of an E4B preset.
//
// LLMHiddenDim is text_config.hidden_size (the projection output must equal
// the text decoder's width), MaxSoftTokens is vision_soft_tokens_per_image
// (falling back to vision_config.default_output_length), and the rest comes
// from vision_config. A missing or non-positive required field is an error
// naming the JSON path of the field; there is no silent fallback to E4B values.
func Gemma4VisionSpecFromConfigJSON(configPath string) (*VisionEncoderSpec, error) {
	raw, err := os.ReadFile(configPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("gemma4 config %q: %w", configPath, err)
	}
	var c gemma4HFConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("gemma4 config %q: invalid JSON: %w", configPath, err)
	}
	if c.ModelType != "gemma4" {
		return nil, fmt.Errorf("gemma4 config %q: model_type is %q, expected \"gemma4\"", configPath, c.ModelType)
	}
	v := &c.VisionConfig
	if v.ModelType != "" && v.ModelType != "gemma4_vision" {
		return nil, fmt.Errorf("gemma4 config %q: vision_config.model_type is %q, expected \"gemma4_vision\"", configPath, v.ModelType)
	}

	maxSoft := c.VisionSoftTokensPerImage
	maxSoftField := "vision_soft_tokens_per_image"
	if maxSoft == 0 {
		maxSoft, maxSoftField = v.DefaultOutputLength, "vision_config.default_output_length"
	}
	for _, req := range []struct {
		field string
		value int
	}{
		{"text_config.hidden_size", c.TextConfig.HiddenSize},
		{"vision_config.hidden_size", v.HiddenSize},
		{"vision_config.num_hidden_layers", v.NumHiddenLayers},
		{"vision_config.num_attention_heads", v.NumAttentionHeads},
		{"vision_config.head_dim", v.HeadDim},
		{"vision_config.intermediate_size", v.IntermediateSize},
		{"vision_config.patch_size", v.PatchSize},
		{"vision_config.pooling_kernel_size", v.PoolingKernelSize},
		{"vision_config.position_embedding_size", v.PositionEmbeddingSize},
		{maxSoftField, maxSoft},
	} {
		if req.value <= 0 {
			return nil, fmt.Errorf("gemma4 config %q: %s is missing or not positive (got %d)", configPath, req.field, req.value)
		}
	}
	if v.RMSNormEps <= 0 {
		return nil, fmt.Errorf("gemma4 config %q: vision_config.rms_norm_eps is missing or not positive (got %g)", configPath, v.RMSNormEps)
	}
	if v.RopeParameters.RopeTheta <= 0 {
		return nil, fmt.Errorf("gemma4 config %q: vision_config.rope_parameters.rope_theta is missing or not positive (got %g)", configPath, v.RopeParameters.RopeTheta)
	}
	if v.NumAttentionHeads*v.HeadDim != v.HiddenSize {
		return nil, fmt.Errorf("gemma4 config %q: vision_config.num_attention_heads (%d) * head_dim (%d) != hidden_size (%d)",
			configPath, v.NumAttentionHeads, v.HeadDim, v.HiddenSize)
	}

	return &VisionEncoderSpec{
		HiddenDim: v.HiddenSize, NumLayers: v.NumHiddenLayers, NumHeads: v.NumAttentionHeads,
		HeadDim: v.HeadDim, IntermediateSize: v.IntermediateSize, PatchSize: v.PatchSize,
		PoolingKernelSize: v.PoolingKernelSize, RMSNormEps: float32(v.RMSNormEps), RopeTheta: float32(v.RopeParameters.RopeTheta),
		LLMHiddenDim: c.TextConfig.HiddenSize, PositionEmbeddingSize: v.PositionEmbeddingSize,
		MaxSoftTokens: maxSoft,
	}, nil
}
