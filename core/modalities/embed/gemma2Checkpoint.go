package embed

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// gemma2Config is the subset of an EmbeddingGemma 2 config.json the Go port
// needs (text tower, vision tower, audio tower, placeholder token ids). Field
// names follow the HF config so the JSON decodes directly.
type gemma2Config struct {
	ModelType string `json:"model_type"`

	Text struct {
		HiddenSize         int      `json:"hidden_size"`
		HiddenSizePerLayer int      `json:"hidden_size_per_layer_input"`
		IntermediateSize   int      `json:"intermediate_size"`
		NumLayers          int      `json:"num_hidden_layers"`
		NumHeads           int      `json:"num_attention_heads"`
		NumKVHeads         int      `json:"num_key_value_heads"`
		HeadDim            int      `json:"head_dim"`
		EmbeddingDim       int      `json:"embedding_dim"`
		VocabSize          int      `json:"vocab_size"`
		SlidingWindow      int      `json:"sliding_window"`
		RMSNormEps         float32  `json:"rms_norm_eps"`
		LayerTypes         []string `json:"layer_types"`
		PadTokenID         int32    `json:"pad_token_id"`
		BOSTokenID         int32    `json:"bos_token_id"`
		EOSTokenID         int32    `json:"eos_token_id"`
		PerLayerConfig     map[string]struct {
			HeadDim    int `json:"head_dim"`
			NumKVHeads int `json:"num_key_value_heads"`
		} `json:"per_layer_config"`
		RopeParameters map[string]struct {
			RopeTheta float32 `json:"rope_theta"`
		} `json:"rope_parameters"`
	} `json:"text_config"`

	Vision *struct {
		HiddenSize            int     `json:"hidden_size"`
		IntermediateSize      int     `json:"intermediate_size"`
		NumLayers             int     `json:"num_hidden_layers"`
		NumHeads              int     `json:"num_attention_heads"`
		HeadDim               int     `json:"head_dim"`
		PatchSize             int     `json:"patch_size"`
		PoolingKernelSize     int     `json:"pooling_kernel_size"`
		PositionEmbeddingSize int     `json:"position_embedding_size"`
		DefaultOutputLength   int     `json:"default_output_length"`
		RMSNormEps            float32 `json:"rms_norm_eps"`
		Standardize           bool    `json:"standardize"`
		RopeParameters        struct {
			RopeTheta float32 `json:"rope_theta"`
		} `json:"rope_parameters"`
	} `json:"vision_config"`

	Audio *struct {
		HiddenSize              int     `json:"hidden_size"`
		NumLayers               int     `json:"num_hidden_layers"`
		NumHeads                int     `json:"num_attention_heads"`
		OutputProjDims          int     `json:"output_proj_dims"`
		AttentionChunkSize      int     `json:"attention_chunk_size"`
		AttentionContextLeft    int     `json:"attention_context_left"`
		AttentionContextRight   int     `json:"attention_context_right"`
		AttentionLogitCap       float32 `json:"attention_logit_cap"`
		ConvKernelSize          int     `json:"conv_kernel_size"`
		ResidualWeight          float32 `json:"residual_weight"`
		GradientClipping        float64 `json:"gradient_clipping"`
		RMSNormEps              float32 `json:"rms_norm_eps"`
		SubsamplingConvChannels []int   `json:"subsampling_conv_channels"`
		UseClippedLinears       bool    `json:"use_clipped_linears"`
	} `json:"audio_config"`

	ImageTokenID int32 `json:"image_token_id"`
	AudioTokenID int32 `json:"audio_token_id"`
	VideoTokenID int32 `json:"video_token_id"`
	BOITokenID   int32 `json:"boi_token_id"`
	EOITokenID   int32 `json:"eoi_token_id"`
	BOATokenID   int32 `json:"boa_token_id"`
	EOATokenID   int32 `json:"eoa_token_index"`
}

// gemma2Checkpoint is an opened EmbeddingGemma 2 HF directory (config.json +
// model.safetensors + tokenizer.json). Tensor names are the ones in the
// safetensors file ("language_model.layers.0...", "vision_tower...",
// "audio_tower...", "embed_vision...", "embed_audio...").
type gemma2Checkpoint struct {
	Dir    string
	Cfg    gemma2Config
	Reader *safetensors.Reader
}

// isGemma2Dir reports whether dir holds an EmbeddingGemma 2 checkpoint
// (config.json with model_type "embedding_gemma2").
func isGemma2Dir(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return false
	}
	var probe struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &probe) == nil && probe.ModelType == "embedding_gemma2"
}

func openGemma2Checkpoint(dir string) (*gemma2Checkpoint, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("embed: read config.json: %w", err)
	}
	var cfg gemma2Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("embed: parse config.json: %w", err)
	}
	if cfg.ModelType != "embedding_gemma2" {
		return nil, fmt.Errorf("embed: %s is model_type %q, not embedding_gemma2", dir, cfg.ModelType)
	}
	r, err := safetensors.ParseFileWithDirectDisk(filepath.Join(dir, "model.safetensors"), false)
	if err != nil {
		return nil, fmt.Errorf("embed: open model.safetensors: %w", err)
	}
	return &gemma2Checkpoint{Dir: dir, Cfg: cfg, Reader: r}, nil
}

func (c *gemma2Checkpoint) Close() error {
	if c == nil || c.Reader == nil {
		return nil
	}
	return c.Reader.Close()
}

// modelPrefixProvider presents the checkpoint under the "model." prefix the
// Gemma 4 tower loaders in modalities/vlm expect ("model.vision_tower...",
// "model.embed_vision...", "model.audio_tower...", "model.embed_audio..."):
// EmbeddingGemma 2 stores the same tensors without it.
type modelPrefixProvider struct {
	inner *safetensors.Reader
}

func (p modelPrefixProvider) strip(name string) string {
	return strings.TrimPrefix(name, "model.")
}

func (p modelPrefixProvider) HasTensor(name string) bool { return p.inner.HasTensor(p.strip(name)) }

func (p modelPrefixProvider) TensorNames() []string {
	names := p.inner.TensorNames()
	out := make([]string, len(names))
	for i, n := range names {
		out[i] = "model." + n
	}
	return out
}

func (p modelPrefixProvider) GetTensorFloat32(name string) ([]float32, error) {
	return p.inner.GetTensorFloat32(p.strip(name))
}
