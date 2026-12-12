// Component and assembled model specs.
package model

// BlockConfig describes the parameters of an individual layer block within a model pipeline.
type BlockConfig struct {
	Index          int    `json:"index"`
	Type           string `json:"type"` // "resblock", "spatial_transformer", "mmdit", "downsample", "upsample"
	InChannels     int    `json:"in_channels"`
	OutChannels    int    `json:"out_channels"`
	NumHeads       int    `json:"num_heads"`
	HasTransformer bool   `json:"has_transformer"`
}

// VAESpec describes parameters for 2D/3D VAE encoders and decoders.
type VAESpec struct {
	InChannels       int   `json:"in_channels"`
	OutChannels      int   `json:"out_channels"`
	LatentChannels   int   `json:"latent_channels"`
	DownsampleFactor int   `json:"downsample_factor"`
	BlockChannels    []int `json:"block_channels"`
}

// CLIPSpec describes CLIP text encoder architecture parameters.
type CLIPSpec struct {
	VocabSize    int `json:"vocab_size"`
	EmbedDim     int `json:"embed_dim"`
	NumLayers    int `json:"num_layers"`
	NumHeads     int `json:"num_heads"`
	MaxPosition  int `json:"max_position"`
	Intermediate int `json:"intermediate_dim"`
}

// UNetSpec describes UNet stage resolutions and block parameters.
type UNetSpec struct {
	InChannels           int   `json:"in_channels"`
	OutChannels          int   `json:"out_channels"`
	ModelChannels        int   `json:"model_channels"`
	ChannelMult          []int `json:"channel_mult"`
	NumResBlocks         int   `json:"num_res_blocks"`
	AttentionResolutions []int `json:"attention_resolutions"`
	TransformerDepth     []int `json:"transformer_depth"`
	ContextDim           int   `json:"context_dim"`
	NumHeads             int   `json:"num_heads"`
	HeadDim              int   `json:"head_dim"`
}

// DiTSpec describes Diffusion Transformer (DiT / MMDiT) layout.
type DiTSpec struct {
	DoubleBlocks int `json:"double_blocks"`
	SingleBlocks int `json:"single_blocks"`
	InChannels   int `json:"in_channels"`
	PatchSize    int `json:"patch_size"`
	TextDim      int `json:"text_dim"`
	VectorDim    int `json:"vector_dim"`
	NumHeads     int `json:"num_heads"`
	HeadDim      int `json:"head_dim"`
}

// VisionSpec describes vision encoder parameters.
type VisionSpec struct {
	VisionDim       int `json:"vision_dim"`
	PatchSize       int `json:"patch_size"`
	ImageSize       int `json:"image_size"`
	NumVisionLayers int `json:"num_vision_layers"`
	NumHeads        int `json:"num_heads"`

	// The fields below are specific to Gemma 4's vision tower (a RoPE-based
	// ViT, architecturally unrelated to Gemma 3n's MobileNetV5 encoder or
	// to this codebase's other two vision towers, SigLIP and Qwen2.5-VL's
	// windowed ViT) -- see modalities/vlm/gemma4Vision*.go's package doc
	// comment for how each value was confirmed against the real
	// google/gemma-4-E4B-it checkpoint and the real transformers source.
	IntermediateSize      int     `json:"intermediate_size,omitempty"`
	HeadDim               int     `json:"head_dim,omitempty"`
	RMSNormEps            float32 `json:"rms_norm_eps,omitempty"`
	RopeTheta             float32 `json:"rope_theta,omitempty"`
	PoolingKernelSize     int     `json:"pooling_kernel_size,omitempty"`
	MaxSoftTokens         int     `json:"max_soft_tokens,omitempty"`
	PositionEmbeddingSize int     `json:"position_embedding_size,omitempty"`
	ImageTokenID          int     `json:"image_token_id,omitempty"`
	// LLMHiddenDim is the target text model's hidden size the vision
	// tower's embedding_projection maps into (2560 for Gemma 4 E4B) --
	// kept here rather than re-derived at call time since the vision
	// encoder can run standalone, before any text model is loaded.
	LLMHiddenDim int `json:"llm_hidden_dim,omitempty"`
}

// AudioSpec describes speech and audio encoder parameters (e.g. FastConformer / Nemotron / Whisper).
type AudioSpec struct {
	NMels              int `json:"n_mels"`
	SubsamplingFactor  int `json:"subsampling_factor"`
	EncoderLayers      int `json:"encoder_layers"`
	EncoderDim         int `json:"encoder_dim"`
	NumHeads           int `json:"num_heads"`
	ConvKernelSize     int `json:"conv_kernel_size"`
	VocabSize          int `json:"vocab_size"`
	BlankID            int `json:"blank_id"`
	SlidingWindow      int `json:"sliding_window"`
	NumLookaheadTokens int `json:"num_lookahead_tokens"`

	// HeadType selects the decoder head: "ctc" (default/zero value, a plain
	// linear+greedy-CTC head, e.g. Parakeet CTC) or "rnnt" (an RNN-Transducer
	// predictor+joint head, e.g. Nemotron 3.5 ASR Streaming). See
	// modalities/audio's nemotronRNNT.go for the rnnt forward/decode path.
	HeadType string `json:"head_type,omitempty"`

	// LeftContext/RightContext are the att_context_size of a NeMo
	// "chunked_limited" cache-aware encoder (offline_left_ctx /
	// offline_right_ctx): frames form chunks of RightContext+1 that attend to
	// their own chunk and the LeftContext/(RightContext+1) chunks before it.
	// Both zero means full self-attention, e.g. for a non-streaming
	// architecture.
	LeftContext  int `json:"left_context,omitempty"`
	RightContext int `json:"right_context,omitempty"`

	// RNNT predictor/joint network dimensions (only meaningful when
	// HeadType == "rnnt").
	PredHidden int `json:"pred_hidden,omitempty"`
	PredLayers int `json:"pred_layers,omitempty"`
	JointDim   int `json:"joint_dim,omitempty"`

	// Language-ID "prompt" fusion (only meaningful when HeadType ==
	// "rnnt"): a NumPrompts-wide one-hot language vector is broadcast
	// across time, concatenated with the encoder's per-frame embedding,
	// and projected by a 2-layer MLP of width PromptIntermediateSize
	// before the joint network. DefaultPromptID selects the language
	// when the caller does not specify one (101 == "auto" for Nemotron
	// 3.5 ASR Streaming).
	NumPrompts             int `json:"num_prompts,omitempty"`
	PromptIntermediateSize int `json:"prompt_intermediate_size,omitempty"`
	DefaultPromptID        int `json:"default_prompt_id,omitempty"`

	// MaxSymbolsPerStep bounds greedy RNNT decoding's per-frame emission
	// loop (NeMo default semantics: stop emitting for the current encoder
	// frame once this many non-blank tokens have come out of it).
	MaxSymbolsPerStep int `json:"max_symbols_per_step,omitempty"`
}

// ModelSpec encapsulates total architecture and hyperparameter configurations.
type ModelSpec struct {
	Family                Family            `json:"family"`
	Architecture          string            `json:"architecture"`
	BlockCount            int               `json:"block_count"`
	HiddenDim             int               `json:"hidden_dim"`
	HeadCount             int               `json:"head_count"`
	KVHeadCount           int               `json:"kv_head_count"`
	HeadDim               int               `json:"head_dim"`
	IntermediateDim       int               `json:"intermediate_dim"`
	LayerIntermediateDims []int             `json:"layer_intermediate_dims,omitempty"`
	NormType              NormType          `json:"norm_type"`
	NormEPS               float32           `json:"norm_eps"`
	ActType               ActType           `json:"act_type"`
	PosEmbedType          PosEmbedType      `json:"pos_embed_type"`
	RopeTheta             float32           `json:"rope_theta"`
	VocabularySize        int               `json:"vocabulary_size"`
	ContextLength         int               `json:"context_length"`
	UNet                  *UNetSpec         `json:"unet,omitempty"`
	DiT                   *DiTSpec          `json:"dit,omitempty"`
	Vision                *VisionSpec       `json:"vision,omitempty"`
	Audio                 *AudioSpec        `json:"audio,omitempty"`
	Metadata              map[string]string `json:"metadata,omitempty"`
}

// TODO: add comment
func (s *ModelSpec) GetHeadDim() int {
	if s.HeadDim > 0 {
		return s.HeadDim
	}
	if s.HeadCount > 0 {
		return s.HiddenDim / s.HeadCount
	}
	return 64
}

// TODO: add comment
func (s *ModelSpec) GetKVHeadCount() int {
	if s.KVHeadCount > 0 {
		return s.KVHeadCount
	}
	return s.HeadCount
}

// ==============================================================================
// MODEL WEIGHT CONTAINER STRUCTURES
// ==============================================================================
