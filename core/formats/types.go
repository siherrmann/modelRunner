package formats

// ArchNemoChonk is the architecture name of Mistral 5 Nano, as in its GGUFs.
const ArchNemoChonk = "nemochonk"

// ModelConfig contains the parsed model architecture and hyper-parameters.
type ModelConfig struct {
	Architecture                 string
	ContextLength                uint32
	EmbeddingDim                 uint32
	BlockCount                   uint32
	HeadCount                    uint32
	HeadDim                      uint32
	GlobalHeadDim                uint32
	KVHeadCount                  uint32
	IntermediateDim              uint32
	LayerIntermediateDims        []uint32
	LayerHeadCounts              []uint32
	LayerKVHeadCounts            []uint32
	LayerHeadDims                []uint32
	LayerRotaryDims              []uint32
	LayerRoPEThetas              []float32
	LayerIsSWA                   []bool
	PartialRotaryFactor          float32
	ActivationType               string
	RMSNormEPS                   float32
	RopeTheta                    float32
	ScalingFactor                float32
	FinalLogitSoftcapping        float32
	AttnSoftcapping              float32
	EmbeddingScale               float32
	LayerOutputScales            []float32
	VocabularySize               uint32
	SlidingWindow                uint32
	EmbeddingLengthPerLayerInput uint32
	SharedKVLayers               uint32
	SharedKVLayerIndex           uint32
	ExpertCount                  uint32
	ExpertUsedCount              uint32

	// Routed mixture of experts (any architecture that reports <arch>.expert_count). Kept apart from ExpertCount
	// above so architectures that never wired MoE do not change behaviour just because their GGUF carries the key.
	RoutedExperts     uint32 // <arch>.expert_count
	RoutedExpertsUsed uint32 // <arch>.expert_used_count
	RoutedExpertFF    uint32 // <arch>.expert_feed_forward_length (width of one routed expert)
	SharedExpertFF    uint32 // <arch>.expert_shared_feed_forward_length (0 = no shared expert)
	RouterSigmoid     bool   // <arch>.expert_gating_func == 2 (sigmoid scores; 1 = softmax)
	RouterRenorm      bool   // <arch>.expert_weights_norm
	RouterScale       float32
	LayerIsMoE        []bool // per block: routed-expert FFN (else dense); nil when the model has no routed experts
	LayerNoRoPE       []bool // per block: no positional encoding on this layer
	HasAttnSinks      bool   // blocks carry blk.N.attn_sinks.weight (learned per-head attention sink)

	// Inkling holds the architecture facts of the Inkling 2 family (GGUF architectures "inkling2" / "inkling2_loop");
	// nil for every other checkpoint.
	Inkling *InklingConfig

	// Qwen4 holds the architecture facts of the Qwen4 MoE family (HF model_type "qwen4_moe"); nil for every other
	// checkpoint.
	Qwen4 *Qwen4Config

	// NemoChonk holds the architecture facts of Mistral 5 Nano (GGUF architecture "nemochonk"); nil for every other checkpoint.
	NemoChonk *NemoChonk

	// HyperStreams is the number of parallel residual streams of a token (<arch>.hyper_connection.count), 0 = one ordinary residual stream.
	HyperStreams uint32

	// Sparse attention over key blocks: beyond SparseTopK tokens of context, attention sees only the SparseTopK tokens (in blocks of SparseBlock)
	// that an index of SparseHeads query heads of width SparseKeyDim picks. SparseBlock 0 = dense attention.
	SparseHeads, SparseKeyDim, SparseTopK, SparseBlock uint32

	// UnpaddedVocab is the number of rows of the LM head that are tokens, 0 = the checkpoint does not say.
	UnpaddedVocab uint32

	// Multi-token-prediction (MTP) accounting. Some checkpoints ship trailing
	// blocks that are NOT part of the main forward pass: a "next-N" module
	// that drafts future tokens from the final hidden state plus the next
	// token's embedding. Qwen3.5 is the case in hand -- its GGUF reports
	// block_count=65 with nextn_predict_layers=1, where blk.64 carries a
	// complete transformer layer AND four nextn.* tensors (enorm, hnorm,
	// eh_proj, shared_head_norm).
	//
	// That block cannot be run as a 65th transformer layer: its attention and
	// FFN are trained on eh_proj(concat(hnorm(h), enorm(e_next))), a
	// 2*embedding-wide input, not on the residual stream directly. Feeding it
	// the plain hidden state is out of distribution and corrupts the final
	// hidden state before the LM head.
	//
	// So BlockCount is the MAIN stack depth (blocks 0 .. BlockCount-1) with
	// the MTP blocks already subtracted -- the same thing llama.cpp does --
	// and the two fields below preserve what was subtracted, so an MTP draft
	// head can still find its weights at blocks [BlockCount, TotalBlockCount).
	// MTPPredictLayers is 0 for every checkpoint without an MTP module, which
	// makes BlockCount == TotalBlockCount and this whole concern inert.
	//
	// An architecture whose draft head runs (NemoChonk) keeps the MTP blocks in BlockCount instead: they get weights, experts and K/V like
	// every other block. DraftLayers counts them; they are the last ones, and neither Trunk nor Visits includes them.
	MTPPredictLayers uint32
	TotalBlockCount  uint32
	DraftLayers      uint32

	// BlockDiffusion marks a checkpoint converted from an autoregressive model into a masked diffusion model
	// (dLLM's AR-to-diffusion "a2d-*" model types): the weights are the original architecture's, but attention
	// sees a whole block in both directions and each position predicts its own (masked) token, so it is decoded
	// by denoising blocks, not token by token.
	BlockDiffusion bool

	// Bidirectional-encoder fields (BERT/DeBERTa/RoBERTa-family: embedders,
	// cross-encoder rerankers, GLiNER-style extractors). VocabularySize and
	// ContextLength (max_position_embeddings) double as the encoder's vocab
	// size and max sequence length -- unlike RMSNormEPS, LayerNormEPS is kept
	// as its own field rather than reused, since BERT's LayerNorm epsilon
	// (typically 1e-12) is a different normalization scheme at a different
	// scale, not just a differently-named copy of the same constant.
	TypeVocabSize uint32
	LayerNormEPS  float32

	// DeBERTa-v2/v3 disentangled attention (architecture "deberta"). All
	// zero-valued for every other architecture. See
	// modelrunner/modalities/encoder/disentangled.go for the mechanism
	// these describe -- content-to-content, content-to-position, and
	// position-to-content attention score terms over a shared, relative-
	// position-indexed embedding table (RelEmbeddings*) rather than
	// absolute position embeddings.
	RelativeAttention   bool
	PositionBuckets     uint32 // rel_embeddings table has 2x this many rows
	PosAttTypeC2P       bool
	PosAttTypeP2C       bool
	ShareAttKey         bool // true: c2p/p2c reuse the layer's own query_proj/key_proj; false: separate pos_query_proj/pos_key_proj weights (not yet supported)
	NormRelEmbeddings   bool // norm_rel_ebd contains "layer_norm": apply encoder.LayerNorm to rel_embeddings once before use
	PositionBiasedInput bool // whether absolute position embeddings are added to the embedding sum at all (false for deberta-v3)

	// RoBERTa-family absolute position embedding offset (architecture "bert"
	// checkpoints whose real tokenizer is RoBERTa's: roberta, xlm-roberta,
	// camembert, and the xlm-token/SubwordXLM architecture SaT is built on).
	// These shift every position index by PositionIDOffset instead of
	// starting at 0 -- see transformers.models.roberta.modeling_roberta.
	// create_position_ids_from_input_ids, which offsets by pad_token_id+1.
	// Zero (no offset, i.e. plain BERT's own 0-indexed positions) for every
	// other architecture.
	PositionIDOffset uint32

	// SaT's bidirectional-with-limited-lookahead attention (config.json's
	// own "lookahead"/"lookahead_split_layers" fields -- see
	// modelrunner/modalities/encoder/attention.go's LookaheadAttention doc
	// comment for the mechanism): token i attends to every token j <= i
	// (unrestricted past) but only up to EffectiveLookahead tokens ahead
	// (j <= i+EffectiveLookahead), never full bidirectional attention.
	// HasLookaheadMask is false (the zero value) for every other
	// architecture, including the degenerate EffectiveLookahead==0 case
	// (attend to zero tokens ahead) which HasLookaheadMask alone
	// distinguishes from "masking is off entirely".
	HasLookaheadMask   bool
	EffectiveLookahead uint32

	// Hybrid linear-attention / state-space layers (e.g. Qwen3.5's "qwen35"
	// arch -- Gated DeltaNet layers alternating with regular full attention).
	// LayerIsLinearAttn is nil for architectures with no such layers.
	LayerIsLinearAttn []bool
	SSMConvKernel     uint32 // depthwise causal conv1d kernel size
	SSMGroupCount     uint32 // number of k/key heads (repeat-interleaved up to the v-head count)
	SSMInnerSize      uint32 // value_dim = num_v_heads * head_v_dim
	SSMStateSize      uint32 // head_k_dim == head_v_dim (the recurrent state is [num_v_heads, StateSize, StateSize])
	SSMTimeStepRank   uint32 // number of v/value heads

	// Values exactly as the checkpoint states them (0 / nil = the key is absent). The derived per-layer fields above encode the inference
	// engine's own layout (Gemma 4's layer pattern, its proportional RoPE as a partial rotary); an engine that derives its own layout from
	// the checkpoint -- the training engine, modelrunner/training/arch -- reads these instead. All keys carry the general.architecture prefix.
	KeyLength             uint32  // <arch>.attention.key_length
	KeyLengthSWA          uint32  // <arch>.attention.key_length_swa
	RopeDimensionCount    uint32  // <arch>.rope.dimension_count
	RopeDimensionCountSWA uint32  // <arch>.rope.dimension_count_swa
	RopeThetaSWA          float32 // <arch>.rope.freq_base_swa
	SlidingWindowPattern  []bool  // <arch>.attention.sliding_window_pattern (true = sliding-window layer)
	RopePattern           []bool  // <arch>.attention.rope_pattern (false = no positional encoding)
	FullAttentionInterval uint32  // <arch>.full_attention_interval (hybrid models: every n-th layer is full attention)
	LeadingDenseBlocks    uint32  // <arch>.leading_dense_block_count (dense FFN layers before the first routed-expert layer)
}

// Hadamard describes a Hadamard-folded checkpoint (Prism ternary Bonsai, GGUF metadata "prism.hadamard.*"): every listed weight matrix
// was multiplied offline by a normalized Walsh-Hadamard rotation, one per Block-wide piece of its input, preceded by a +-1 sign vector per
// input width; the activations feeding those matrices are rotated the same way at run time.
type Hadamard struct {
	Block        int
	Signs        map[int][]float32 // sign vector per input width
	Widths       []int             // the input widths in file order (Signs concatenated in this order is sign_values)
	Folded       map[string]bool   // weight names stored rotated (prism.hadamard.weight_names)
	Blocks       map[string]int    // per folded weight its transform width (prism.hadamard.block_sizes, Block where unstated)
	InverseEmbed bool              // token_embd.weight is stored in the rotated basis (rotate rows back after the lookup)
	GDNVGrouped  bool              // the Gated DeltaNet value projection is rotated per key-head group (prism.hadamard.gdn_v_grouped)
}

// TensorInfo represents a parsed tensor's metadata and data pointer.
type TensorInfo struct {
	Name        string
	Dims        []uint64
	Type        uint32 // ggml_type enum
	Offset      uint64 // relative to start of tensor data block
	Data        []byte // zero-copy slice of mapped memory
	SizeInBytes uint64 // computed size
}

// LayerWeightExtractor defines the weight retrieval interface across GGUF and ONNX.
type LayerWeightExtractor interface {
	GetModelConfig() ModelConfig
	ExtractLayerWeights(layerIdx int) (map[string][]byte, error)
	GetNonLayerWeights() (map[string][]byte, error)
	GetTensorInfo(name string) (TensorInfo, bool)
}

// Qwen4Config is the Qwen4 (Qwen/Qwen4-*, HF model_type "qwen4_moe") part of a ModelConfig, read from the text config
// of config.json. The residual stream of a token is HCCount streams of EmbeddingDim floats (hyper-connections); the
// linear-attention layers are Gated DeltaNet (LayerIsLinearAttn, the SSM* fields), the others full attention with a
// gated query (QSA), and every layer's FFN is a routed MoE with a sigmoid-gated shared expert.
type Qwen4Config struct {
	HCCount   int // hc_count: residual streams per token
	HCLowRank int // hc_lowrank: rank of the stream-mixing projection

	// Hashed n-gram per-layer embedding (PLE).
	PLELayers          []int  // 0-based decoder layers carrying a PLE (config.json ple_layer_ids is 1-based)
	NgramSize          int    // ngram_size: the longest n-gram (2..NgramSize are hashed)
	HeadsPerNgram      int    // heads_per_ngram: hash heads per n-gram length
	NgramVocabSizeBase int    // ngram_vocab_size_base: the head vocabularies are the primes after it
	PLEEmbedDim        int    // ple_embed_dim: width of the concatenated n-gram embedding
	PLEConvKernel      int    // ple_conv_kernel_size: taps of the dilated PLE convolution (dilation NgramSize)
	Seed               uint64 // seed of the hash multipliers
	EOS                uint32 // the token that starts a new n-gram segment and pads the context

	// The QSA indexer: beyond IndexerBudget+IndexerCompress-1 tokens of context, attention sees only the
	// top IndexerBudget/IndexerCompress groups of IndexerCompress tokens (plus the incomplete tail group).
	IndexerHeads, IndexerHeadDim, IndexerBudget, IndexerCompress int
}

// InklingConfig is the Inkling 2 (thinkingmachines/Inkling-2-*) part of a ModelConfig, read from the llama.cpp GGUF keys
// of the "inkling2" / "inkling2_loop" architectures.
type InklingConfig struct {
	BlockSize     int     // <arch>.attn_res.block_size: a residual stream restarts every BlockSize layers
	ConvKernel    int     // <arch>.shortconv.l_cache: taps of the causal short convolutions
	RelLength     int     // <arch>.attention.relative_length: width of the relative-position projection
	RelExtent     int     // <arch>.attention.relative_extent: bias table length of the full-attention layers
	QKClip        float32 // <arch>.attention.qk_clip: L2 cap of every Q and K head row
	RelClip       float32 // <arch>.attention.relative_clip: L2 cap of the relative-position rows
	LogFloor      float32 // <arch>.attention.log_scale_floor
	LogAlpha      float32 // <arch>.attention.log_scale_alpha
	SituBeta      float32 // <arch>.activation.situ_beta: gate cap of the SiTU expert activation
	SituLinBeta   float32 // <arch>.activation.situ_linear_beta: up cap of the SiTU expert activation
	VocabPadded   int     // <arch>.vocab_size: rows of token_embd / output
	VocabUnpadded int     // <arch>.vocab_size_unpadded: real vocabulary
	// Looped core (inkling2_loop): layers [LoopStart, LoopEnd) run LoopCount times with shared weights; every pass after
	// the first mixes a message from the previous pass into the inputs through rank-GateRank controllers.
	Loop                         bool
	LoopStart, LoopEnd, LoopPass int
	GateRank                     int
}

// Visits lists the physical layer of every layer application in execution order (prelude, LoopPass passes of the core,
// coda); a model without a loop visits each layer once.
func (c *InklingConfig) Visits(numLayers int) []int {
	if c == nil || !c.Loop {
		out := make([]int, numLayers)
		for i := range out {
			out[i] = i
		}
		return out
	}
	var out []int
	for l := 0; l < c.LoopStart; l++ {
		out = append(out, l)
	}
	for p := 0; p < c.LoopPass; p++ {
		for l := c.LoopStart; l < c.LoopEnd; l++ {
			out = append(out, l)
		}
	}
	for l := c.LoopEnd; l < numLayers; l++ {
		out = append(out, l)
	}
	return out
}

// Trunk is the number of blocks in front of the draft head.
func (c ModelConfig) Trunk() int { return int(c.BlockCount - c.DraftLayers) }

// Visits lists the blocks a token passes, in execution order: every block of the trunk once, or the order of a looped core.
func (c ModelConfig) Visits() []int { return c.Inkling.Visits(c.Trunk()) }
