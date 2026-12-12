// Package vlm's Gemma4 vision support (gemma4Vision*.go) ports Google
// Gemma 4's real vision tower: a RoPE-based Vision Transformer, NOT
// Gemma 3n's MobileNetV5 CNN encoder and NOT this package's other two
// vision towers (SigLIP for SmolVLM, Qwen2.5-VL's windowed ViT) -- Gemma 4
// introduced a genuinely new, third vision architecture. Every dimension,
// tensor name, and formula below was cross-checked against two real
// sources rather than assumed:
//
//  1. The real published checkpoint, google/gemma-4-E4B-it on HuggingFace:
//     its config.json (vision_config: hidden_size=768, num_hidden_layers=16,
//     num_attention_heads=12, head_dim=64, intermediate_size=3072,
//     patch_size=16, pooling_kernel_size=3, rope_parameters.rope_theta=100,
//     rms_norm_eps=1e-6) and a byte-range read of model.safetensors's own
//     header (real tensor names: model.vision_tower.patch_embedder.*,
//     model.vision_tower.encoder.layers.N.*, model.embed_vision.*).
//  2. The real transformers source (huggingface/transformers,
//     src/transformers/models/gemma4/modeling_gemma4.py and
//     image_processing_gemma4.py), for the exact patch-flatten order,
//     the factorized 2D position-embedding lookup, the axial RoPE
//     frequency/pairing formula, the pooling arithmetic, and the
//     aspect-ratio-preserving resize algorithm.
//
// Scope: this implements real, GPU-dispatched single-image inference
// (patch embed -> 16 encoder layers -> spatial pool -> projection into the
// text model's embedding space), matching this package's existing
// SigLIP/Qwen2.5-VL vision towers' own scope. Batched multi-image encoding
// with padding (the real model supports it; see modeling_gemma4.py's
// padding_positions handling) is not implemented -- every current
// production caller in this codebase (Gemma4Runner.CreateCompletion) processes one
// image at a time too.
package vlm

import "github.com/siherrmann/gpuer/backend"

// Gemma4ClipBounds holds one Gemma4ClippableLinear's real calibrated
// activation-clamp range: modeling_gemma4.py's Gemma4ClippableLinear.forward
// unconditionally clamps its input to [InMin, InMax] BEFORE the matmul and
// its output to [OutMin, OutMax] AFTER it, whenever the checkpoint's
// use_clipped_linears=true -- which google/gemma-4-E4B-it's vision tower is
// (config.json's vision_config.use_clipped_linears=true, and every
// self_attn/mlp linear in this checkpoint's real model.safetensors carries
// real, finite, per-tensor .input_min/.input_max/.output_min/.output_max
// scalars, e.g. layer 0's q_proj: input in [-6.375, 6.3125], NOT the
// placeholder +-inf a "use_clipped_linears=true but uncalibrated" checkpoint
// would carry). This is NOT a quantization dequantization step (an earlier
// version of this port's loader comment mistakenly assumed that and skipped
// it) -- it runs on every forward pass regardless of dtype/quantization, and
// skipping it was confirmed (via a real Python/transformers reference trace
// against this exact checkpoint and image) to compound layer over layer into
// a completely different final embedding: cosine similarity against the real
// reference dropped to 0.97 after layer 0, 0.35 by layer 15, and 0.10 at the
// final projected embedding -- exactly the "well-formed but semantically
// wrong" symptom this whole investigation started from.
type Gemma4ClipBounds struct {
	InMin, InMax, OutMin, OutMax float32
}

// Gemma4VisionEncoderLayer holds one ViT block's weights. The sandwich-norm
// structure (a norm before AND after both the attention and MLP sub-layers)
// and per-head QK RMSNorm (no learned scale on V) match Gemma2/3's text
// decoder conventions, carried into this vision tower too -- confirmed
// against Gemma4VisionEncoderLayer.forward and Gemma4VisionAttention.forward
// in modeling_gemma4.py, not assumed by analogy.
type Gemma4VisionEncoderLayer struct {
	InputNormW           backend.DevicePtr
	PostAttnNormW        backend.DevicePtr
	PreFeedForwardNormW  backend.DevicePtr
	PostFeedForwardNormW backend.DevicePtr

	Wq, Wk, Wv, Wo     backend.DevicePtr // no bias (Gemma4ClippableLinear, bias=False everywhere here)
	QNormW, KNormW     backend.DevicePtr // [headDim]; V is RMS-normed too but with_scale=False, so it has no weight tensor
	GateProjW, UpProjW backend.DevicePtr // [intermediate, hidden]
	DownProjW          backend.DevicePtr // [hidden, intermediate]

	// QClip/KClip/VClip/OClip/GateClip/UpClip/DownClip: each linear above's
	// own real calibrated clamp range (see Gemma4ClipBounds's doc comment).
	// Every Wq/Wk/.../DownProjW linear in this checkpoint is a
	// Gemma4ClippableLinear, so every one of these is populated from a real
	// tensor -- see loadGemma4VisionWeights.
	QClip, KClip, VClip, OClip, GateClip, UpClip, DownClip Gemma4ClipBounds
}

// Gemma4VisionWeights bundles the whole vision tower plus the projection
// into the text model's embedding space (model.embed_vision.*).
type Gemma4VisionWeights struct {
	PatchInputProjW      backend.DevicePtr // [hidden, 3*patchSize^2], no bias
	PatchPositionTable   backend.DevicePtr // [2, positionEmbeddingSize, hidden]: table[0]=x-axis, table[1]=y-axis
	Layers               []Gemma4VisionEncoderLayer
	EmbeddingProjectionW backend.DevicePtr // [llmHiddenDim, hidden], no bias -- model.embed_vision.embedding_projection.weight

	// StdBias/StdScale implement the checkpoint's optional post-pooling
	// "standardize" affine step (config.vision_config.standardize); nil
	// when the checkpoint has standardize=false (true for E4B -- these
	// tensors don't even exist in that checkpoint) so Gemma4VisionForward
	// skips the step entirely rather than applying a no-op identity.
	StdBias, StdScale backend.DevicePtr
}
