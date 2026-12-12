package blocks

import (
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// LayerConfig describes the architectural parameters for a single transformer layer.
type LayerConfig struct {
	HiddenDim   int
	InterDim    int
	NHeads      int
	NKVHeads    int
	HeadDim     int
	PLEDim      int
	RotaryDim   int
	ThetaBase   float32
	QKScale     float32
	AttnSoftcap float32
	WindowSize  int
	// RingSlots is the positions per head of this layer's KV region when it is a
	// sliding-window ring shorter than the context, 0 when it is linear (see
	// kvlayout.Layout.RingOf). For a shared-KV layer it is the ring of the layer
	// whose KV it reads.
	RingSlots     int
	IsSharedKV    bool
	IsSwiGLU      bool
	RMSNormEPS    float32
	NormType      uint32
	FallbackQuant gprogram.VMQuantType
	ScaleVal      float32
	KCacheOffset  uint64
	VCacheOffset  uint64
	BatchSize     int
	// FFNPinned, when non-nil, routes the batchSize==1 FFN GEMVs through the
	// pinned-split path: the leading rows come from the pinned-row store, the
	// rest from the streamed weights buffer.
	FFNPinned *FFNPinnedSplit
	// NoQKNorm: this architecture has NO per-head Q/K RMSNorm (LLaMA / Mistral
	// / Qwen2 / SmolLM2). BuildAttentionBlock was written for Gemma-4 and always
	// emits QKVNorm; when NoQKNorm the QKVNorm/QKNorm op is skipped (RoPE +
	// KVStore still run). Leaving it false ran LLaMA's QKVNorm with a zero
	// weight offset -> garbage Q/K -> broken attention.
	NoQKNorm bool
	// NoPostAttnNorm: this architecture has NO post-attention RMSNorm between Wo
	// and the residual add (LLaMA-family; Gemma-2/4 have the input+post-attn
	// "sandwich"). When set, BuildAttentionBlock's trailing
	// RMSNormBatchedWithResidualAdd becomes a plain ResidualAdd.
	NoPostAttnNorm bool
	// RoPEInterleaved: use RoPEInterleaved (pairs 2i,2i+1 — LLaMA/Mistral/Qwen2)
	// instead of the Gemma-default RoPENeoX (pairs i,i+d/2). Wrong mode ->
	// scrambled Q/K rotation -> broken attention.
	RoPEInterleaved bool
	// HasQKVBias: this architecture's Q/K/V projections carry a bias term
	// (Qwen2 / Qwen2.5 and the Qwen2.5-VL vision tower compute `x @ W.T + b`).
	// LLaMA, Mistral, Gemma and Qwen3 do not, which is why the default is off.
	//
	// When set, BuildAttentionBlock emits an OpAddBias right after each
	// projection, before RoPE. The per-role offsets still come from the layout
	// (WqBiasOffset / WkBiasOffset / WvBiasOffset); a role whose offset is -1 is
	// skipped, so a model with, say, only a Q bias works without a second flag.
	//
	// Leaving this off for a model that needs it does not fail loudly: the
	// projections are simply missing a constant, and the model emits fluent
	// but wrong text.
	HasQKVBias bool
	// UseMRoPE: this PREFILL dispatch needs Qwen2-VL/Qwen2.5-VL's multimodal
	// RoPE (an image is present in the prompt) instead of ordinary
	// single-axis RoPE. Only meaningful for batchSize>1 (prefill); decode
	// never sets this -- see gpuer's OpMRoPERotate doc comment for why a
	// scalar position (already what decode uses) is exactly equivalent once
	// past the image, so decode needs no new code path, only a correctly
	// offset starting position (see modelrunner/modalities/vlm/mrope.go's
	// MRoPEPositions.NextDecodePosition).
	//
	// When set, BuildAttentionBlock emits an OpMRoPERotate (reading
	// per-token positions from gcompile.PlannedBuffers.MRoPEPositions, which the
	// caller must have populated) instead of RoPEAdvanced. MRoPESections is
	// the model's rope.dimension_sections' first two entries (e.g. [16,24]
	// for olmOCR-2/Qwen2.5-VL-7B's [16,24,24] -- the third is implied,
	// headDim/2 minus the first two).
	UseMRoPE      bool
	MRoPESections [2]int

	// NoRoPE: this layer applies NO positional encoding to Q/K (Recursive Flint's global-attention layers; every
	// other architecture keeps the default false and rotates Q/K). The fused RoPE+KV-write decode path is
	// unavailable then, so the separate KVStore op is used.
	NoRoPE bool
	// NoVNorm: per-head Q/K RMSNorm without the value normalisation Gemma-4 adds (default false = V is normalised
	// whenever QKVNorm runs).
	NoVNorm bool
	// HasSink / SinkWeightOffset: learned per-head attention sink (gpt-oss / Flint). SinkWeightOffset is the layer-
	// relative byte offset of the nHeads fp32 sink logits in the layer blob (added to the layer base by the builder).
	HasSink          bool
	SinkWeightOffset int64
}

// FFNPinnedSplit carries the pinned-row store byte offsets and leading-row counts for a
// cold layer's FFN gate/up/down matrices.
type FFNPinnedSplit struct {
	GateOff  uint64
	GateRows int
	UpOff    uint64
	UpRows   int
	DownOff  uint64
	DownRows int
}

// forceNonFusedKVWrite: set transiently by BuildTransformerLayer from
// KVQuantizedBuild so BuildAttentionBlock (which takes no LayerConfig) emits a
// separate KVStore op instead of the fused RoPE-K / QKVNorm-V cache writes,
// which only ever write fp32. Graph building is single-threaded.
var forceNonFusedKVWrite bool

// KVQuantizedBuild makes every layer built while it is true write K/V with a
// separate KVStore op, as a quantized KV pool requires -- for graph builders
// (llama, gemma4A, gemma4E) whose LayerConfig does not carry the mode. Set by
// the batched engine around its graph builds; graph building is single-threaded.
var KVQuantizedBuild bool

// KV4BitBuild makes every layer built while it is true store its keys and values for a 4-bit KV cache: rotated (see
// RotateForQuantizedKV) and with the key bias taken out (centerKeysForQuantizedKV). An 8-bit cache keeps them as they
// are, since it rounds finely enough without. Set by the batched engine around its graph builds beside
// KVQuantizedBuild; graph building is single-threaded.
var KV4BitBuild bool

// noQKNorm / noPostAttnNorm: transient, set by BuildTransformerLayer from
// cfg.NoQKNorm / cfg.NoPostAttnNorm — skip the QKVNorm op and the
// post-attention norm for LLaMA-family architectures.
var noQKNorm bool
var noPostAttnNorm bool
var ropeInterleaved bool

// noRoPE: transient, set from cfg.NoRoPE -- this layer applies no positional encoding to Q/K (RoPE op skipped).
var noRoPE bool

// noVNorm: transient, set from cfg.NoVNorm -- Q/K get their per-head RMSNorm but V is left untouched.
var noVNorm bool

// hasSink / sinkWeightOffset: transient, set from cfg.HasSink / cfg.SinkWeightOffset -- learned per-head attention
// sink (absolute byte offset of the nHeads fp32 logits in the weights pool).
var hasSink bool
var sinkWeightOffset uint64

// hasQKVBias: transient, set by BuildTransformerLayer from cfg.HasQKVBias —
// emit the projection bias adds in BuildAttentionBlock, which takes no
// LayerConfig. Graph building is single-threaded, so a package var is safe.
var hasQKVBias bool

// useMRoPE / mropeSections: transient, set by BuildTransformerLayer from
// cfg.UseMRoPE / cfg.MRoPESections — see LayerConfig.UseMRoPE's doc comment.
var useMRoPE bool
var mropeSections [2]int

// TODO: add comment
func BuildTransformerLayer(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	layerIdx int,
	cfg LayerConfig,
) *gprogram.ProgramBuilder {
	b = BuildTransformerAttention(b, mem, layout, layerBase, cfg)

	effectiveBatch := cfg.BatchSize
	if effectiveBatch <= 0 {
		effectiveBatch = 1
	}

	fuseMLPResidual := CanFuseMLPDownResidual(layout, cfg.FFNPinned, cfg.BatchSize, cfg.FallbackQuant)
	b = BuildMLPBlock(
		b, mem, layout, layerBase,
		cfg.HiddenDim, cfg.InterDim,
		cfg.RMSNormEPS, cfg.NormType,
		cfg.FallbackQuant, cfg.IsSwiGLU, cfg.BatchSize,
		cfg.FFNPinned, fuseMLPResidual,
	)

	if !fuseMLPResidual {
		b = b.ResidualAdd(mem.HiddenIn, mem.FFNDownOut, mem.HiddenIn, effectiveBatch*cfg.HiddenDim, 1.0)
	}

	b = BuildHighwayPLE(
		b, mem, layout, layerBase,
		cfg.HiddenDim, cfg.PLEDim,
		layerIdx, cfg.RMSNormEPS, cfg.NormType,
		cfg.FallbackQuant, cfg.BatchSize,
	)

	if cfg.ScaleVal > 0 && cfg.ScaleVal != 1.0 {
		b = b.Scale(mem.HiddenIn, mem.HiddenIn, effectiveBatch*cfg.HiddenDim, cfg.ScaleVal)
	}

	return b
}

// BuildTransformerAttention emits the attention half of a transformer layer (input norm, QKV, optional Q/K norm,
// RoPE unless cfg.NoRoPE, KV store, attention with the optional learned sink, output projection, residual add)
// from cfg's flags. BuildTransformerLayer is this plus the dense MLP; architectures with another FFN (routed
// experts) call this and append their own.
func BuildTransformerAttention(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	cfg LayerConfig,
) *gprogram.ProgramBuilder {
	forceNonFusedKVWrite = KVQuantizedBuild
	noQKNorm = cfg.NoQKNorm
	noPostAttnNorm = cfg.NoPostAttnNorm
	ropeInterleaved = cfg.RoPEInterleaved
	hasQKVBias = cfg.HasQKVBias
	useMRoPE = cfg.UseMRoPE
	mropeSections = cfg.MRoPESections
	noRoPE = cfg.NoRoPE
	noVNorm = cfg.NoVNorm
	hasSink = cfg.HasSink
	if cfg.HasSink {
		sinkWeightOffset = layerBase + uint64(cfg.SinkWeightOffset)
	}
	b = BuildAttentionBlock(
		b, mem, layout, layerBase,
		cfg.NHeads, cfg.NKVHeads, cfg.HeadDim, cfg.HiddenDim,
		cfg.RotaryDim, cfg.ThetaBase,
		cfg.QKScale, cfg.AttnSoftcap,
		cfg.KCacheOffset, cfg.VCacheOffset,
		cfg.WindowSize, cfg.RingSlots,
		cfg.RMSNormEPS, cfg.NormType,
		cfg.FallbackQuant, cfg.IsSharedKV, cfg.BatchSize, cfg.ScaleVal,
	)
	forceNonFusedKVWrite = false
	noQKNorm = false
	noPostAttnNorm = false
	ropeInterleaved = false
	hasQKVBias = false
	useMRoPE = false
	mropeSections = [2]int{}
	noRoPE = false
	noVNorm = false
	hasSink = false
	sinkWeightOffset = 0
	return b
}
