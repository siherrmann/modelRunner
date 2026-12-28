package vlm

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Gemma4AudioMMProjMapping is the canonical(HF) -> stored(mmproj GGUF)
// table for Gemma 4's audio tower (projector type "gemma4a"), the
// counterpart to Gemma4VisionMMProjMapping.
//
// Every pairing below was DERIVED, not guessed: each tensor in the mmproj
// was matched against the tensor in google/gemma-4-E4B-it's own
// model.safetensors holding bit-identical content. That mattered, because
// two pairs are counter-intuitive and a by-the-names mapping gets them
// backwards:
//
//   - llama.cpp's "conv_norm" is HF's lconv1d.PRE_LAYER_NORM, and
//   - llama.cpp's "norm_conv" is HF's lconv1d.CONV_NORM.
//
// The names are effectively swapped between the two formats. Both are
// [1024] RMSNorm weights in the same block, so nothing about their shape or
// position catches the mistake -- it would simply normalize with the wrong
// statistics at two points in every one of the 12 blocks.
//
// The other twelve-per-block pairings (the macaron FFN pair, whose second
// half llama.cpp suffixes "_1", and the four attention projections) were
// confirmed the same way and are unsurprising.
var Gemma4AudioMMProjMapping = mmproj.Mapping{
	Name:     "gemma4a",
	Modality: mmproj.AUDIO,
	Global: []mmproj.Rule{
		// Subsampling front end: two 3x3 convolutions with an RMSNorm each,
		// then a linear projection into the encoder width. ggml reports
		// these conv kernels with reversed dimension order ([3 3 1 128]
		// against HF's [128, 1, 3, 3]) but the bytes are identical, so they
		// are plain renames -- verified bit-exactly, not assumed.
		{Canonical: "model.audio_tower.subsample_conv_projection.layer0.conv.weight", Stored: []string{"a.conv1d.0.weight"}},
		{Canonical: "model.audio_tower.subsample_conv_projection.layer0.norm.weight", Stored: []string{"a.conv1d.0.norm.weight"}},
		{Canonical: "model.audio_tower.subsample_conv_projection.layer1.conv.weight", Stored: []string{"a.conv1d.1.weight"}},
		{Canonical: "model.audio_tower.subsample_conv_projection.layer1.norm.weight", Stored: []string{"a.conv1d.1.norm.weight"}},
		{Canonical: "model.audio_tower.subsample_conv_projection.input_proj_linear.weight", Stored: []string{"a.input_projection.weight"}},

		// Encoder output projection, and the projection into the text
		// model's embedding space.
		{Canonical: "model.audio_tower.output_proj.weight", Stored: []string{"a.pre_encode.out.weight"}},
		{Canonical: "model.audio_tower.output_proj.bias", Stored: []string{"a.pre_encode.out.bias"}},
		{Canonical: "model.embed_audio.embedding_projection.weight", Stored: []string{"mm.a.input_projection.weight"}},
	},
	Block: gemma4AudioBlockRules(),
}

// gemma4AudioBlockRules is the per-block part of Gemma4AudioMMProjMapping: the
// 22 required tensors of one conformer block plus the optional clip scalars of
// its ten clippable linears.
func gemma4AudioBlockRules() []mmproj.Rule {
	const p = "model.audio_tower.layers.%d."

	rules := []mmproj.Rule{
		{Canonical: p + "feed_forward1.ffw_layer_1.linear.weight", Stored: []string{"a.blk.%d.ffn_up.weight"}},
		{Canonical: p + "feed_forward1.ffw_layer_2.linear.weight", Stored: []string{"a.blk.%d.ffn_down.weight"}},
		{Canonical: p + "feed_forward1.pre_layer_norm.weight", Stored: []string{"a.blk.%d.ffn_norm.weight"}},
		{Canonical: p + "feed_forward1.post_layer_norm.weight", Stored: []string{"a.blk.%d.ffn_post_norm.weight"}},
		{Canonical: p + "feed_forward2.ffw_layer_1.linear.weight", Stored: []string{"a.blk.%d.ffn_up_1.weight"}},
		{Canonical: p + "feed_forward2.ffw_layer_2.linear.weight", Stored: []string{"a.blk.%d.ffn_down_1.weight"}},
		{Canonical: p + "feed_forward2.pre_layer_norm.weight", Stored: []string{"a.blk.%d.ffn_norm_1.weight"}},
		{Canonical: p + "feed_forward2.post_layer_norm.weight", Stored: []string{"a.blk.%d.ffn_post_norm_1.weight"}},

		{Canonical: p + "self_attn.q_proj.linear.weight", Stored: []string{"a.blk.%d.attn_q.weight"}},
		{Canonical: p + "self_attn.k_proj.linear.weight", Stored: []string{"a.blk.%d.attn_k.weight"}},
		{Canonical: p + "self_attn.v_proj.linear.weight", Stored: []string{"a.blk.%d.attn_v.weight"}},
		{Canonical: p + "self_attn.post.linear.weight", Stored: []string{"a.blk.%d.attn_out.weight"}},
		{Canonical: p + "self_attn.relative_k_proj.weight", Stored: []string{"a.blk.%d.attn_k_rel.weight"}},
		{
			Canonical: p + "self_attn.per_dim_scale",
			Stored:    []string{"a.blk.%d.per_dim_scale.weight"},
			Transform: inverseSoftplusTransform(),
		},
		{Canonical: p + "norm_pre_attn.weight", Stored: []string{"a.blk.%d.attn_pre_norm.weight"}},
		{Canonical: p + "norm_post_attn.weight", Stored: []string{"a.blk.%d.attn_post_norm.weight"}},

		{Canonical: p + "lconv1d.pre_layer_norm.weight", Stored: []string{"a.blk.%d.conv_norm.weight"}},
		{Canonical: p + "lconv1d.conv_norm.weight", Stored: []string{"a.blk.%d.norm_conv.weight"}},
		{Canonical: p + "lconv1d.depthwise_conv1d.weight", Stored: []string{"a.blk.%d.conv_dw.weight"}},
		{Canonical: p + "lconv1d.linear_start.linear.weight", Stored: []string{"a.blk.%d.conv_pw1.weight"}},
		{Canonical: p + "lconv1d.linear_end.linear.weight", Stored: []string{"a.blk.%d.conv_pw2.weight"}},

		{Canonical: p + "norm_out.weight", Stored: []string{"a.blk.%d.ln2.weight"}},
	}

	for _, l := range []struct{ canonical, stored string }{
		{"self_attn.q_proj", "attn_q"},
		{"self_attn.k_proj", "attn_k"},
		{"self_attn.v_proj", "attn_v"},
		{"self_attn.post", "attn_out"},
		{"feed_forward1.ffw_layer_1", "ffn_up"},
		{"feed_forward1.ffw_layer_2", "ffn_down"},
		{"feed_forward2.ffw_layer_1", "ffn_up_1"},
		{"feed_forward2.ffw_layer_2", "ffn_down_1"},
		{"lconv1d.linear_start", "conv_pw1"},
		{"lconv1d.linear_end", "conv_pw2"},
	} {
		for _, b := range []string{"input_min", "input_max", "output_min", "output_max"} {
			rules = append(rules, mmproj.Rule{
				Canonical: p + l.canonical + "." + b,
				Stored:    []string{fmt.Sprintf("a.blk.%%d.%s.%s", l.stored, b)},
				Optional:  true,
			})
		}
	}
	return rules
}

// inverseSoftplusTransform undoes the softplus llama.cpp bakes into
// per_dim_scale, recovering the HF checkpoint value.
func inverseSoftplusTransform() func([][]float32, [][]uint64) ([]float32, error) {
	return func(srcs [][]float32, _ [][]uint64) ([]float32, error) {
		if len(srcs) != 1 {
			return nil, fmt.Errorf("inverse softplus: expected 1 source tensor, got %d", len(srcs))
		}
		out := make([]float32, len(srcs[0]))
		for i, v := range srcs[0] {
			y := float64(v)
			switch {
			case y <= 0:
				return nil, fmt.Errorf("inverse softplus: element %d is %g, but softplus output is strictly positive -- this tensor does not look softplus-transformed", i, y)
			case y > 30:
				out[i] = float32(y)
			default:
				out[i] = float32(math.Log(math.Expm1(y)))
			}
		}
		return out, nil
	}
}

// Gemma4AudioSpecFromMMProj derives the audio tower spec from an mmproj GGUF:
// the dimensions llama.cpp records (embedding length, blocks, heads, FFN width,
// mel bins, projection width) plus what only the tensor shapes reveal (conv
// kernel width, output projection width, subsampling channels). The attention
// window, logit cap and clipping constants are not stored in a GGUF and come
// from the gemma4Audio* architecture constants.
func Gemma4AudioSpecFromMMProj(f *mmproj.File) (*Gemma4AudioSpec, error) {
	if f == nil {
		return nil, fmt.Errorf("gemma4 audio mmproj: nil file")
	}
	cfg := f.Config(mmproj.AUDIO)
	if cfg == nil {
		return nil, fmt.Errorf("gemma4 audio mmproj %q: file carries no audio encoder", f.Path)
	}
	if cfg.ProjectorType != "" && cfg.ProjectorType != "gemma4a" {
		return nil, fmt.Errorf("gemma4 audio mmproj %q: projector type is %q, not gemma4a", f.Path, cfg.ProjectorType)
	}

	spec := &Gemma4AudioSpec{
		HiddenDim:        cfg.EmbeddingDim,
		NumLayers:        cfg.BlockCount,
		NumHeads:         cfg.HeadCount,
		HeadDim:          cfg.HeadDim(),
		IntermediateSize: cfg.FeedForwardDim,
		NumMelBins:       cfg.NumMelBins,
		LLMHiddenDim:     cfg.ProjectionDim,
		RMSNormEps:       cfg.LayerNormEps,

		ChunkSize:         gemma4AudioChunkSize,
		ContextLeft:       gemma4AudioContextLeft,
		LogitCap:          gemma4AudioLogitCap,
		ResidualWeight:    gemma4AudioResidualWeight,
		GradClip:          gemma4AudioGradClip,
		UseClippedLinears: true,
	}

	// ggml reports a conv kernel as [kw, kh, in, out]: the out-channel count
	// is the last dimension.
	for i, name := range []string{"a.conv1d.0.weight", "a.conv1d.1.weight"} {
		if dims, ok := f.TensorDims(name); ok && len(dims) == 4 {
			spec.ConvChannels[i] = intconv.To[int](dims[3])
		}
	}
	if dims, ok := f.TensorDims("a.blk.0.conv_dw.weight"); ok && len(dims) >= 1 {
		spec.ConvKernelSize = intconv.To[int](dims[0])
	}
	if dims, ok := f.TensorDims("a.pre_encode.out.bias"); ok && len(dims) >= 1 {
		spec.OutputDim = intconv.To[int](dims[0])
	}

	for _, req := range []struct {
		what  string
		value int
	}{
		{"clip.audio.embedding_length", spec.HiddenDim},
		{"clip.audio.block_count", spec.NumLayers},
		{"clip.audio.attention.head_count", spec.NumHeads},
		{"clip.audio.feed_forward_length", spec.IntermediateSize},
		{"clip.audio.projection_dim", spec.LLMHiddenDim},
		{"clip.audio.num_mel_bins", spec.NumMelBins},
		{"a.blk.0.conv_dw.weight's kernel width", spec.ConvKernelSize},
		{"a.pre_encode.out.bias's length", spec.OutputDim},
	} {
		if req.value == 0 {
			return nil, fmt.Errorf("gemma4 audio mmproj %q: %s is missing or zero", f.Path, req.what)
		}
	}
	if spec.HeadDim*spec.NumHeads != spec.HiddenDim {
		return nil, fmt.Errorf("gemma4 audio mmproj %q: %d heads x %d dims != embedding length %d", f.Path, spec.NumHeads, spec.HeadDim, spec.HiddenDim)
	}
	return spec, nil
}

// Gemma4AudioSpec is the audio tower's configuration, the audio counterpart
// to VisionEncoderSpec. Gemma4AudioSpecFromConfigJSON fills it from a Hugging
// Face config.json and Gemma4AudioSpecFromMMProj from an mmproj GGUF; the two
// must describe the same tower.
type Gemma4AudioSpec struct {
	HiddenDim        int // conformer width (1024)
	NumLayers        int // conformer blocks (12)
	NumHeads         int
	HeadDim          int
	IntermediateSize int // FFN width (4096)
	NumMelBins       int // input log-mel filterbank bins (128)
	ConvKernelSize   int // depthwise conv width (5)
	OutputDim        int // width of output_proj, feeding the LLM projection (1536)
	LLMHiddenDim     int // text model hidden width (2560)
	RMSNormEps       float32

	// ConvChannels are the output channel counts of the two stride-2 3x3
	// convolutions of the subsampling front end ([128, 32]).
	ConvChannels [2]int
	// ChunkSize and ContextLeft/ContextRight describe the chunked local
	// attention window: a query attends to itself and the ContextLeft-2
	// positions before it. ContextRight must be 0 (causal), the only shape
	// Gemma4AudioEncoder implements.
	ChunkSize, ContextLeft, ContextRight int
	// LogitCap is the attention logit soft cap, ResidualWeight the macaron
	// FFN residual factor (0.5) and GradClip the activation clamp bound
	// (gradient_clipping, 1e10 in the shipped checkpoints).
	LogitCap, ResidualWeight, GradClip float32
	// UseClippedLinears says the calibrated per-linear input/output clamp
	// scalars are part of the checkpoint.
	UseClippedLinears bool
}

// Architecture constants of Gemma 4's audio tower that an mmproj GGUF does
// not record (llama.cpp hard-codes them in its gemma4a graph). Every Gemma 4
// size ships the same values in its config.json audio_config; the mmproj path
// is the only reader that has to supply them itself, exactly as it supplies
// the vision tower's pooling kernel and RoPE theta.
const (
	gemma4AudioChunkSize      = 12
	gemma4AudioContextLeft    = 13
	gemma4AudioLogitCap       = 50
	gemma4AudioResidualWeight = 0.5
	gemma4AudioGradClip       = 1e10
)
