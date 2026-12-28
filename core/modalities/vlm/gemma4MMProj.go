package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/model"
)

// Gemma4VisionMMProjMapping is the canonical(HF) -> stored(mmproj GGUF)
// table for Gemma 4's vision tower, so loadGemma4VisionWeights can read an
// mmproj GGUF without knowing one exists. The canonical side is exactly the
// set of names that loader already asks for; see gemma4VisionLoad.go.
//
// Every entry below was verified numerically rather than inferred from the
// naming, by reading the same tensor out of both
// ggml-org/gemma-4-E4B-it-GGUF's mmproj-gemma-4-E4B-it-BF16.gguf and
// google/gemma-4-E4B-it's own model.safetensors and comparing elementwise.
// All of them are bit-exact (max|diff| == 0, both sides being bf16 widened
// to f32) with ONE exception, the patch embedding -- see PatchEmbed below.
// TestGemma4MMProjMappingMatchesSafetensors keeps that check permanently.
//
// Two conventions worth stating, because both are easy to get backwards:
//
//   - ggml reports tensor dimensions fastest-varying first, reversed
//     against the HF shape. The position table is [2, 10240, 768] in HF and
//     prints as [768 10240 2] here; the bytes are identical, so it is a
//     plain rename, not a transpose.
//   - The clipped-linear calibration scalars (input_min/input_max/
//     output_min/output_max on every attention and MLP projection) ARE
//     present in the mmproj file. That was the make-or-break question for
//     this whole mapping: Gemma4ClippableLinear applies them on every
//     forward pass, and a tower that silently drops them decays to a
//     cosine similarity of 0.10 against the reference by the final
//     embedding (see Gemma4ClipBounds' doc comment). They are mapped here
//     as ordinary tensors and marked Optional only so that a future
//     uncalibrated checkpoint degrades to the loader's own +-Inf no-op
//     clamp instead of failing to load.
//
// Gemma4VisionMMProjMapping is the mapping for the E4B-sized tower (hidden 768,
// patch 16). Other Gemma 4 sizes must use Gemma4VisionMMProjMappingFor, because
// the patch embedding transform depends on the tower hidden and patch size.
var Gemma4VisionMMProjMapping = Gemma4VisionMMProjMappingFor(768, 16)

// Gemma4VisionMMProjMappingFor builds the mapping for a tower with the given
// hidden width and patch size (the only sizes baked into the mapping: the
// patch embedding Conv2d to Linear transform).
func Gemma4VisionMMProjMappingFor(hiddenDim, patchSize int) mmproj.Mapping {
	return mmproj.Mapping{
		Name: "gemma4v",
		Global: []mmproj.Rule{
			{
				Canonical: "model.vision_tower.patch_embedder.input_proj.weight",
				Stored:    []string{"v.patch_embd.weight"},
				// The one real layout difference. llama.cpp stores the patch
				// embedding as a Conv2d kernel, ggml dims [16 16 3 768] =
				// [out=768][c=3][kh=16][kw=16]. Gemma 4's HF checkpoint stores
				// the same thing as a Linear, [768, 3*16*16], whose inner axis
				// runs (kh, kw, c) -- channel innermost -- because that is the
				// order gemma4Patchify emits a flattened pixel patch in. A
				// straight rename would pair every weight with the wrong pixel.
				// The (kh,kw,c) order was established by brute-forcing all six
				// axis orders against the real checkpoint; it is the only one
				// that matches, and it matches bit-exactly.
				Transform: mmproj.TransposeInner(hiddenDim, []int{3, patchSize, patchSize}, []int{1, 2, 0}),
			},
			{
				Canonical: "model.vision_tower.patch_embedder.position_embedding_table",
				Stored:    []string{"v.position_embd.weight"},
			},
			{
				Canonical: "model.embed_vision.embedding_projection.weight",
				Stored:    []string{"mm.input_projection.weight"},
			},
			// std_bias/std_scale implement the optional post-pooling
			// "standardize" affine. google/gemma-4-E4B-it has standardize=false
			// and carries neither tensor, and the mmproj file likewise has
			// neither; Optional keeps that a non-error, and the loader already
			// skips the step when they are absent rather than applying an
			// identity.
			{Canonical: "model.vision_tower.std_bias", Stored: []string{"v.std_bias"}, Optional: true},
			{Canonical: "model.vision_tower.std_scale", Stored: []string{"v.std_scale"}, Optional: true},
		},
		Block: gemma4VisionBlockRules(),
	}
}

// TODO: add comment
func gemma4VisionBlockRules() []mmproj.Rule {
	rules := []mmproj.Rule{
		{Canonical: "model.vision_tower.encoder.layers.%d.input_layernorm.weight", Stored: []string{"v.blk.%d.ln1.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.post_attention_layernorm.weight", Stored: []string{"v.blk.%d.attn_post_norm.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.pre_feedforward_layernorm.weight", Stored: []string{"v.blk.%d.ln2.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.post_feedforward_layernorm.weight", Stored: []string{"v.blk.%d.ffn_post_norm.weight"}},

		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.q_proj.linear.weight", Stored: []string{"v.blk.%d.attn_q.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.k_proj.linear.weight", Stored: []string{"v.blk.%d.attn_k.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.v_proj.linear.weight", Stored: []string{"v.blk.%d.attn_v.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.o_proj.linear.weight", Stored: []string{"v.blk.%d.attn_out.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.q_norm.weight", Stored: []string{"v.blk.%d.attn_q_norm.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.self_attn.k_norm.weight", Stored: []string{"v.blk.%d.attn_k_norm.weight"}},

		{Canonical: "model.vision_tower.encoder.layers.%d.mlp.gate_proj.linear.weight", Stored: []string{"v.blk.%d.ffn_gate.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.mlp.up_proj.linear.weight", Stored: []string{"v.blk.%d.ffn_up.weight"}},
		{Canonical: "model.vision_tower.encoder.layers.%d.mlp.down_proj.linear.weight", Stored: []string{"v.blk.%d.ffn_down.weight"}},
	}

	for _, l := range []struct{ canonical, stored string }{
		{"self_attn.q_proj", "attn_q"},
		{"self_attn.k_proj", "attn_k"},
		{"self_attn.v_proj", "attn_v"},
		{"self_attn.o_proj", "attn_out"},
		{"mlp.gate_proj", "ffn_gate"},
		{"mlp.up_proj", "ffn_up"},
		{"mlp.down_proj", "ffn_down"},
	} {
		for _, b := range []string{"input_min", "input_max", "output_min", "output_max"} {
			rules = append(rules, mmproj.Rule{
				Canonical: fmt.Sprintf("model.vision_tower.encoder.layers.%%d.%s.%s", l.canonical, b),
				Stored:    []string{fmt.Sprintf("v.blk.%%d.%s.%s", l.stored, b)},
				Optional:  true,
			})
		}
	}
	return rules
}

// TODO: add comment
func Gemma4VisionSpecFromMMProj(f *mmproj.File) (*VisionEncoderSpec, error) {
	if f == nil {
		return nil, fmt.Errorf("gemma4 mmproj: nil file")
	}
	cfg := f.Config(mmproj.VISION)
	if cfg == nil {
		return nil, fmt.Errorf("gemma4 mmproj %q: file carries no vision encoder", f.Path)
	}
	if cfg.ProjectorType != "" && cfg.ProjectorType != "gemma4v" {
		return nil, fmt.Errorf("gemma4 mmproj %q: projector type is %q, not gemma4v -- this mapping only implements Gemma 4's vision tower", f.Path, cfg.ProjectorType)
	}

	preset := model.PresetGemma4E4B().Vision
	spec := &VisionEncoderSpec{
		HiddenDim:        cfg.EmbeddingDim,
		NumLayers:        cfg.BlockCount,
		NumHeads:         cfg.HeadCount,
		HeadDim:          cfg.HeadDim(),
		IntermediateSize: cfg.FeedForwardDim,
		PatchSize:        cfg.PatchSize,
		LLMHiddenDim:     cfg.ProjectionDim,
		RMSNormEps:       cfg.LayerNormEps,

		PoolingKernelSize: preset.PoolingKernelSize,
		RopeTheta:         preset.RopeTheta,
		MaxSoftTokens:     preset.MaxSoftTokens,
	}

	if dims, ok := f.TensorDims("v.position_embd.weight"); ok && len(dims) == 3 {
		spec.PositionEmbeddingSize = intconv.To[int](dims[1])
	} else {
		spec.PositionEmbeddingSize = preset.PositionEmbeddingSize
	}

	if spec.RMSNormEps == 0 {
		spec.RMSNormEps = preset.RMSNormEps
	}
	for _, req := range []struct {
		key   string
		value int
	}{
		{"embedding_length", spec.HiddenDim},
		{"block_count", spec.NumLayers},
		{"attention.head_count", spec.NumHeads},
		{"feed_forward_length", spec.IntermediateSize},
		{"patch_size", spec.PatchSize},
		{"projection_dim", spec.LLMHiddenDim},
	} {
		if req.value == 0 {
			return nil, fmt.Errorf("gemma4 mmproj %q: clip.vision.%s is missing or zero", f.Path, req.key)
		}
	}
	return spec, nil
}
