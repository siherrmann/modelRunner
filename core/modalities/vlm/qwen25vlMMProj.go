package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats/mmproj"
)

// TODO: add comment
func Qwen25VLVisionMMProjMapping(src mmproj.Source, cfg *Qwen25VLVisionConfig) (mmproj.Mapping, error) {
	if src == nil || cfg == nil {
		return mmproj.Mapping{}, fmt.Errorf("qwen2.5vl mmproj: source and config are both required")
	}

	patchSources := []string{"v.patch_embd.weight"}
	if src.HasTensor("v.patch_embd.weight.1") {
		patchSources = append(patchSources, "v.patch_embd.weight.1")
	}

	m := mmproj.Mapping{
		Name: "qwen2.5vl_merger",
		Global: []mmproj.Rule{
			{
				Canonical: "visual.patch_embed.proj.weight",
				Stored:    patchSources,
				Transform: qwen25VLPatchEmbedTransform(cfg.EmbeddingDim, cfg.PatchSize),
			},
			{Canonical: "visual.merger.ln_q.weight", Stored: []string{"v.post_ln.weight"}},
			{Canonical: "visual.merger.mlp.0.weight", Stored: []string{"mm.0.weight"}},
			{Canonical: "visual.merger.mlp.0.bias", Stored: []string{"mm.0.bias"}},
			{Canonical: "visual.merger.mlp.2.weight", Stored: []string{"mm.2.weight"}},
			{Canonical: "visual.merger.mlp.2.bias", Stored: []string{"mm.2.bias"}},
		},
		Block: []mmproj.Rule{
			{
				Canonical: "visual.blocks.%d.attn.qkv.weight",
				Stored:    []string{"v.blk.%d.attn_q.weight", "v.blk.%d.attn_k.weight", "v.blk.%d.attn_v.weight"},
				RawConcat: true,
				Transform: mmproj.Concat(),
			},
			{
				Canonical: "visual.blocks.%d.attn.qkv.bias",
				Stored:    []string{"v.blk.%d.attn_q.bias", "v.blk.%d.attn_k.bias", "v.blk.%d.attn_v.bias"},
				Transform: mmproj.Concat(),
			},

			{Canonical: "visual.blocks.%d.norm1.weight", Stored: []string{"v.blk.%d.ln1.weight"}},
			{Canonical: "visual.blocks.%d.norm2.weight", Stored: []string{"v.blk.%d.ln2.weight"}},

			{Canonical: "visual.blocks.%d.attn.proj.weight", Stored: []string{"v.blk.%d.attn_out.weight"}},
			{Canonical: "visual.blocks.%d.attn.proj.bias", Stored: []string{"v.blk.%d.attn_out.bias"}},

			{Canonical: "visual.blocks.%d.mlp.gate_proj.weight", Stored: []string{"v.blk.%d.ffn_gate.weight"}},
			{Canonical: "visual.blocks.%d.mlp.gate_proj.bias", Stored: []string{"v.blk.%d.ffn_gate.bias"}},
			{Canonical: "visual.blocks.%d.mlp.up_proj.weight", Stored: []string{"v.blk.%d.ffn_up.weight"}},
			{Canonical: "visual.blocks.%d.mlp.up_proj.bias", Stored: []string{"v.blk.%d.ffn_up.bias"}},
			{Canonical: "visual.blocks.%d.mlp.down_proj.weight", Stored: []string{"v.blk.%d.ffn_down.weight"}},
			{Canonical: "visual.blocks.%d.mlp.down_proj.bias", Stored: []string{"v.blk.%d.ffn_down.bias"}},
		},
		Blocks: cfg.Depth,
	}
	return m, nil
}

// TODO: add comment
func qwen25VLPatchEmbedTransform(embeddingDim, patchSize int) func([][]float32, [][]uint64) ([]float32, error) {
	return func(srcs [][]float32, _ [][]uint64) ([]float32, error) {
		const inChannels = 3
		patchArea := patchSize * patchSize
		temporal := len(srcs)
		if temporal == 0 {
			return nil, fmt.Errorf("patch embedding: no source tensors")
		}
		if embeddingDim <= 0 || patchArea <= 0 {
			return nil, fmt.Errorf("patch embedding: embeddingDim=%d patchSize=%d", embeddingDim, patchSize)
		}

		expectedPerSlice := embeddingDim * inChannels * patchArea
		for i, s := range srcs {
			if len(s) != expectedPerSlice {
				return nil, fmt.Errorf("patch embedding: temporal slice %d has %d elements, expected %d (embeddingDim=%d * inChannels=%d * patchSize^2=%d)",
					i, len(s), expectedPerSlice, embeddingDim, inChannels, patchArea)
			}
		}

		if temporal == 1 {
			return srcs[0], nil
		}

		patchDim := inChannels * temporal * patchArea
		out := make([]float32, embeddingDim*patchDim)
		for o := 0; o < embeddingDim; o++ {
			dstRow := o * patchDim
			for c := 0; c < inChannels; c++ {
				for t := 0; t < temporal; t++ {
					srcOff := (o*inChannels + c) * patchArea
					dstOff := dstRow + (c*temporal+t)*patchArea
					copy(out[dstOff:dstOff+patchArea], srcs[t][srcOff:srcOff+patchArea])
				}
			}
		}
		return out, nil
	}
}

// TODO: add comment
func OpenQwen25VLMMProj(path string) (*mmproj.File, *Qwen25VLVisionConfig, *mmproj.Provider, error) {
	f, err := mmproj.Open(path)
	if err != nil {
		return nil, nil, nil, err
	}
	cfg, err := LoadQwen25VLVisionConfig(f.Reader())
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	m, err := Qwen25VLVisionMMProjMapping(f.Reader(), cfg)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	provider, err := f.Provider(m)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	return f, cfg, provider, nil
}
