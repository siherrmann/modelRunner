package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

const (
	DEFAULT_QWEN_25_VL_WINDOW_SIZE = 112 // TODO: add info
)

// Qwen25VLVisionConfig is Qwen2-VL/Qwen2.5-VL's vision tower shape, read from
// an mmproj GGUF's clip.vision.* metadata -- olmOCR-2-7B-1025's mmproj
// (arch "clip", projector_type "qwen2.5vl_merger") and any other checkpoint
// converted the same way.
//
// One structural value this GGUF format does not carry as metadata at all is
// DERIVED from tensor shapes instead of hardcoded, so a differently-sized
// checkpoint converted the same way still loads correctly: TemporalPatchSize,
// from whether a second patch-embed weight slice (v.patch_embd.weight.1) is
// present at all (temporal_patch_size=2) or not (temporal_patch_size=1) --
// see qwen25vlVisionWeights.go.
//
// SpatialMergeSize is NOT a field on this struct at all -- it is not a
// vision-tower-only value in the first place (see MRoPEConfig.SpatialMergeSize
// and Qwen2VLPreprocessConfig.MergeSize, which is the actual source of
// truth: image.PatchedImage.MergeSize, produced by preprocessing, is what
// every caller in this package -- ComputeVisionWindowIndex,
// ComputeVisionPatchPositions, VisionForwardInput.MergeUnit, and
// ComputeMRoPEPositions -- is threaded from). Keeping one source of truth
// here would just invite it to disagree with the preprocessing config's own
// value.
//
// WindowSize (112) is NOT derivable from anything in the GGUF (no tensor
// shape reflects it, and no metadata key carries it) -- it is a genuine
// Qwen2.5-VL-family constant that upstream conversion tooling itself does
// not bother to encode, presumably because every checkpoint this converter
// has ever seen uses the same value. Hardcoded here for that reason, not out
// of laziness; if a future checkpoint needs a different one, this is where
// it would need to become configurable.
type Qwen25VLVisionConfig struct {
	EmbeddingDim int     // clip.vision.embedding_length (1280 for olmOCR-2)
	Depth        int     // clip.vision.block_count (32)
	NumHeads     int     // clip.vision.attention.head_count (16)
	InterDim     int     // clip.vision.feed_forward_length (3420)
	PatchSize    int     // clip.vision.patch_size (14)
	OutHiddenDim int     // clip.vision.projection_dim (3584) -- the merger's output width, matching the LLM's hidden size
	NormEps      float32 // clip.vision.attention.layer_norm_epsilon
	WAPattern    int     // clip.vision.n_wa_pattern (8) -- see FullAttentionLayers
	WindowSize   int     // NOT in the GGUF; see the type doc comment
}

// DefaultQwen25VLWindowSize is Qwen2.5-VL's fixed window-attention size in
// pixels (see Qwen25VLVisionConfig's doc comment for why this can't be read
// from the GGUF).

// TODO: add comment
func LoadQwen25VLVisionConfig(reader *gguf.Reader) (*Qwen25VLVisionConfig, error) {
	if reader == nil {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: nil reader")
	}

	if arch, ok := reader.GetMetadataString("general.architecture"); !ok || arch != "clip" {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: expected general.architecture=clip, got %q (ok=%v)", arch, ok)
	}
	if pt, ok := reader.GetMetadataString("clip.projector_type"); !ok || pt != "qwen2.5vl_merger" {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: expected clip.projector_type=qwen2.5vl_merger (this encoder only implements that merger), got %q (ok=%v)", pt, ok)
	}
	if useSilu, ok := reader.GetMetadataBool("clip.use_silu"); !ok || !useSilu {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: expected clip.use_silu=true (this encoder only implements a SiLU/SwiGLU vision MLP), got %v (ok=%v)", useSilu, ok)
	}

	getU32 := func(key string) (int, error) {
		v, ok := reader.GetMetadataUint32(key)
		if !ok {
			return 0, fmt.Errorf("LoadQwen25VLVisionConfig: missing required metadata %q", key)
		}
		return int(v), nil
	}

	cfg := &Qwen25VLVisionConfig{WindowSize: DEFAULT_QWEN_25_VL_WINDOW_SIZE}
	var err error
	if cfg.EmbeddingDim, err = getU32("clip.vision.embedding_length"); err != nil {
		return nil, err
	}
	if cfg.Depth, err = getU32("clip.vision.block_count"); err != nil {
		return nil, err
	}
	if cfg.NumHeads, err = getU32("clip.vision.attention.head_count"); err != nil {
		return nil, err
	}
	if cfg.InterDim, err = getU32("clip.vision.feed_forward_length"); err != nil {
		return nil, err
	}
	if cfg.PatchSize, err = getU32("clip.vision.patch_size"); err != nil {
		return nil, err
	}
	if cfg.OutHiddenDim, err = getU32("clip.vision.projection_dim"); err != nil {
		return nil, err
	}
	if cfg.WAPattern, err = getU32("clip.vision.n_wa_pattern"); err != nil {
		return nil, err
	}

	eps, ok := reader.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
	if !ok {
		eps = 1e-6
	}
	cfg.NormEps = eps

	if cfg.NumHeads <= 0 || cfg.EmbeddingDim%cfg.NumHeads != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: embedding_length %d not divisible by head_count %d", cfg.EmbeddingDim, cfg.NumHeads)
	}
	if cfg.HeadDim()%4 != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: head_dim %d must be a multiple of 4 (2D rope splits it into quarters)", cfg.HeadDim())
	}
	if cfg.WAPattern <= 0 || cfg.Depth%cfg.WAPattern != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfig: block_count %d not evenly divided by n_wa_pattern %d", cfg.Depth, cfg.WAPattern)
	}

	return cfg, nil
}

// TODO: add comment
func (c *Qwen25VLVisionConfig) HeadDim() int {
	if c.NumHeads == 0 {
		return 0
	}
	return c.EmbeddingDim / c.NumHeads
}

// TODO: add comment
func (c *Qwen25VLVisionConfig) FullAttentionLayers() []bool {
	out := make([]bool, c.Depth)
	for i := range out {
		out[i] = (i+1)%c.WAPattern == 0
	}
	return out
}
