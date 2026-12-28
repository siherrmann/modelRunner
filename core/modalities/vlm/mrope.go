package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// M-RoPE (multimodal rotary position embedding) position assignment for the
// Qwen2-VL / Qwen2.5-VL family, which olmOCR-2-7B-1025 inherits.
//
// A text-only model gives token i the scalar position i, and RoPE rotates
// every frequency band by that one number. Qwen2-VL instead gives each token
// THREE positions -- (temporal, height, width) -- and splits the head's
// frequency bands into three contiguous sections (the model's
// `rope.dimension_sections`, [16, 24, 24] here) so each section is rotated by
// its own coordinate. For text tokens all three coordinates are equal, which
// makes the rotation degenerate back to ordinary 1-D RoPE; for the tokens that
// stand in for an image, they are that token's row and column in the merged
// patch grid, so the model sees the page's 2-D layout rather than a raster
// scan. For OCR that distinction is the whole point: it is what lets the model
// know that two tokens are in the same column of a table.
//
// The consequence that bites is that positions are NOT len(tokens) long in
// value: an image occupies many tokens but advances the position counter by
// only max(gridH, gridW) merged steps. Everything after an image -- including
// every decoded token -- is therefore numbered from a counter that has fallen
// behind the token index, by PositionDelta. Getting this wrong does not crash;
// it silently misplaces the text after the image.
//
// Port of transformers' Qwen2_5_VLModel.get_rope_index, restricted to images
// (video is rejected rather than approximated -- see ComputeMRoPEPositions).

// MRoPEConfig carries the token ids and merge factor the position walk needs.
// Values are the model's own; see DefaultQwen25VLMRoPEConfig.
type MRoPEConfig struct {
	SpatialMergeSize   int
	ImageTokenID       int32
	VideoTokenID       int32
	VisionStartTokenID int32
}

// TODO: add comment
func DefaultQwen25VLMRoPEConfig() MRoPEConfig {
	return MRoPEConfig{
		SpatialMergeSize:   2,
		ImageTokenID:       151655,
		VideoTokenID:       151656,
		VisionStartTokenID: 151652,
	}
}

// MRoPEImageGrid is one image's PRE-merge patch grid, straight off
// image.PatchedImage (GridT/GridH/GridW).
type MRoPEImageGrid struct {
	GridT, GridH, GridW int
}

// MRoPEPositions is the per-token position grid for one sequence.
type MRoPEPositions struct {
	// T, H, W are each len(tokens) long: token i's temporal, height and width
	// coordinate. For every non-image token all three are equal.
	T, H, W []int32

	// PositionDelta is (highest position + 1) - len(tokens): what a decoded
	// token's position is offset by relative to its index in the sequence.
	// Negative whenever an image is present, since an image spends more tokens
	// than positions. Decode step n (0-based, after the prompt) sits at
	// len(tokens) + PositionDelta + n in all three coordinates.
	PositionDelta int32
}

// TODO: add comment
func (p *MRoPEPositions) NextDecodePosition(promptLen, step int) int32 {
	return intconv.To[int32](promptLen) + p.PositionDelta + intconv.To[int32](step)
}

// TODO: add comment
func ComputeMRoPEPositions(tokens []int32, grids []MRoPEImageGrid, cfg MRoPEConfig) (*MRoPEPositions, error) {
	if cfg.SpatialMergeSize <= 0 {
		return nil, fmt.Errorf("ComputeMRoPEPositions: SpatialMergeSize must be positive, got %d", cfg.SpatialMergeSize)
	}
	for _, tok := range tokens {
		if tok == cfg.VideoTokenID {
			return nil, fmt.Errorf("ComputeMRoPEPositions: video tokens are not supported (found id %d)", tok)
		}
	}

	out := &MRoPEPositions{
		T: make([]int32, len(tokens)),
		H: make([]int32, len(tokens)),
		W: make([]int32, len(tokens)),
	}

	merge := cfg.SpatialMergeSize
	var nextPos int32
	imageIdx := 0
	i := 0

	for i < len(tokens) {
		if tokens[i] != cfg.ImageTokenID {
			out.T[i], out.H[i], out.W[i] = nextPos, nextPos, nextPos
			nextPos++
			i++
			continue
		}

		if imageIdx >= len(grids) {
			return nil, fmt.Errorf("ComputeMRoPEPositions: prompt has more image placeholder runs than the %d grid(s) supplied", len(grids))
		}
		g := grids[imageIdx]
		imageIdx++

		llmT := g.GridT
		llmH := g.GridH / merge
		llmW := g.GridW / merge
		if llmT <= 0 || llmH <= 0 || llmW <= 0 {
			return nil, fmt.Errorf("ComputeMRoPEPositions: image %d has a degenerate merged grid %dx%dx%d", imageIdx-1, llmT, llmH, llmW)
		}
		count := llmT * llmH * llmW

		if i+count > len(tokens) {
			return nil, fmt.Errorf("ComputeMRoPEPositions: image %d needs %d placeholder tokens but only %d remain", imageIdx-1, count, len(tokens)-i)
		}
		for k := 0; k < count; k++ {
			if tokens[i+k] != cfg.ImageTokenID {
				return nil, fmt.Errorf("ComputeMRoPEPositions: image %d's placeholder run is %d tokens long, expected %d for a %dx%dx%d merged grid",
					imageIdx-1, k, count, llmT, llmH, llmW)
			}
		}

		base := nextPos
		k := 0
		for t := 0; t < llmT; t++ {
			for h := 0; h < llmH; h++ {
				for w := 0; w < llmW; w++ {
					out.T[i+k] = base + int32(t)
					out.H[i+k] = base + int32(h)
					out.W[i+k] = base + int32(w)
					k++
				}
			}
		}
		i += count

		span := g.GridH
		if g.GridW > span {
			span = g.GridW
		}
		nextPos = base + intconv.To[int32](span/merge)
	}

	if imageIdx != len(grids) {
		return nil, fmt.Errorf("ComputeMRoPEPositions: %d image grid(s) supplied but the prompt has only %d placeholder run(s)", len(grids), imageIdx)
	}

	out.PositionDelta = nextPos - intconv.To[int32](len(tokens))
	return out, nil
}
