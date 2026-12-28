package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// Per-patch (height, width) rotary position ids for Qwen2-VL/Qwen2.5-VL's
// vision transformer -- a direct port of transformers' get_vision_position_ids
// (transformers.vision_utils, include_temporal=False path), verified
// element-for-element against it in qwen25vlVisionRope_test.go.
//
// These feed gpuer's VisionRoPE2D (see that method's doc comment in
// gpuer/backend/mathVision.go, and mg_vision_rope2d in
// gpuer/platform/metal/shaders/rope.metal for the GPU-side rotation math this
// sets up) -- this file only computes the two small per-token integer
// position arrays; the actual sin/cos and rotation happen on GPU.
//
// Position ids are computed in RAW PATCH order (pre-window-reorder, matching
// image.PatchedImage's own merge-block-major row order) and are ALREADY
// block-major over merge-size blocks, exactly like the patch rows themselves
// -- both come from the same (h//m, w//m, h%m, w%m) reshape/transpose the
// reference applies. That's what makes reordering both the patch matrix and
// this position data by the SAME per-merge-group window permutation (see
// qwen25vlVisionWindow.go) keep them aligned to each other.

// VisionPatchPositions holds one image's per-patch rotary position ids.
type VisionPatchPositions struct {
	// HPos, WPos are int32, length gridT*gridH*gridW (one entry per raw
	// patch, in the same order as image.PatchedImage.Patches).
	HPos, WPos []int32
}

// TODO: add comment
func ComputeVisionPatchPositions(gridT, gridH, gridW, mergeSize int) (*VisionPatchPositions, error) {
	if mergeSize <= 0 {
		return nil, fmt.Errorf("ComputeVisionPatchPositions: mergeSize must be positive, got %d", mergeSize)
	}
	if gridH%mergeSize != 0 || gridW%mergeSize != 0 {
		return nil, fmt.Errorf("ComputeVisionPatchPositions: grid %dx%d is not a multiple of mergeSize %d", gridH, gridW, mergeSize)
	}

	hBlocks, wBlocks := gridH/mergeSize, gridW/mergeSize
	n := gridT * gridH * gridW
	hPos := make([]int32, 0, n)
	wPos := make([]int32, 0, n)

	for t := 0; t < gridT; t++ {
		for hb := 0; hb < hBlocks; hb++ {
			for wb := 0; wb < wBlocks; wb++ {
				for hm := 0; hm < mergeSize; hm++ {
					for wm := 0; wm < mergeSize; wm++ {
						hPos = append(hPos, intconv.To[int32](hb*mergeSize+hm))
						wPos = append(wPos, intconv.To[int32](wb*mergeSize+wm))
					}
				}
			}
		}
	}
	return &VisionPatchPositions{HPos: hPos, WPos: wPos}, nil
}

// TODO: add comment
func ReorderByWindowGroups(vals []int32, windowIndex []int32, mergeUnit int) ([]int32, error) {
	if mergeUnit <= 0 {
		return nil, fmt.Errorf("ReorderByWindowGroups: mergeUnit must be positive, got %d", mergeUnit)
	}
	if len(vals)%mergeUnit != 0 {
		return nil, fmt.Errorf("ReorderByWindowGroups: len(vals)=%d is not a multiple of mergeUnit=%d", len(vals), mergeUnit)
	}
	numGroups := len(vals) / mergeUnit
	if len(windowIndex) != numGroups {
		return nil, fmt.Errorf("ReorderByWindowGroups: windowIndex has %d entries, expected %d groups", len(windowIndex), numGroups)
	}

	out := make([]int32, len(vals))
	for dstGroup, srcGroup32 := range windowIndex {
		srcGroup := int(srcGroup32)
		copy(out[dstGroup*mergeUnit:(dstGroup+1)*mergeUnit], vals[srcGroup*mergeUnit:(srcGroup+1)*mergeUnit])
	}
	return out, nil
}
