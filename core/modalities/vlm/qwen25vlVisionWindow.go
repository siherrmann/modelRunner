package vlm

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// Window attention index computation for Qwen2-VL/Qwen2.5-VL's vision
// transformer -- a direct port of transformers' get_vision_window_index
// (transformers.vision_utils), verified element-for-element against it in
// qwen25vlVisionWindow_test.go.
//
// Most vision transformer layers (all but four, at 1-indexed positions
// WAPattern, 2*WAPattern, ...) attend only WITHIN a window of merged tokens,
// not across the whole image -- windowIndex is the permutation that groups
// tokens by window so attention can be computed as ordinary bidirectional
// attention over each contiguous run (see cuWindowSeqlens), with no masking
// needed. It operates at MERGED-TOKEN granularity: each entry addresses one
// group of MergeSize*MergeSize raw patches, which is exactly the granularity
// PreprocessQwen2VL's patch rows are already grouped at (see
// image.PatchedImage's doc comment) -- reordering the raw patch matrix by
// windowIndex is therefore a plain group-of-N-rows permutation, not a
// re-derivation of any structure.
//
// Windows at the grid's right/bottom edge can be SMALLER than a full window
// (the grid need not be a multiple of the window size) -- there is no
// padding token inserted for this; cuWindowSeqlens simply records a shorter
// run there. This is why attention needs real per-window sequence
// boundaries rather than a fixed window size.

// VisionWindowIndex is one image's window-attention layout.
type VisionWindowIndex struct {
	// Index is a permutation of [0, numMergedTokens): Index[i] is which
	// original merged-token position ends up at window-major position i.
	// Equivalently, gathering the merged-token-grouped patch matrix's rows by
	// Index reorders it into window-major order.
	Index []int32

	// CuWindowSeqlens are cumulative window boundaries in MERGED-TOKEN units
	// (length = number of windows + 1, CuWindowSeqlens[0] == 0): window w
	// occupies merged-token positions [CuWindowSeqlens[w], CuWindowSeqlens[w+1])
	// in the WINDOW-MAJOR (post-Index) order.
	CuWindowSeqlens []int32

	// ReverseIndex undoes Index: gathering window-major merger output by
	// ReverseIndex restores original merged-token order. ReverseIndex is
	// Index's inverse permutation (argsort(Index)), i.e.
	// ReverseIndex[Index[i]] == i for every i.
	ReverseIndex []int32
}

// TODO: add comment
func ComputeVisionWindowIndex(gridT, gridH, gridW, mergeSize, windowSize, patchSize int) (*VisionWindowIndex, error) {
	if mergeSize <= 0 || windowSize <= 0 || patchSize <= 0 {
		return nil, fmt.Errorf("ComputeVisionWindowIndex: mergeSize/windowSize/patchSize must be positive (got %d/%d/%d)", mergeSize, windowSize, patchSize)
	}
	if gridH%mergeSize != 0 || gridW%mergeSize != 0 {
		return nil, fmt.Errorf("ComputeVisionWindowIndex: grid %dx%d is not a multiple of mergeSize %d", gridH, gridW, mergeSize)
	}

	winMerged := windowSize / mergeSize / patchSize
	if winMerged <= 0 {
		return nil, fmt.Errorf("ComputeVisionWindowIndex: windowSize %d too small for mergeSize %d / patchSize %d", windowSize, mergeSize, patchSize)
	}

	llmGridH := gridH / mergeSize
	llmGridW := gridW / mergeSize
	numMerged := gridT * llmGridH * llmGridW

	var index []int32
	cu := []int32{0}

	padH := (winMerged - llmGridH%winMerged) % winMerged
	padW := (winMerged - llmGridW%winMerged) % winMerged
	numWinH := (llmGridH + padH) / winMerged
	numWinW := (llmGridW + padW) / winMerged

	for t := 0; t < gridT; t++ {
		frameBase := intconv.To[int32](t * llmGridH * llmGridW)
		for wh := 0; wh < numWinH; wh++ {
			for ww := 0; ww < numWinW; ww++ {
				hStart := wh * winMerged
				wStart := ww * winMerged
				hEnd := hStart + winMerged
				if hEnd > llmGridH {
					hEnd = llmGridH
				}
				wEnd := wStart + winMerged
				if wEnd > llmGridW {
					wEnd = llmGridW
				}
				count := int32(0)
				for h := hStart; h < hEnd; h++ {
					for w := wStart; w < wEnd; w++ {
						index = append(index, frameBase+intconv.To[int32](h*llmGridW+w))
						count++
					}
				}
				cu = append(cu, cu[len(cu)-1]+count*intconv.To[int32](mergeSize*mergeSize))
			}
		}
	}

	if len(index) != numMerged {
		return nil, fmt.Errorf("ComputeVisionWindowIndex: internal error, built %d window entries for %d merged tokens", len(index), numMerged)
	}

	reverse := make([]int32, numMerged)
	for i, orig := range index {
		reverse[orig] = int32(i)
	}

	return &VisionWindowIndex{Index: index, CuWindowSeqlens: cu, ReverseIndex: reverse}, nil
}

// TODO: add comment
func ReorderPatchRowsByWindow(rows []float32, rowWidth int, windowIndex []int32, mergeUnit int) ([]float32, error) {
	if rowWidth <= 0 || mergeUnit <= 0 {
		return nil, fmt.Errorf("ReorderPatchRowsByWindow: rowWidth/mergeUnit must be positive (got %d/%d)", rowWidth, mergeUnit)
	}
	groupWidth := rowWidth * mergeUnit
	if len(rows)%groupWidth != 0 {
		return nil, fmt.Errorf("ReorderPatchRowsByWindow: len(rows)=%d is not a multiple of rowWidth*mergeUnit=%d", len(rows), groupWidth)
	}
	numGroups := len(rows) / groupWidth
	if len(windowIndex) != numGroups {
		return nil, fmt.Errorf("ReorderPatchRowsByWindow: windowIndex has %d entries, expected %d groups", len(windowIndex), numGroups)
	}

	out := make([]float32, len(rows))
	for dstGroup, srcGroup32 := range windowIndex {
		srcGroup := int(srcGroup32)
		copy(out[dstGroup*groupWidth:(dstGroup+1)*groupWidth], rows[srcGroup*groupWidth:(srcGroup+1)*groupWidth])
	}
	return out, nil
}
