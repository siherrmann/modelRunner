package image

import (
	"fmt"
	"math"
)

// PixtralPreprocessConfig says how the towers of the Pixtral family want an image: its own aspect ratio, at most LongestEdge pixels wide and high.
type PixtralPreprocessConfig struct {
	PatchSize, MergeSize, LongestEdge int
	Mean, Std                         []float32
}

// Size is the size in pixels an image of this size is given to the tower with: shrunk to the longest edge, then every side rounded up to whole
// merged patches.
func (c PixtralPreprocessConfig) Size(height, width int) (h, w int, err error) {
	unit := c.PatchSize * c.MergeSize
	if height <= 0 || width <= 0 || unit <= 0 || c.LongestEdge < unit {
		return 0, 0, fmt.Errorf("an image of %dx%d for patches of %dx%d and a longest edge of %d", width, height, c.PatchSize, c.MergeSize, c.LongestEdge)
	}
	ratio := math.Max(1, float64(max(height, width))/float64(c.LongestEdge))
	side := func(edge int) int {
		if ratio > 1 {
			edge = max(1, int(math.RoundToEven(float64(edge)/ratio)))
		}
		return (edge + unit - 1) / unit * unit
	}
	return side(height), side(width), nil
}

// Preprocess resizes, normalises and cuts an image into patches of [3, PatchSize, PatchSize], merge block by merge block.
func (c PixtralPreprocessConfig) Preprocess(img *ImageTensor) (*PatchedImage, error) {
	if img == nil || img.Channels != 3 {
		return nil, fmt.Errorf("not an image with three channels")
	}
	h, w, err := c.Size(img.Height, img.Width)
	if err != nil {
		return nil, err
	}
	return patchifyQwen2VL(Normalize(ResizeBicubicCV(img, h, w), c.Mean, c.Std), Qwen2VLPreprocessConfig{PatchSize: c.PatchSize, MergeSize: c.MergeSize, TemporalPatchSize: 1})
}
