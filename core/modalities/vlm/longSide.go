package vlm

import (
	"math"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// resizeLongSide scales an image down until its longer side is at most maxLongSide; <= 0 is no limit.
func resizeLongSide(img *mediaimage.ImageTensor, maxLongSide int) *mediaimage.ImageTensor {
	h, w := limitLongSide(img.Height, img.Width, maxLongSide)
	if h == img.Height && w == img.Width {
		return img
	}
	return mediaimage.ResizeBicubicPIL8(img, h, w)
}

// limitLongSide is resizeLongSide for the size of an image alone.
func limitLongSide(height, width, maxLongSide int) (int, int) {
	long := max(height, width)
	if maxLongSide <= 0 || long <= maxLongSide {
		return height, width
	}
	scale := float64(maxLongSide) / float64(long)
	fit := func(n int) int { return max(1, int(math.Round(float64(n)*scale))) }
	return fit(height), fit(width)
}
