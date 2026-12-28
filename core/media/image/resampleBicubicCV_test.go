package image

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCvFilters(t *testing.T) {
	t.Run("shares add up to one and stay in the image", func(t *testing.T) {
		for _, f := range cvFilters(5, 13) {
			assert.InDelta(t, 1, f.w[0]+f.w[1]+f.w[2]+f.w[3], 1e-6)
			for _, at := range f.at {
				assert.True(t, at >= 0 && at < 5)
			}
		}
	})
}

func TestResizeBicubicCV(t *testing.T) {
	t.Run("a checkerboard as OpenCV resizes it, beyond the range too", func(t *testing.T) {
		img := &ImageTensor{Channels: 1, Height: 2, Width: 2, Data: []float32{0, 1, 1, 0}}
		assert.InDeltaSlice(t, []float32{-0.23318481, 0.16888428, 0.83111572, 1.23318481}, ResizeBicubicCV(img, 4, 4).Data[:4], 1e-6)
	})
	t.Run("both axes alike", func(t *testing.T) {
		img := &ImageTensor{Channels: 1, Height: 2, Width: 3, Data: []float32{0, 1, 3, 2, 5, 4}}
		turned := &ImageTensor{Channels: 1, Height: 3, Width: 2, Data: []float32{0, 2, 1, 5, 3, 4}}
		a, b := ResizeBicubicCV(img, 5, 7), ResizeBicubicCV(turned, 7, 5)
		for y := range 5 {
			for x := range 7 {
				assert.InDelta(t, a.Data[y*7+x], b.Data[x*5+y], 1e-5)
			}
		}
	})
	t.Run("the same size is the same image", func(t *testing.T) {
		img := NewImageTensor(3, 4, 4)
		assert.Same(t, img, ResizeBicubicCV(img, 4, 4))
	})
}
