package image

import (
	"context"
	"fmt"
	"image"
)

// FeatureExtractor defines the multi-modal feature extraction interface.
type FeatureExtractor interface {
	Process(ctx context.Context, input any) (any, error)
}

// VisionProcessor handles image resizing, normalization, and tensor conversions.
type VisionProcessor struct {
	targetWidth  int
	targetHeight int
}

func NewVisionProcessor(width, height int) *VisionProcessor {
	return &VisionProcessor{
		targetWidth:  width,
		targetHeight: height,
	}
}

func (vp *VisionProcessor) Process(ctx context.Context, input any) (any, error) {
	if img, ok := input.(image.Image); ok {
		bounds := img.Bounds()
		w, h := bounds.Dx(), bounds.Dy()
		t := NewImageTensor(3, h, w)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, g, b, _ := img.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
				t.Data[0*h*w+y*w+x] = float32(r) / 65535.0
				t.Data[1*h*w+y*w+x] = float32(g) / 65535.0
				t.Data[2*h*w+y*w+x] = float32(b) / 65535.0
			}
		}
		resized := ResizeBilinear(t, vp.targetHeight, vp.targetWidth)
		return resized, nil
	}

	if imgTensor, ok := input.(*ImageTensor); ok {
		resized := ResizeBilinear(imgTensor, vp.targetHeight, vp.targetWidth)
		return resized, nil
	}

	return nil, fmt.Errorf("expected image.Image or *image.ImageTensor input, got %T", input)
}
