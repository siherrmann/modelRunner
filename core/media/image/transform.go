// Package image implements bilinear resize, normalize, and patchify entirely
// on CPU, deliberately -- these run once per input image on a few hundred KB
// before any GPU buffer exists (there is nothing resident to dispatch a
// kernel against yet), and the images this decodes typically arrive as
// compressed JPEG/PNG that has to be CPU-decoded first regardless. Moving
// this to GPU would add two transfers (host->device for the raw pixels,
// device->host for the resulting tensor) to save microseconds of CPU math.
// Recorded so a future audit doesn't re-flag "CPU math that should be on
// GPU" here the way it correctly does for the audio front-end's STFT (see
// audit-round-2.md, Tier D2).
package image

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
)

// ImageTensor represents a 3D float32 image tensor in CHW format (Channels, Height, Width).
type ImageTensor struct {
	Data     []float32
	Channels int
	Height   int
	Width    int
}

// TODO: add comment
func NewImageTensor(c, h, w int) *ImageTensor {
	return &ImageTensor{
		Data:     make([]float32, c*h*w),
		Channels: c,
		Height:   h,
		Width:    w,
	}
}

// LoadImage reads a PNG or JPEG file into a CHW float32 tensor with values in
// [0,1]. JPEG files are decoded only by the bit-exact libjpeg port in
// jpegExact.go, so pixels (and the embeddings computed from them) match Pillow and
// the HuggingFace processors; a JPEG that decoder cannot handle is an error.
func LoadImage(path string) (*ImageTensor, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("failed to open image file %s: %w", path, err)
	}
	img, err := Decode(data)
	if err != nil {
		return nil, fmt.Errorf("failed to decode image file %s: %w", path, err)
	}
	return img, nil
}

// Decode is LoadImage for a file in memory.
func Decode(data []byte) (*ImageTensor, error) {
	if len(data) >= 2 && data[0] == 0xFF && data[1] == 0xD8 {
		rgb, w, h, err := decodeJPEGExact(data)
		if err != nil {
			return nil, err
		}
		tensor := NewImageTensor(3, h, w)
		for i := 0; i < w*h; i++ {
			tensor.Data[0*h*w+i] = float32(rgb[3*i]) / 255.0
			tensor.Data[1*h*w+i] = float32(rgb[3*i+1]) / 255.0
			tensor.Data[2*h*w+i] = float32(rgb[3*i+2]) / 255.0
		}
		return tensor, nil
	}

	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	tensor := NewImageTensor(3, h, w)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := img.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			tensor.Data[0*h*w+y*w+x] = float32(r) / 65535.0
			tensor.Data[1*h*w+y*w+x] = float32(g) / 65535.0
			tensor.Data[2*h*w+y*w+x] = float32(b) / 65535.0
		}
	}
	return tensor, nil
}

// TODO: add comment
func ResizeBilinear(img *ImageTensor, targetH, targetW int) *ImageTensor {
	out := NewImageTensor(img.Channels, targetH, targetW)
	scaleY := float32(img.Height) / float32(targetH)
	scaleX := float32(img.Width) / float32(targetW)

	for c := 0; c < img.Channels; c++ {
		cOffset := c * img.Height * img.Width
		outCOffset := c * targetH * targetW

		for y := 0; y < targetH; y++ {
			srcY := (float32(y)+0.5)*scaleY - 0.5
			y0 := int(math.Floor(float64(srcY)))
			y1 := y0 + 1
			dy := srcY - float32(y0)

			if y0 < 0 {
				y0 = 0
			}
			if y1 >= img.Height {
				y1 = img.Height - 1
			}

			for x := 0; x < targetW; x++ {
				srcX := (float32(x)+0.5)*scaleX - 0.5
				x0 := int(math.Floor(float64(srcX)))
				x1 := x0 + 1
				dx := srcX - float32(x0)

				if x0 < 0 {
					x0 = 0
				}
				if x1 >= img.Width {
					x1 = img.Width - 1
				}

				v00 := img.Data[cOffset+y0*img.Width+x0]
				v01 := img.Data[cOffset+y0*img.Width+x1]
				v10 := img.Data[cOffset+y1*img.Width+x0]
				v11 := img.Data[cOffset+y1*img.Width+x1]

				interp := (1-dx)*(1-dy)*v00 + dx*(1-dy)*v01 + (1-dx)*dy*v10 + dx*dy*v11
				out.Data[outCOffset+y*targetW+x] = interp
			}
		}
	}
	return out
}

// TODO: add comment
func Normalize(img *ImageTensor, mean, std []float32) *ImageTensor {
	out := NewImageTensor(img.Channels, img.Height, img.Width)
	hw := img.Height * img.Width

	for c := 0; c < img.Channels; c++ {
		m := float32(0.0)
		if c < len(mean) {
			m = mean[c]
		}
		s := float32(1.0)
		if c < len(std) && std[c] != 0 {
			s = std[c]
		}

		cOffset := c * hw
		for i := 0; i < hw; i++ {
			out.Data[cOffset+i] = (img.Data[cOffset+i] - m) / s
		}
	}
	return out
}

// TODO: add comment
func Patchify(img *ImageTensor, patchH, patchW int) (patches []float32, numPatches, patchDim int) {
	numPatchesY := img.Height / patchH
	numPatchesX := img.Width / patchW
	numPatches = numPatchesY * numPatchesX
	patchDim = img.Channels * patchH * patchW
	patches = make([]float32, numPatches*patchDim)

	pIdx := 0
	for py := 0; py < numPatchesY; py++ {
		for px := 0; px < numPatchesX; px++ {
			patchOffset := pIdx * patchDim
			pIdx++
			dIdx := 0

			for c := 0; c < img.Channels; c++ {
				cOffset := c * img.Height * img.Width
				for y := 0; y < patchH; y++ {
					imgY := py*patchH + y
					for x := 0; x < patchW; x++ {
						imgX := px*patchW + x
						patches[patchOffset+dIdx] = img.Data[cOffset+imgY*img.Width+imgX]
						dIdx++
					}
				}
			}
		}
	}

	return patches, numPatches, patchDim
}

// TODO: add comment
func ClampFloat(val, minVal, maxVal float32) float32 {
	if val < minVal {
		return minVal
	}
	if val > maxVal {
		return maxVal
	}
	return val
}

// TODO: add comment
func (img *ImageTensor) ToNRGBA() *image.NRGBA {
	rgba := image.NewNRGBA(image.Rect(0, 0, img.Width, img.Height))
	hw := img.Height * img.Width
	for y := 0; y < img.Height; y++ {
		for x := 0; x < img.Width; x++ {
			rVal := float32(0)
			gVal := float32(0)
			bVal := float32(0)
			if img.Channels > 0 {
				rVal = img.Data[0*hw+y*img.Width+x]
			}
			if img.Channels > 1 {
				gVal = img.Data[1*hw+y*img.Width+x]
			}
			if img.Channels > 2 {
				bVal = img.Data[2*hw+y*img.Width+x]
			}
			r := byte(ClampFloat(rVal*255.0, 0, 255))
			g := byte(ClampFloat(gVal*255.0, 0, 255))
			b := byte(ClampFloat(bVal*255.0, 0, 255))
			rgba.SetNRGBA(x, y, color.NRGBA{R: r, G: g, B: b, A: 255})
		}
	}
	return rgba
}

// TODO: add comment
func (img *ImageTensor) SavePNG(path string) error {
	f, err := os.Create(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return fmt.Errorf("failed to create PNG file %s: %w", path, err)
	}
	defer f.Close()

	if err := png.Encode(f, img.ToNRGBA()); err != nil {
		return fmt.Errorf("failed to encode PNG file %s: %w", path, err)
	}
	return nil
}

// TODO: add comment
func SavePNG(path string, img *ImageTensor) error {
	if img == nil {
		return fmt.Errorf("nil image tensor")
	}
	return img.SavePNG(path)
}
