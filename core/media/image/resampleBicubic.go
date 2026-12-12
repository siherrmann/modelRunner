package image

import "math"

const (
	PIL_PRECISION_BITS = 32 - 8 - 2 // TODO: add info
)

// Pillow-compatible antialiased bicubic resampling.
//
// This exists because ResizeBilinear is NOT interchangeable with it for the
// vision-model preprocessing path. HF's image processors resample with
// PIL.Image.BICUBIC, and PIL widens the filter's support by the reduction
// factor when downscaling, so a 2000px page shrunk to 1400px averages ~6
// source pixels per output pixel. ResizeBilinear samples exactly 4 neighbours
// no matter how large the reduction is, which aliases thin strokes -- fine for
// a 512x512 SigLIP thumbnail, visibly wrong for OCR on dense text, where the
// whole reason the model is handed a high-resolution grid is that individual
// glyph strokes are one or two pixels wide.
//
// Two variants:
//
//   - ResizeBicubic     -- float arithmetic throughout. Use for float feature
//     maps, or where a half-step of luma is irrelevant.
//   - ResizeBicubicPIL8 -- bit-exact with PIL for 8-bit images. Use for model
//     preprocessing.
//
// They are not the same function with different precision. PIL's 8-bit path
// runs each pass in 22-bit fixed point and rounds the intermediate back to
// uint8 BETWEEN the horizontal and vertical passes, so the vertical pass reads
// quantized input. Doing the passes in float and quantizing once at the end
// lands ±1/255 away on a few percent of pixels -- which is exactly one uint8
// step, small but not zero, and it makes "is our preprocessing right?"
// unanswerable by comparison against the reference implementation.

// pilPrecisionBits mirrors Pillow's PRECISION_BITS (32 - 8 - 2) in Resample.c.

// TODO: add comment
func bicubicFilter(x float64) float64 {
	const a = -0.5
	if x < 0 {
		x = -x
	}
	if x < 1.0 {
		return ((a+2.0)*x-(a+3.0))*x*x + 1.0
	}
	if x < 2.0 {
		return (((x-5.0)*x+8.0)*x - 4.0) * a
	}
	return 0.0
}

// TODO: add comment
func resampleCoeffs(inSize, outSize int) (starts []int, lens []int, weights [][]float64) {
	const support = 2.0

	scale := float64(inSize) / float64(outSize)
	filterScale := scale
	if filterScale < 1.0 {
		filterScale = 1.0
	}
	sup := support * filterScale

	starts = make([]int, outSize)
	lens = make([]int, outSize)
	weights = make([][]float64, outSize)

	for xx := 0; xx < outSize; xx++ {
		center := (float64(xx) + 0.5) * scale
		xmin := int(center - sup + 0.5)
		if xmin < 0 {
			xmin = 0
		}
		xmax := int(center + sup + 0.5)
		if xmax > inSize {
			xmax = inSize
		}
		n := xmax - xmin
		if n <= 0 {
			starts[xx], lens[xx], weights[xx] = 0, 1, []float64{1}
			continue
		}

		w := make([]float64, n)
		sum := 0.0
		for i := 0; i < n; i++ {
			v := bicubicFilter((float64(xmin+i) - center + 0.5) / filterScale)
			w[i] = v
			sum += v
		}
		if sum != 0 {
			for i := range w {
				w[i] /= sum
			}
		}
		starts[xx], lens[xx], weights[xx] = xmin, n, w
	}
	return starts, lens, weights
}

// TODO: add comment
func ResizeBicubic(img *ImageTensor, targetH, targetW int) *ImageTensor {
	if img == nil {
		return nil
	}
	if targetH == img.Height && targetW == img.Width {
		out := NewImageTensor(img.Channels, targetH, targetW)
		copy(out.Data, img.Data)
		return out
	}
	horiz := resampleAxisFloat(img, targetW, true)
	return resampleAxisFloat(horiz, targetH, false)
}

func resampleAxisFloat(img *ImageTensor, outSize int, horizontal bool) *ImageTensor {
	inSize := img.Height
	if horizontal {
		inSize = img.Width
	}
	outH, outW := img.Height, img.Width
	if horizontal {
		outW = outSize
	} else {
		outH = outSize
	}
	if inSize == outSize {
		out := NewImageTensor(img.Channels, outH, outW)
		copy(out.Data, img.Data)
		return out
	}

	starts, lens, weights := resampleCoeffs(inSize, outSize)
	out := NewImageTensor(img.Channels, outH, outW)

	for c := 0; c < img.Channels; c++ {
		srcC := c * img.Height * img.Width
		dstC := c * outH * outW
		if horizontal {
			for y := 0; y < img.Height; y++ {
				srcRow := srcC + y*img.Width
				dstRow := dstC + y*outW
				for x := 0; x < outW; x++ {
					acc := 0.0
					s, w := starts[x], weights[x]
					for i := 0; i < lens[x]; i++ {
						acc += w[i] * float64(img.Data[srcRow+s+i])
					}
					out.Data[dstRow+x] = float32(acc)
				}
			}
		} else {
			for y := 0; y < outH; y++ {
				s, w := starts[y], weights[y]
				dstRow := dstC + y*outW
				for x := 0; x < outW; x++ {
					acc := 0.0
					for i := 0; i < lens[y]; i++ {
						acc += w[i] * float64(img.Data[srcC+(s+i)*img.Width+x])
					}
					out.Data[dstRow+x] = float32(acc)
				}
			}
		}
	}
	return out
}

// TODO: add comment
func ResizeBicubicPIL8(img *ImageTensor, targetH, targetW int) *ImageTensor {
	if img == nil {
		return nil
	}
	src := make([]uint8, len(img.Data))
	for i, v := range img.Data {
		src[i] = quantizeToUint8(v)
	}

	tmp, tmpH, tmpW := src, img.Height, img.Width
	if targetW != img.Width {
		tmp = resampleAxisPIL8(tmp, img.Channels, tmpH, tmpW, targetW, true)
		tmpW = targetW
	}
	if targetH != tmpH {
		tmp = resampleAxisPIL8(tmp, img.Channels, tmpH, tmpW, targetH, false)
		tmpH = targetH
	}

	out := NewImageTensor(img.Channels, tmpH, tmpW)
	for i, v := range tmp {
		out.Data[i] = float32(v) / 255.0
	}
	return out
}

// TODO: add comment
func quantizeToUint8(v float32) uint8 {
	q := math.Round(float64(v) * 255.0)
	if q <= 0 {
		return 0
	}
	if q >= 255 {
		return 255
	}
	return uint8(q)
}

// TODO: add comment
func quantizeCoeffs(weights [][]float64) [][]int64 {
	const one = float64(int64(1) << PIL_PRECISION_BITS)
	out := make([][]int64, len(weights))
	for i, w := range weights {
		k := make([]int64, len(w))
		for j, c := range w {
			if c < 0 {
				k[j] = int64(-0.5 + c*one)
			} else {
				k[j] = int64(0.5 + c*one)
			}
		}
		out[i] = k
	}
	return out
}

// TODO: add comment
func clip8(in int64) uint8 {
	v := in >> PIL_PRECISION_BITS
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v)
}

// TODO: add comment
func resampleAxisPIL8(src []uint8, channels, h, w, outSize int, horizontal bool) []uint8 {
	inSize := h
	if horizontal {
		inSize = w
	}
	outH, outW := h, w
	if horizontal {
		outW = outSize
	} else {
		outH = outSize
	}

	starts, lens, fw := resampleCoeffs(inSize, outSize)
	kk := quantizeCoeffs(fw)
	const rounding = int64(1) << (PIL_PRECISION_BITS - 1)

	dst := make([]uint8, channels*outH*outW)
	for c := 0; c < channels; c++ {
		srcC := c * h * w
		dstC := c * outH * outW
		if horizontal {
			for y := 0; y < h; y++ {
				srcRow := srcC + y*w
				dstRow := dstC + y*outW
				for x := 0; x < outW; x++ {
					ss := rounding
					s, k := starts[x], kk[x]
					for i := 0; i < lens[x]; i++ {
						ss += int64(src[srcRow+s+i]) * k[i]
					}
					dst[dstRow+x] = clip8(ss)
				}
			}
		} else {
			for y := 0; y < outH; y++ {
				s, k := starts[y], kk[y]
				dstRow := dstC + y*outW
				for x := 0; x < outW; x++ {
					ss := rounding
					for i := 0; i < lens[y]; i++ {
						ss += int64(src[srcC+(s+i)*w+x]) * k[i]
					}
					dst[dstRow+x] = clip8(ss)
				}
			}
		}
	}
	return dst
}
