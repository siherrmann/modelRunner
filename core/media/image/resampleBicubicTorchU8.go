package image

// ResizeBicubicTorchU8 is bit-exact with torchvision/ATen's antialiased bicubic
// resize of a uint8 CPU tensor (the path HF's Gemma4 image processor takes), as
// opposed to ResizeBicubicPIL8 which matches Pillow.
//
// Both run the same two-pass (horizontal then vertical, uint8 in between)
// fixed-point convolution over the same Pillow-style coefficients, but ATen's
// AVX2 kernels use int16 coefficients: the precision is the largest number of
// fractional bits for which every quantized coefficient of the axis still fits
// in int16, instead of Pillow's fixed 22. For a typical downscale that is 14
// bits, and the difference flips ~0.14% of the output pixels by one uint8 step
// (verified against torchvision on a real photo: 0 mismatching pixels with this
// function, 2011+476 with ResizeBicubicPIL8).
func ResizeBicubicTorchU8(img *ImageTensor, targetH, targetW int) *ImageTensor {
	if img == nil {
		return nil
	}
	src := make([]uint8, len(img.Data))
	for i, v := range img.Data {
		src[i] = quantizeToUint8(v)
	}
	tmp, tmpH, tmpW := src, img.Height, img.Width
	if targetW != tmpW {
		tmp = resampleAxisTorchU8(tmp, img.Channels, tmpH, tmpW, targetW, true)
		tmpW = targetW
	}
	if targetH != tmpH {
		tmp = resampleAxisTorchU8(tmp, img.Channels, tmpH, tmpW, targetH, false)
		tmpH = targetH
	}
	out := NewImageTensor(img.Channels, tmpH, tmpW)
	for i, v := range tmp {
		out.Data[i] = float32(v) / 255.0
	}
	return out
}

func quantizeCoeffsBits(weights [][]float64, bits uint) (k [][]int64, maxAbs int64) {
	one := float64(int64(1) << bits)
	k = make([][]int64, len(weights))
	for i, w := range weights {
		k[i] = make([]int64, len(w))
		for j, c := range w {
			var q int64
			if c < 0 {
				q = int64(-0.5 + c*one)
			} else {
				q = int64(0.5 + c*one)
			}
			k[i][j] = q
			if a := q; a < 0 {
				if -a > maxAbs {
					maxAbs = -a
				}
			} else if a > maxAbs {
				maxAbs = a
			}
		}
	}
	return k, maxAbs
}

func resampleAxisTorchU8(src []uint8, channels, h, w, outSize int, horizontal bool) []uint8 {
	inSize, outH, outW := h, h, w
	if horizontal {
		inSize, outW = w, outSize
	} else {
		outH = outSize
	}
	starts, lens, fw := resampleCoeffs(inSize, outSize)

	// Largest precision whose coefficients all fit in int16.
	bits := uint(0)
	for b := uint(1); b < 22; b++ {
		_, m := quantizeCoeffsBits(fw, b)
		if m > 0x7fff {
			break
		}
		bits = b
	}
	kk, _ := quantizeCoeffsBits(fw, bits)
	rounding := int64(1) << (bits - 1)
	clip := func(v int64) uint8 {
		v >>= bits
		if v <= 0 {
			return 0
		}
		if v >= 255 {
			return 255
		}
		return uint8(v)
	}

	dst := make([]uint8, channels*outH*outW)
	for c := 0; c < channels; c++ {
		srcC, dstC := c*h*w, c*outH*outW
		for y := 0; y < outH; y++ {
			for x := 0; x < outW; x++ {
				ss := rounding
				if horizontal {
					s, k := starts[x], kk[x]
					for i := 0; i < lens[x]; i++ {
						ss += int64(src[srcC+y*w+s+i]) * k[i]
					}
				} else {
					s, k := starts[y], kk[y]
					for i := 0; i < lens[y]; i++ {
						ss += int64(src[srcC+(s+i)*w+x]) * k[i]
					}
				}
				dst[dstC+y*outW+x] = clip(ss)
			}
		}
	}
	return dst
}
