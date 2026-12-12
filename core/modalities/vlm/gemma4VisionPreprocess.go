package vlm

import (
	"math"

	"github.com/siherrmann/modelrunner/core/media/image"
)

// TODO: add comment
func gemma4ResizeTarget(height, width, patchSize, maxSoftTokens, poolingKernelSize int) (targetH, targetW int) {
	maxPatches := maxSoftTokens * poolingKernelSize * poolingKernelSize
	targetPx := float64(maxPatches) * float64(patchSize*patchSize)
	totalPx := float64(height) * float64(width)
	factor := math.Sqrt(targetPx / totalPx)
	idealHeight := factor * float64(height)
	idealWidth := factor * float64(width)
	sideMult := poolingKernelSize * patchSize

	targetH = int(math.Floor(idealHeight/float64(sideMult))) * sideMult
	targetW = int(math.Floor(idealWidth/float64(sideMult))) * sideMult

	maxSideLength := (maxPatches / (poolingKernelSize * poolingKernelSize)) * sideMult
	if targetH == 0 && targetW == 0 {
		targetH, targetW = sideMult, sideMult
	} else if targetH == 0 {
		targetH = sideMult
		targetW = int(math.Floor(float64(width)/float64(height))) * sideMult
		if targetW > maxSideLength {
			targetW = maxSideLength
		}
	} else if targetW == 0 {
		targetW = sideMult
		targetH = int(math.Floor(float64(height)/float64(width))) * sideMult
		if targetH > maxSideLength {
			targetH = maxSideLength
		}
	}
	return targetH, targetW
}

// TODO: add comment
func gemma4Patchify(img *image.ImageTensor, patchSize, maxSoftTokens, poolingKernelSize int) (patches []float32, positionsX, positionsY []int32, gridH, gridW int) {
	targetH, targetW := gemma4ResizeTarget(img.Height, img.Width, patchSize, maxSoftTokens, poolingKernelSize)
	resized := image.ResizeBicubicPIL8(img, targetH, targetW)

	gridH = targetH / patchSize
	gridW = targetW / patchSize
	numPatches := gridH * gridW
	patchDim := patchSize * patchSize * resized.Channels

	patches = make([]float32, numPatches*patchDim)
	positionsX = make([]int32, numPatches)
	positionsY = make([]int32, numPatches)

	H, W, C := resized.Height, resized.Width, resized.Channels
	for ph := 0; ph < gridH; ph++ {
		for pw := 0; pw < gridW; pw++ {
			patchIdx := ph*gridW + pw
			positionsX[patchIdx] = int32(pw)
			positionsY[patchIdx] = int32(ph)
			base := patchIdx * patchDim
			for py := 0; py < patchSize; py++ {
				row := ph*patchSize + py
				for px := 0; px < patchSize; px++ {
					col := pw*patchSize + px
					out := base + (py*patchSize+px)*C
					for c := 0; c < C; c++ {
						patches[out+c] = resized.Data[c*H*W+row*W+col]
					}
				}
			}
		}
	}
	return patches, positionsX, positionsY, gridH, gridW
}
