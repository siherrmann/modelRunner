package image

import (
	"fmt"
	"math"
)

// Qwen2-VL / Qwen2.5-VL "naive dynamic resolution" preprocessing.
//
// Unlike the fixed-grid SigLIP path in visionProcessor.go (always 512x512 ->
// 1024 patches), this family keeps the image's own aspect ratio and resolution,
// snapping both sides to a multiple of patchSize*mergeSize and only rescaling
// when the resulting patch count falls outside [MinPixels, MaxPixels]. The
// number of vision tokens is therefore an OUTPUT of preprocessing, not a
// constant -- everything downstream (the <|image_pad|> run length, the M-RoPE
// position grid, the vision tower's window partitioning) is derived from the
// GridH/GridW this returns.
//
// Port of transformers' Qwen2VLImageProcessor (smart_resize + the patchify
// reshape/transpose), which olmOCR-2-7B-1025 uses unchanged.

// Qwen2VLPreprocessConfig mirrors preprocessor_config.json. Defaults come from
// Qwen2.5-VL's own config (and olmOCR-2-7B-1025's, which is identical).
type Qwen2VLPreprocessConfig struct {
	PatchSize         int
	TemporalPatchSize int
	MergeSize         int
	MinPixels         int
	MaxPixels         int
	ImageMean         []float32
	ImageStd          []float32
}

// TODO: add comment
func DefaultQwen2VLPreprocessConfig() Qwen2VLPreprocessConfig {
	return Qwen2VLPreprocessConfig{
		PatchSize:         14,
		TemporalPatchSize: 2,
		MergeSize:         2,
		MinPixels:         56 * 56,
		MaxPixels:         14 * 14 * 4 * 1280,
		ImageMean:         []float32{0.48145466, 0.4578275, 0.40821073},
		ImageStd:          []float32{0.26862954, 0.26130258, 0.27577711},
	}
}

// PatchedImage is the preprocessed image in the exact layout the Qwen2.5-VL
// vision tower's patch embedding consumes.
type PatchedImage struct {
	// Patches is [NumPatches, PatchDim] row-major, with
	// PatchDim = Channels*TemporalPatchSize*PatchSize*PatchSize (3*2*14*14 = 1176)
	// and NumPatches = GridT*GridH*GridW.
	//
	// Row order is MERGE-BLOCK-MAJOR, not raster: rows walk
	// (t, h/merge, w/merge, h%merge, w%merge), so each consecutive group of
	// MergeSize*MergeSize rows is one 2x2 spatial block. The patch merger
	// downstream relies on that -- it concatenates each such run of 4 rows
	// into one output token, which is only a contiguous read because of this
	// ordering.
	Patches  []float32
	PatchDim int

	GridT, GridH, GridW int
	MergeSize           int

	// ResizedH / ResizedW are the post-smart_resize pixel dimensions
	// (GridH*PatchSize, GridW*PatchSize).
	ResizedH, ResizedW int
}

// TODO: add comment
func (p *PatchedImage) NumPatches() int { return p.GridT * p.GridH * p.GridW }

// TODO: add comment
func (p *PatchedImage) NumTokens() int {
	m := p.MergeSize * p.MergeSize
	if m <= 0 {
		return p.NumPatches()
	}
	return p.NumPatches() / m
}

// TODO: add comment
func roundByFactor(n float64, factor int) int {
	return int(math.RoundToEven(n/float64(factor))) * factor
}
func ceilByFactor(n float64, factor int) int {
	return int(math.Ceil(n/float64(factor))) * factor
}
func floorByFactor(n float64, factor int) int {
	return int(math.Floor(n/float64(factor))) * factor
}

// TODO: add comment
func SmartResize(height, width, factor, minPixels, maxPixels int) (int, int, error) {
	if height <= 0 || width <= 0 {
		return 0, 0, fmt.Errorf("smart_resize: height and width must be positive, got %dx%d", height, width)
	}
	if factor <= 0 {
		return 0, 0, fmt.Errorf("smart_resize: factor must be positive, got %d", factor)
	}
	hi, lo := height, width
	if hi < lo {
		hi, lo = lo, hi
	}
	if float64(hi)/float64(lo) > 200 {
		return 0, 0, fmt.Errorf("smart_resize: aspect ratio must be < 200, got %d:%d", hi, lo)
	}

	hBar := roundByFactor(float64(height), factor)
	if hBar < factor {
		hBar = factor
	}
	wBar := roundByFactor(float64(width), factor)
	if wBar < factor {
		wBar = factor
	}

	switch {
	case hBar*wBar > maxPixels:
		beta := math.Sqrt(float64(height) * float64(width) / float64(maxPixels))
		hBar = floorByFactor(float64(height)/beta, factor)
		wBar = floorByFactor(float64(width)/beta, factor)
		if hBar < factor {
			hBar = factor
		}
		if wBar < factor {
			wBar = factor
		}
	case hBar*wBar < minPixels:
		beta := math.Sqrt(float64(minPixels) / (float64(height) * float64(width)))
		hBar = ceilByFactor(float64(height)*beta, factor)
		wBar = ceilByFactor(float64(width)*beta, factor)
	}
	return hBar, wBar, nil
}

// TODO: add comment
func PreprocessQwen2VL(img *ImageTensor, cfg Qwen2VLPreprocessConfig) (*PatchedImage, error) {
	if img == nil {
		return nil, fmt.Errorf("PreprocessQwen2VL: nil image")
	}
	if img.Channels != 3 {
		return nil, fmt.Errorf("PreprocessQwen2VL: expected 3 channels, got %d", img.Channels)
	}
	if cfg.PatchSize <= 0 || cfg.MergeSize <= 0 || cfg.TemporalPatchSize <= 0 {
		return nil, fmt.Errorf("PreprocessQwen2VL: invalid config (patch=%d merge=%d temporal=%d)",
			cfg.PatchSize, cfg.MergeSize, cfg.TemporalPatchSize)
	}

	factor := cfg.PatchSize * cfg.MergeSize
	rh, rw, err := SmartResize(img.Height, img.Width, factor, cfg.MinPixels, cfg.MaxPixels)
	if err != nil {
		return nil, err
	}

	resized := ResizeBicubicPIL8(img, rh, rw)

	normalized := Normalize(resized, cfg.ImageMean, cfg.ImageStd)

	return patchifyQwen2VL(normalized, cfg)
}

// TODO: add comment
func patchifyQwen2VL(img *ImageTensor, cfg Qwen2VLPreprocessConfig) (*PatchedImage, error) {
	ps, m, tps := cfg.PatchSize, cfg.MergeSize, cfg.TemporalPatchSize
	if img.Height%(ps*m) != 0 || img.Width%(ps*m) != 0 {
		return nil, fmt.Errorf("patchifyQwen2VL: %dx%d is not a multiple of patch*merge (%d)", img.Height, img.Width, ps*m)
	}

	gridT := 1
	gridH, gridW := img.Height/ps, img.Width/ps
	hBlocks, wBlocks := gridH/m, gridW/m

	channels := img.Channels
	patchDim := channels * tps * ps * ps
	numPatches := gridT * gridH * gridW

	out := &PatchedImage{
		Patches:   make([]float32, numPatches*patchDim),
		PatchDim:  patchDim,
		GridT:     gridT,
		GridH:     gridH,
		GridW:     gridW,
		MergeSize: m,
		ResizedH:  img.Height,
		ResizedW:  img.Width,
	}

	hw := img.Height * img.Width
	row := 0
	for t := 0; t < gridT; t++ {
		for hb := 0; hb < hBlocks; hb++ {
			for wb := 0; wb < wBlocks; wb++ {
				for hm := 0; hm < m; hm++ {
					for wm := 0; wm < m; wm++ {
						patchY := (hb*m + hm) * ps
						patchX := (wb*m + wm) * ps
						base := row * patchDim
						for c := 0; c < channels; c++ {
							cOff := c * hw
							for tt := 0; tt < tps; tt++ {
								dst := base + (c*tps+tt)*ps*ps
								for py := 0; py < ps; py++ {
									srcRow := cOff + (patchY+py)*img.Width + patchX
									copy(out.Patches[dst+py*ps:dst+py*ps+ps], img.Data[srcRow:srcRow+ps])
								}
							}
						}
						row++
					}
				}
			}
		}
	}
	return out, nil
}
