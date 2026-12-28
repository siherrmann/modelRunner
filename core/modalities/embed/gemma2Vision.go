package embed

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"

	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// gemma2Vision is EmbeddingGemma 2's image tower: architecturally the Gemma 4
// vision tower (vlm.Gemma4VisionEncoder) over the same tensor names minus the
// "model." prefix, followed by embed_vision (RMSNorm w/o scale + 768->512).
type gemma2Vision struct {
	enc    *vlm.Gemma4VisionEncoder
	stream backend.Stream

	patchSize, maxSoftTokens, poolK int
	outDim                          int
}

func newGemma2Vision(ck *gemma2Checkpoint, drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream) (*gemma2Vision, error) {
	if ck == nil || ck.Cfg.Vision == nil {
		return nil, fmt.Errorf("embed: checkpoint has no vision_config")
	}
	vc := ck.Cfg.Vision
	if vc.Standardize {
		return nil, fmt.Errorf("embed: vision standardize=true is not supported")
	}
	maxSoft := vc.DefaultOutputLength
	if maxSoft == 0 {
		maxSoft = 280 // processor_config image_processor.max_soft_tokens
	}
	eps := vc.RMSNormEps
	if eps == 0 {
		eps = 1e-6
	}
	theta := vc.RopeParameters.RopeTheta
	if theta == 0 {
		theta = 100
	}
	proj, ok := ck.Reader.GetTensorInfo("embed_vision.embedding_projection.weight")
	if !ok || len(proj.Dims) != 2 {
		return nil, fmt.Errorf("embed: embed_vision.embedding_projection.weight missing")
	}
	outDim := intconv.To[int](proj.Dims[0]) // [out, in]
	spec := &vlm.VisionEncoderSpec{
		HiddenDim: vc.HiddenSize, NumLayers: vc.NumLayers, NumHeads: vc.NumHeads, HeadDim: vc.HeadDim,
		IntermediateSize: vc.IntermediateSize, PatchSize: vc.PatchSize, PoolingKernelSize: vc.PoolingKernelSize,
		RMSNormEps: eps, RopeTheta: theta, LLMHiddenDim: outDim,
		PositionEmbeddingSize: vc.PositionEmbeddingSize, MaxSoftTokens: maxSoft,
	}
	enc, err := vlm.NewGemma4VisionEncoder(drv, eng, stream, modelPrefixProvider{inner: ck.Reader}, spec)
	if err != nil {
		return nil, fmt.Errorf("embed: vision tower: %w", err)
	}
	return &gemma2Vision{enc: enc, stream: stream, patchSize: vc.PatchSize, maxSoftTokens: maxSoft,
		poolK: vc.PoolingKernelSize, outDim: spec.LLMHiddenDim}, nil
}

// NumSoftTokens returns how many <|image|> placeholders an h x w image needs.
func (v *gemma2Vision) NumSoftTokens(h, w int) int {
	th, tw := vlm.Gemma4ResizeTarget(h, w, v.patchSize, v.maxSoftTokens, v.poolK)
	return (th / v.patchSize) * (tw / v.patchSize) / (v.poolK * v.poolK)
}

// Encode returns a device buffer [numTokens, outDim] float32 (caller frees with drv.Free).
func (v *gemma2Vision) Encode(img *image.ImageTensor) (backend.DevicePtr, int, error) {
	patches, xs, ys, gh, gw := gemma2Patchify(img, v.patchSize, v.maxSoftTokens, v.poolK)
	ctx := v.enc.GPUContext(v.stream)
	dRaw, n, err := v.enc.EncodeRaw(ctx, patches, xs, ys, gh, gw)
	if err != nil {
		return nil, 0, err
	}
	d, err := v.enc.Project(ctx, dRaw, n)
	if err != nil {
		return nil, 0, err
	}
	return d, n, nil
}

func (v *gemma2Vision) Close() {
	if v != nil && v.enc != nil {
		v.enc.Close()
		v.enc = nil
	}
}

// gemma2Patchify resizes (aspect-preserving, multiples of patch*poolK, antialiased
// bicubic bit-exact with HF's torchvision path), then lays the image out as
// [numPatches, patch*patch*3] row-major patches (pixel-major, channel-minor) in
// [0,1] with per-patch (x, y) grid positions. Only valid patches are produced;
// HF's pad-to-2520 rows carry position -1 and are masked out, so omitting them
// is equivalent (verified against the reference).
func gemma2Patchify(img *image.ImageTensor, patchSize, maxSoftTokens, poolK int) (patches []float32, xs, ys []int32, gridH, gridW int) {
	th, tw := vlm.Gemma4ResizeTarget(img.Height, img.Width, patchSize, maxSoftTokens, poolK)
	r := image.ResizeBicubicTorchU8(img, th, tw)
	gridH, gridW = th/patchSize, tw/patchSize
	C := r.Channels
	pd := patchSize * patchSize * C
	n := gridH * gridW
	patches = make([]float32, n*pd)
	xs, ys = make([]int32, n), make([]int32, n)
	for ph := 0; ph < gridH; ph++ {
		for pw := 0; pw < gridW; pw++ {
			idx := ph*gridW + pw
			xs[idx], ys[idx] = int32(pw), int32(ph)
			for py := 0; py < patchSize; py++ {
				for px := 0; px < patchSize; px++ {
					for c := 0; c < C; c++ {
						patches[idx*pd+(py*patchSize+px)*C+c] = r.Data[c*th*tw+(ph*patchSize+py)*tw+pw*patchSize+px]
					}
				}
			}
		}
	}
	return
}
