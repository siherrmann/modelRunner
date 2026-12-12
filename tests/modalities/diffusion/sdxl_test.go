// End-to-end SDXL base 1.0 generation on the real diffusers checkpoint. Skips before
// touching the GPU unless enabled and the folder exists:
//
//	CODER_E2E=1   enable
//
// Fixture: stabilityai/stable-diffusion-xl-base-1.0 in the diffusers layout (fp16
// safetensors for unet, vae, text_encoder and text_encoder_2, config.json files,
// tokenizer/ and tokenizer_2/), downloaded to sdxlFolder. Generated images are
// written to outputsDir for inspection.
//
// Run: CODER_E2E=1 go test -count=1 -timeout 580s -run SDXL ./tests/modalities/diffusion/...
package diffusion_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

const (
	sdxlFolder = "../../../.cache/diffusion/sdxl-base-1.0"
	sdxlSize   = 512
	sdxlSteps  = 20
)

// adjacentCorrelation is the Pearson correlation between every pixel and its right
// neighbour over all channels: about 0 for noise, close to 1 for a natural image.
func adjacentCorrelation(img *mediaimage.ImageTensor) float64 {
	var a, b []float64
	for c := 0; c < img.Channels; c++ {
		for y := 0; y < img.Height; y++ {
			for x := 0; x+1 < img.Width; x++ {
				i := (c*img.Height+y)*img.Width + x
				a = append(a, float64(img.Data[i]))
				b = append(b, float64(img.Data[i+1]))
			}
		}
	}
	var ma, mb float64
	for i := range a {
		ma += a[i]
		mb += b[i]
	}
	ma /= float64(len(a))
	mb /= float64(len(b))
	var cov, va, vb float64
	for i := range a {
		cov += (a[i] - ma) * (b[i] - mb)
		va += (a[i] - ma) * (a[i] - ma)
		vb += (b[i] - mb) * (b[i] - mb)
	}
	return cov / math.Sqrt(va*vb)
}

func imageStats(img *mediaimage.ImageTensor) (mean, std float64) {
	for _, v := range img.Data {
		mean += float64(v)
	}
	mean /= float64(len(img.Data))
	for _, v := range img.Data {
		std += (float64(v) - mean) * (float64(v) - mean)
	}
	return mean, math.Sqrt(std / float64(len(img.Data)))
}

func TestSDXLRunner_GenerateSDXL(t *testing.T) {
	requireFiles(t, filepath.Join(sdxlFolder, "model_index.json"))
	require.True(t, diffusion.IsSDXLFolder(sdxlFolder))
	r, err := diffusion.LoadSDXLRunner(sdxlFolder, gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	require.NoError(t, r.ValidateStructure(), "the transformer depth of the checkpoint matches its configuration")
	require.NoError(t, os.MkdirAll(outputsDir, 0o755))

	req := diffusion.SDXLRequest{Prompt: "a photo of a mountain lake at sunrise", ZeroUncond: true,
		Width: sdxlSize, Height: sdxlSize, Steps: sdxlSteps, Guidance: 7.5, Seed: 0}

	t.Run("the text conditioning has no zero padding and a sane scale", func(t *testing.T) {
		dCtx, dPooled, err := r.EncodePrompt(context.Background(), req.Prompt)
		require.NoError(t, err)
		defer r.UNet.FreeBufForTest(dCtx)
		defer r.UNet.FreeBufForTest(dPooled)
		buf := make([]byte, 77*2048*4)
		require.NoError(t, r.Base.Gpuer.Driver.MemcpyD2H(buf, dCtx))
		ctx := core.BytesToFloat32(buf)
		// columns 0..767 are CLIP ViT-L, 768..2047 are OpenCLIP bigG: neither half may be dead
		for _, rng := range [][2]int{{0, 768}, {768, 1280 + 768}} {
			var energy float64
			var nonzeroCols int
			for col := rng[0]; col < rng[1]; col++ {
				var e float64
				for row := 0; row < 77; row++ {
					e += float64(ctx[row*2048+col]) * float64(ctx[row*2048+col])
				}
				energy += e
				if e > 0 {
					nonzeroCols++
				}
			}
			assert.Equal(t, rng[1]-rng[0], nonzeroCols, "columns %d..%d are not zero padding", rng[0], rng[1])
			assert.Greater(t, energy/float64(77*(rng[1]-rng[0])), 1e-3)
		}
		pbuf := make([]byte, 1280*4)
		require.NoError(t, r.Base.Gpuer.Driver.MemcpyD2H(pbuf, dPooled))
		_, pstd := imageStats(&mediaimage.ImageTensor{Data: core.BytesToFloat32(pbuf)})
		assert.Greater(t, pstd, 0.1, "the pooled embedding carries information")
		for _, v := range ctx {
			require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
		}
	})

	first, err := r.GenerateSDXL(context.Background(), req)
	require.NoError(t, err)
	require.NoError(t, first.SavePNG(filepath.Join(outputsDir, "sdxl_e2e_512_seed0.png")))

	t.Run("the image is a coherent picture, not noise or a flat colour", func(t *testing.T) {
		mean, std := imageStats(first)
		assert.Greater(t, mean, 0.1)
		assert.Less(t, mean, 0.9)
		assert.Greater(t, std, 0.1, "not a flat colour")
		assert.Greater(t, adjacentCorrelation(first), 0.9, "neighbouring pixels are strongly correlated")
	})

	t.Run("generation is deterministic", func(t *testing.T) {
		again, err := r.GenerateSDXL(context.Background(), req)
		require.NoError(t, err)
		assert.Equal(t, first.Data, again.Data)
	})

	t.Run("another prompt gives another image", func(t *testing.T) {
		other := req
		other.Prompt = "a red sports car on a city street, photo"
		img, err := r.GenerateSDXL(context.Background(), other)
		require.NoError(t, err)
		require.NoError(t, img.SavePNG(filepath.Join(outputsDir, "sdxl_e2e_512_car.png")))
		assert.Greater(t, meanAbsDiff(first, img), 0.05)
		assert.Greater(t, adjacentCorrelation(img), 0.9)
	})
}
