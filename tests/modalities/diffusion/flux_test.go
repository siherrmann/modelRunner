// End-to-end FLUX.1-schnell generation on the real checkpoint. Skips before touching
// the GPU unless enabled and the folder exists:
//
//	CODER_E2E=1   enable
//
// Fixture (fluxFolder): black-forest-labs/FLUX.1-schnell in the diffusers layout
// without the big safetensors (model_index.json, scheduler/, transformer/config.json,
// vae/, text_encoder/ (CLIP-L), tokenizer/, tokenizer_2/spiece.model) plus the two
// quantised GGUF files in gguf/: city96/FLUX.1-schnell-gguf flux1-schnell-Q4_0.gguf
// and city96/t5-v1_1-xxl-encoder-gguf t5-v1_1-xxl-encoder-Q4_K_M.gguf. Generated
// images are written to outputsDir for inspection.
//
// Run: CODER_E2E=1 go test -count=1 -timeout 900s -run FLUX ./tests/modalities/diffusion/...
package diffusion_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

const (
	fluxFolder = "../../../.cache/diffusion/flux1-schnell"
	fluxPrompt = "a photo of a mountain lake at sunrise"
)

// readFloats copies n floats of a device buffer to the host.
func readFloats(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, drv.MemcpyD2H(buf, p))
	return core.BytesToFloat32(buf)
}

func TestFLUXRunner_Generate(t *testing.T) {
	requireFiles(t, filepath.Join(fluxFolder, "model_index.json"))
	require.True(t, diffusion.IsFluxFolder(fluxFolder))
	r, err := diffusion.LoadFLUXRunner(fluxFolder, gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	require.NoError(t, os.MkdirAll(outputsDir, 0o755))

	req := diffusion.FLUXRequest{Prompt: fluxPrompt, Width: 512, Height: 512, Steps: 4, Seed: 0}

	t.Run("the text conditioning is finite and carries information", func(t *testing.T) {
		dT5, dPooled, err := r.EncodeConditioning(context.Background(), req.Prompt)
		require.NoError(t, err)
		drv := r.Base.Gpuer.Driver
		defer drv.Free(dT5)
		defer drv.Free(dPooled)
		txtN, joint := r.Config.TextLen, r.Config.Spec.JointDim
		emb := readFloats(t, drv, dT5, txtN*joint)
		pooled := readFloats(t, drv, dPooled, r.Config.Spec.PooledDim)
		for _, vals := range [][]float32{emb, pooled} {
			for _, v := range vals {
				require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
			}
		}
		_, embStd := stats(emb)
		_, pooledStd := stats(pooled)
		t.Logf("T5 embedding std %.4f, pooled CLIP std %.4f", embStd, pooledStd)
		assert.Greater(t, embStd, 0.01, "the T5 embedding carries information")
		assert.Greater(t, pooledStd, 0.1, "the pooled embedding carries information")
	})

	start := time.Now()
	first, err := r.Generate(context.Background(), req)
	require.NoError(t, err)
	t.Logf("512x512, 4 steps: %v", time.Since(start))
	require.NoError(t, first.SavePNG(filepath.Join(outputsDir, "flux_512_s0_4.png")))

	t.Run("the image is a coherent picture, not noise or a flat colour", func(t *testing.T) {
		mean, std := imageStats(first)
		assert.Greater(t, mean, 0.1)
		assert.Less(t, mean, 0.9)
		assert.Greater(t, std, 0.1, "not a flat colour")
		assert.Greater(t, adjacentCorrelation(first), 0.9, "neighbouring pixels are strongly correlated")
	})

	t.Run("generation is deterministic", func(t *testing.T) {
		again, err := r.Generate(context.Background(), req)
		require.NoError(t, err)
		require.NoError(t, again.SavePNG(filepath.Join(outputsDir, "flux_512_s0_4_b.png")))
		assert.Equal(t, first.Data, again.Data)
	})

	t.Run("another prompt gives another image", func(t *testing.T) {
		other := req
		other.Prompt = "a red sports car on a city street, photo"
		img, err := r.Generate(context.Background(), other)
		require.NoError(t, err)
		require.NoError(t, img.SavePNG(filepath.Join(outputsDir, "flux_512_car.png")))
		assert.Greater(t, meanAbsDiff(first, img), 0.05)
		assert.Greater(t, adjacentCorrelation(img), 0.9)
	})

	t.Run("a 1024x1024 image fits on the device", func(t *testing.T) {
		big := req
		big.Width, big.Height = 1024, 1024
		start := time.Now()
		img, err := r.Generate(context.Background(), big)
		require.NoError(t, err)
		t.Logf("1024x1024, 4 steps: %v", time.Since(start))
		require.NoError(t, img.SavePNG(filepath.Join(outputsDir, "flux_1024_s0_4.png")))
		assert.Greater(t, adjacentCorrelation(img), 0.9)
	})

	t.Run("a size that is not a multiple of 16 is rejected", func(t *testing.T) {
		bad := req
		bad.Width = 500
		_, err := r.Generate(context.Background(), bad)
		assert.ErrorContains(t, err, "multiple of 16")
	})
}

// stats returns the mean and standard deviation of vals.
func stats(vals []float32) (mean, std float64) {
	for _, v := range vals {
		mean += float64(v)
	}
	mean /= float64(len(vals))
	for _, v := range vals {
		std += (float64(v) - mean) * (float64(v) - mean)
	}
	return mean, math.Sqrt(std / float64(len(vals)))
}
