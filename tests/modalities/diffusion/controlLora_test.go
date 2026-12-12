// End-to-end ControlNet and LoRA checks on the real SD 1.5 checkpoint. Skips
// before touching the GPU unless enabled and the files exist:
//
//	CODER_E2E=1   enable
//
// Fixtures (downloaded once, see the paths below): the canny ControlNet
// lllyasviel/control_v11p_sd15_canny and the LCM LoRA
// latent-consistency/lcm-lora-sdv1-5. Generated images are written to
// ../../../.cache/diffusion/outputs for inspection.
//
// Run: CODER_E2E=1 go test -count=1 -timeout 900s ./tests/modalities/diffusion/...
package diffusion_test

import (
	"context"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

const (
	sd15Model    = "../../../.cache/v1-5-pruned_Q8_0.gguf"
	controlNet   = "../../../.cache/diffusion/control_v11p_sd15_canny"
	lcmLoRA      = "../../../.cache/diffusion/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors"
	outputsDir   = "../../../.cache/diffusion/outputs"
	testPrompt   = "a photo of a mountain lake"
	testSize     = 256
	testSeed     = int64(0)
	baselineStep = 10
)

func requireFiles(t *testing.T, paths ...string) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run the real-model e2e test")
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("missing fixture %s: %v", p, err)
		}
	}
}

func newRunner(t *testing.T) *diffusion.TextToImageRunner {
	t.Helper()
	r, err := diffusion.NewTextToImageRunnerWithModel(sd15Model, gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

func generate(t *testing.T, r *diffusion.TextToImageRunner, steps int, cfg float32, hint *mediaimage.ImageTensor, name string) *mediaimage.ImageTensor {
	t.Helper()
	img, err := r.GenerateImageWithControlAndSeed(context.Background(), testPrompt, testSize, testSize, steps, cfg, hint, testSeed)
	require.NoError(t, err)
	require.NotNil(t, img)
	require.NoError(t, os.MkdirAll(outputsDir, 0o755))
	require.NoError(t, img.SavePNG(filepath.Join(outputsDir, name+".png")))
	return img
}

// meanAbsDiff is the mean absolute difference of two equally sized images.
func meanAbsDiff(a, b *mediaimage.ImageTensor) float64 {
	var s float64
	for i := range a.Data {
		s += math.Abs(float64(a.Data[i] - b.Data[i]))
	}
	return s / float64(len(a.Data))
}

// edgeMap draws a white rectangle and circle outline on black, the kind of
// edge image a canny detector yields, and writes it as a PNG.
func edgeMap(t *testing.T, path string) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, testSize, testSize))
	for y := 0; y < testSize; y++ {
		for x := 0; x < testSize; x++ {
			img.Set(x, y, color.RGBA{0, 0, 0, 255})
		}
	}
	white := color.RGBA{255, 255, 255, 255}
	for i := 56; i <= 200; i++ {
		for k := 0; k < 3; k++ {
			img.Set(i, 56+k, white)
			img.Set(i, 200-k, white)
			img.Set(56+k, i, white)
			img.Set(200-k, i, white)
		}
	}
	for a := 0.0; a < 2*math.Pi; a += 0.002 {
		for r := 38.0; r < 41; r++ {
			img.Set(128+int(r*math.Cos(a)), 128+int(r*math.Sin(a)), white)
		}
	}
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, png.Encode(f, img))
	require.NoError(t, f.Close())
}

// edgeCorrelation is the Pearson correlation between the brightness gradient
// magnitude of img and the (box-blurred, to tolerate small offsets) edge map.
func edgeCorrelation(img, edges *mediaimage.ImageTensor) float64 {
	n := testSize
	lum := make([]float64, n*n)
	for i := range lum {
		lum[i] = 0.299*float64(img.Data[i]) + 0.587*float64(img.Data[n*n+i]) + 0.114*float64(img.Data[2*n*n+i])
	}
	grad := make([]float64, n*n)
	blur := make([]float64, n*n)
	const radius = 3
	for y := 1; y < n-1; y++ {
		for x := 1; x < n-1; x++ {
			gx := lum[y*n+x+1] - lum[y*n+x-1]
			gy := lum[(y+1)*n+x] - lum[(y-1)*n+x]
			grad[y*n+x] = math.Hypot(gx, gy)
		}
	}
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			var s, c float64
			for dy := -radius; dy <= radius; dy++ {
				for dx := -radius; dx <= radius; dx++ {
					yy, xx := y+dy, x+dx
					if yy < 0 || yy >= n || xx < 0 || xx >= n {
						continue
					}
					s += float64(edges.Data[yy*n+xx])
					c++
				}
			}
			blur[y*n+x] = s / c
		}
	}
	var ma, mb float64
	for i := range grad {
		ma += grad[i]
		mb += blur[i]
	}
	ma /= float64(len(grad))
	mb /= float64(len(blur))
	var cov, va, vb float64
	for i := range grad {
		cov += (grad[i] - ma) * (blur[i] - mb)
		va += (grad[i] - ma) * (grad[i] - ma)
		vb += (blur[i] - mb) * (blur[i] - mb)
	}
	return cov / math.Sqrt(va*vb)
}

func TestTextToImageRunner_LoadLoRA(t *testing.T) {
	requireFiles(t, sd15Model, lcmLoRA)
	r := newRunner(t)

	// Everything below shares one runner: the adapter is merged into its weights
	// and must come out again bit for bit.
	baseline := generate(t, r, baselineStep, 7.5, nil, "sd15_baseline")
	baselineAgain := generate(t, r, baselineStep, 7.5, nil, "sd15_baseline_again")
	lcmBaseline := generate(t, r, 6, 1.0, nil, "sd15_baseline_6steps_cfg1")

	t.Run("the baseline is deterministic", func(t *testing.T) {
		assert.Equal(t, baseline.Data, baselineAgain.Data)
	})

	t.Run("scale 0 reproduces the baseline exactly", func(t *testing.T) {
		require.NoError(t, r.SetAdapter(lcmLoRA, 1))
		require.NoError(t, r.SetLoRAScale(0))
		img := generate(t, r, baselineStep, 7.5, nil, "sd15_lora_scale0")
		assert.Equal(t, baseline.Data, img.Data)
	})

	t.Run("merged weights equal W + alpha/rank x up x down", func(t *testing.T) {
		require.NoError(t, r.SetLoRAScale(1))
		reader, err := safetensors.ParseFile(lcmLoRA)
		require.NoError(t, err)
		defer reader.Close()

		for _, tc := range []struct{ module, weight string }{
			{"lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q", "input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight"},
			{"lora_unet_down_blocks_0_resnets_0_conv1", "input_blocks.1.0.in_layers.2.weight"},
			{"lora_unet_up_blocks_1_attentions_2_transformer_blocks_0_attn2_to_k", "output_blocks.5.1.transformer_blocks.0.attn2.to_k.weight"},
		} {
			down, err := reader.GetTensorFloat32(tc.module + ".lora_down.weight")
			require.NoError(t, err, tc.module)
			up, err := reader.GetTensorFloat32(tc.module + ".lora_up.weight")
			require.NoError(t, err, tc.module)
			alpha, err := reader.GetTensorFloat32(tc.module + ".alpha")
			require.NoError(t, err, tc.module)
			orig, err := r.UNet.Weights.GetTensor(tc.weight)
			require.NoError(t, err, tc.weight)

			rank := len(down) * len(up) / len(orig)
			rank = int(math.Round(math.Sqrt(float64(rank))))
			dimIn, dimOut := len(down)/rank, len(up)/rank
			require.Equal(t, len(orig), dimIn*dimOut, tc.weight)
			scale := float64(alpha[0]) / float64(rank)

			buf := make([]byte, len(orig)*4)
			require.NoError(t, r.UNet.Driver.MemcpyD2H(buf, r.UNet.Weights.GetGPUWeight(tc.weight)))
			got := core.BytesToFloat32(buf)
			var maxDiff, maxDelta float64
			for o := 0; o < dimOut; o++ {
				for i := 0; i < dimIn; i++ {
					var s float64
					for k := 0; k < rank; k++ {
						s += float64(up[o*rank+k]) * float64(down[k*dimIn+i])
					}
					want := float64(orig[o*dimIn+i]) + scale*s
					maxDiff = math.Max(maxDiff, math.Abs(want-float64(got[o*dimIn+i])))
					maxDelta = math.Max(maxDelta, math.Abs(scale*s))
				}
			}
			t.Logf("%s: rank %d, scale %.3f, max |delta| %.5f, max |merged - float64 reference| %.2e", tc.weight, rank, scale, maxDelta, maxDiff)
			assert.Greater(t, maxDelta, 1e-4, "the adapter must actually change %s", tc.weight)
			assert.Less(t, maxDiff, 1e-5, tc.weight)
		}
	})

	t.Run("scale 1 changes the output, with the low-step low-guidance LCM settings too", func(t *testing.T) {
		img := generate(t, r, baselineStep, 7.5, nil, "sd15_lora_scale1")
		d := meanAbsDiff(baseline, img)
		t.Logf("mean |baseline - lora| at %d steps, cfg 7.5: %.4f", baselineStep, d)
		assert.Greater(t, d, 0.01)

		lcm := generate(t, r, 6, 1.0, nil, "sd15_lora_scale1_6steps_cfg1")
		d = meanAbsDiff(lcmBaseline, lcm)
		t.Logf("mean |baseline - lora| at 6 steps, cfg 1.0: %.4f", d)
		assert.Greater(t, d, 0.01)

		again := generate(t, r, 6, 1.0, nil, "sd15_lora_scale1_6steps_cfg1_again")
		assert.Equal(t, lcm.Data, again.Data, "the adapted model is deterministic too")
	})

	t.Run("unloading restores the original model bit for bit", func(t *testing.T) {
		require.NoError(t, r.UnloadLoRA())
		img := generate(t, r, baselineStep, 7.5, nil, "sd15_lora_unloaded")
		assert.Equal(t, baseline.Data, img.Data)
	})
}

func TestTextToImageRunner_LoadControlNet(t *testing.T) {
	requireFiles(t, sd15Model, filepath.Join(controlNet, "diffusion_pytorch_model.safetensors"))
	r := newRunner(t)

	edgePath := filepath.Join(outputsDir, "control_edges.png")
	edgeMap(t, edgePath)
	hint, err := mediaimage.LoadImage(edgePath)
	require.NoError(t, err)

	baseline := generate(t, r, baselineStep, 7.5, nil, "sd15_baseline_control_run")
	require.NoError(t, r.LoadControlNet(controlNet, 1))

	t.Run("scale 0 reproduces the baseline exactly", func(t *testing.T) {
		r.ControlNet.Scale = 0
		img := generate(t, r, baselineStep, 7.5, hint, "sd15_control_scale0")
		assert.Equal(t, baseline.Data, img.Data)
		r.ControlNet.Scale = 1
	})

	t.Run("scale 1 follows the edges and is deterministic", func(t *testing.T) {
		img := generate(t, r, baselineStep, 7.5, hint, "sd15_control_scale1")
		again := generate(t, r, baselineStep, 7.5, hint, "sd15_control_scale1_again")
		assert.Equal(t, img.Data, again.Data)

		d := meanAbsDiff(baseline, img)
		cBase, cCtrl := edgeCorrelation(baseline, hint), edgeCorrelation(img, hint)
		t.Logf("mean |baseline - controlled|: %.4f; edge/gradient correlation: baseline %.4f, controlled %.4f", d, cBase, cCtrl)
		assert.Greater(t, d, 0.02)
		assert.Greater(t, cCtrl, cBase+0.05, "the controlled image must be more aligned with the edge map")
		assert.Greater(t, cCtrl, 0.1)
	})

	t.Run("a per-generation scale override takes effect", func(t *testing.T) {
		half := float32(0.5)
		r.ControlScale = &half
		defer func() { r.ControlScale = nil }()
		img := generate(t, r, baselineStep, 7.5, hint, "sd15_control_scale05")
		assert.NotEqual(t, baseline.Data, img.Data)
		cHalf := edgeCorrelation(img, hint)
		t.Logf("edge/gradient correlation at scale 0.5: %.4f", cHalf)
	})
}
