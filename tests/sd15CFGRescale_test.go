package tests

// End-to-end cover for the GPU CFG-rescale path.
//
// TestSD15_EndToEnd sets GuidanceRescale(0.0), which makes CFGGuidanceRescaled
// return before the rescale runs — so nothing in the suite exercised
// cfg_rescale_kernel on a real pipeline. This does, at a non-zero rescale, and
// writes the image out (into the test's temporary folder) as a last check
// that the result encodes.

import (
	"context"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

func TestSD15_CFGRescaleProducesImage(t *testing.T) {
	requireE2E(t)
	outPath := filepath.Join(t.TempDir(), "sd15_cfg_rescale.png")

	runner, err := diffusion.NewTextToImageRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer runner.Close()

	runner.SetScheduler("euler")
	runner.SetGuidanceRescale(0.7)

	const steps = 8
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()

	start := time.Now()
	img, err := runner.GenerateImageWithSeed(ctx, "A snowy mountain at sunrise, dramatic lighting",
		512, 512, steps, 7.5, 42)
	require.NoError(t, err)
	require.NotNil(t, img)
	require.NotEmpty(t, img.Data)

	var sum, sumSq float64
	n := float64(len(img.Data))
	for _, v := range img.Data {
		sum += float64(v)
		sumSq += float64(v) * float64(v)
	}
	mean := sum / n
	std := math.Sqrt(sumSq/n - mean*mean)
	t.Logf("generated %dx%d in %v (%d steps, rescale 0.7): mean %.4f stddev %.4f",
		img.Width, img.Height, time.Since(start).Round(time.Millisecond), steps, mean, std)
	require.Greater(t, std, 0.01, "image is flat — the CFG rescale likely destroyed the latent")
	require.False(t, math.IsNaN(mean) || math.IsInf(mean, 0), "image contains NaN/Inf")

	c, hh, ww := img.Channels, img.Height, img.Width
	var diffSum float64
	var diffN int
	for ch := 0; ch < c; ch++ {
		for y := 0; y < hh; y++ {
			row := ch*hh*ww + y*ww
			for x := 0; x+1 < ww; x++ {
				diffSum += math.Abs(float64(img.Data[row+x+1] - img.Data[row+x]))
				diffN++
			}
		}
	}
	meanAbsDiff := diffSum / float64(diffN)
	t.Logf("local smoothness: mean |horizontal delta| %.5f vs stddev %.5f (ratio %.3f)",
		meanAbsDiff, std, meanAbsDiff/std)
	require.Lessf(t, meanAbsDiff, 0.5*std,
		"neighbouring pixels differ as much as the image's own spread (%.4f vs stddev %.4f) — "+
			"this is noise, not an image", meanAbsDiff, std)

	require.NoError(t, img.SavePNG(outPath))
	t.Logf("wrote %s", outPath)
}
