package tests

import (
	"context"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

// TestSD15_EndToEnd generates one SD 1.5 image and checks that it is not flat and encodes as PNG.
func TestSD15_EndToEnd(t *testing.T) {
	requireE2E(t)
	if testing.Short() {
		t.Skip("Skipping heavy integration test in short mode")
	}
	t2iRunner, err := diffusion.NewTextToImageRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, true)
	require.NoError(t, err, "Failed to initialize SD 1.5 runner")
	defer t2iRunner.Close()

	t2iRunner.SetScheduler("euler")
	t2iRunner.SetGuidanceRescale(0.0)

	const steps = 1
	guidanceScale := float32(7.5)
	seed := int64(42)
	prompt := "A snowy mountain"

	t.Logf("Generating SD 1.5 image (%d steps, Guidance: %.1f, Seed: %d), prompt: %q", steps, guidanceScale, seed, prompt)

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()

	start := time.Now()
	imgTensor, err := t2iRunner.GenerateImageWithSeed(ctx, prompt, 512, 512, steps, guidanceScale, seed)
	require.NoError(t, err, "SD 1.5 generation failed")

	require.NotNil(t, imgTensor, "SD 1.5 generation returned nil image tensor")
	require.NotEmpty(t, imgTensor.Data, "SD 1.5 generation produced empty image tensor")

	var sum, sumSq float64
	n := float64(len(imgTensor.Data))
	for _, v := range imgTensor.Data {
		vf := float64(v)
		sum += vf
		sumSq += vf * vf
	}
	mean := sum / n
	variance := (sumSq / n) - (mean * mean)

	t.Logf("Generated Image statistics: min/max elements count=%d, mean=%.4f, variance=%.6f", len(imgTensor.Data), mean, variance)
	require.GreaterOrEqualf(t, variance, 1e-5, "generated image is flat / blank (variance=%.6f)", variance)

	rgba := t2iRunner.ExportToRGBA(imgTensor)
	outPngPath := filepath.Join(t.TempDir(), "pure_go_snowy_mountain.png")
	f, err := os.Create(outPngPath)
	require.NoError(t, err, "Failed to create PNG file")
	encErr := png.Encode(f, rgba)
	require.NoError(t, f.Close())
	require.NoError(t, encErr, "Failed to encode PNG")
	info, err := os.Stat(outPngPath)
	require.NoError(t, err, "PNG image was not saved")
	require.NotZero(t, info.Size(), "PNG image %s was not successfully saved", outPngPath)

	t.Logf("✅ SD 1.5 End-to-End integration test passed in %v (file size: %d bytes)", time.Since(start), info.Size())
}
