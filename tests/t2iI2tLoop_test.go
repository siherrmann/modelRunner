package tests

import (
	"context"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

const ChessboardPrompt = "A snowy mountain"

// TestTextToImageAndImageToTextLoop generates an image with SD 1.5 and has SmolVLM describe it.
func TestTextToImageAndImageToTextLoop(t *testing.T) {
	requireE2E(t)
	if testing.Short() {
		t.Skip("Skipping heavy integration test in short mode")
	}

	t2iRunner, err := diffusion.NewTextToImageRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, true)
	require.NoError(t, err, "Failed to initialize Text-to-Image runner")
	defer t2iRunner.Close()

	t2iRunner.SetScheduler("euler")
	t2iRunner.SetGuidanceRescale(0.0)

	steps := 1

	ctxT2I, cancelT2I := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancelT2I()

	imgTensor, err := t2iRunner.GenerateImageWithSeed(ctxT2I, ChessboardPrompt, 512, 512, steps, 7.5, 42)
	require.NoError(t, err, "T2I generation failed")

	rgba := t2iRunner.ExportToRGBA(imgTensor)
	outPngPath := filepath.Join(t.TempDir(), "t2i_loop_snowy_mountain.png")
	f, err := os.Create(outPngPath)
	require.NoError(t, err, "Failed to create PNG output file")
	encErr := png.Encode(f, rgba)
	require.NoError(t, f.Close())
	require.NoError(t, encErr, "Failed to encode output PNG image")

	_, errStat := os.Stat(outPngPath)
	require.NoError(t, errStat, "Generated image not found for I2T pass")

	runner, err := vlm.NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: true}, cachedModelPath(t, "SmolVLM-256M-Instruct-Q8_0.gguf"), cachedModelPath(t, "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"))
	require.NoError(t, err, "Failed to load SmolVLM")
	defer runner.Close()

	vlmPrompt := "<user>\n<image>\nDescribe the primary object and geometric structures in this picture.<end_of_utterance>\n<assistant>\n"
	ctxI2T, cancelI2T := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancelI2T()

	outText, err := runner.CreateCompletion(ctxI2T, outPngPath, vlmPrompt, 256, nil, nil)
	require.NoError(t, err, "I2T Vision analysis failed")

	outTextStr := outText

	lowerText := strings.ToLower(outTextStr)
	hasFeatures := len(strings.TrimSpace(lowerText)) > 5
	require.True(t, hasFeatures, "I2T vision analysis did not return a valid description. Generated description: %q", outTextStr)
	t.Logf("✅ Assertion Passed: I2T model generated output from baseline image!")
}
