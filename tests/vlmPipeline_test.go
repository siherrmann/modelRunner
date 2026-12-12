package tests

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// TODO: add comment
func TestSmolVLM_EndToEnd(t *testing.T) {
	requireE2E(t)
	if testing.Short() {
		t.Skip("Skipping heavy integration test in short mode")
	}
	fmt.Println("=================================================================")
	fmt.Println("👁️ Running SmolVLM Vision-Language Pipeline Integration Test")
	fmt.Println("=================================================================")

	testImgPath := "test_vlm_input.png"
	img := image.NewRGBA(image.Rect(0, 0, 224, 224))
	for y := 0; y < 224; y++ {
		for x := 0; x < 224; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	f, err := os.Create(testImgPath)
	require.NoError(t, err, "Failed to create test image")
	_ = png.Encode(f, img)
	f.Close()
	defer os.Remove(testImgPath)

	runner, err := vlm.NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: true}, cachedModelPath(t, "SmolVLM-256M-Instruct-Q8_0.gguf"), cachedModelPath(t, "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"))
	require.NoError(t, err, "Failed to load SmolVLM")
	defer runner.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	start := time.Now()

	vlmPrompt := "<user>\n<image>\nDescribe the primary object in this picture.<end_of_utterance>\n<assistant>\n"
	outText, errRun := runner.CreateCompletion(ctx, testImgPath, vlmPrompt, 64, nil, nil)
	require.NoError(t, errRun, "SmolVLM execution pass failed")

	outStr := outText
	t.Logf("SmolVLM generated text response: %q", outStr)
	require.NotEmpty(t, outStr, "SmolVLM produced empty text output")

	t.Logf("✅ SmolVLM End-to-End integration test passed in %v", time.Since(start))
}
