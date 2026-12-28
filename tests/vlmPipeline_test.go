package tests

import (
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

	start := time.Now()
	runner := sensing(t, cachedModelPath(t, "SmolVLM-256M-Instruct-Q8_0.gguf"), cachedModelPath(t, "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"), llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: true})
	outStr, _ := ask(t, runner, testImgPath, "", "Describe the primary object in this picture.", 64)
	require.NotEmpty(t, outStr, "SmolVLM produced empty text output")

	t.Logf("✅ SmolVLM End-to-End integration test passed in %v", time.Since(start))
}
