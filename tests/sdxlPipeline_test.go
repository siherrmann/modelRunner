package tests

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
)

// TestSDXL_EndToEnd runs the whole SDXL pipeline at 1024x1024 on the GPU: both text encoders, 10 Euler steps of
// classifier-free guidance (20 U-Net predictions over a 128x128 latent, ~2600 ICB commands each) and the VAE decode
// to the full image. It is built with no checkpoint (a nil reader), so every weight resolves to nil, the U-Net takes
// its default block layout and the compiled graphs bind the shared zero block: what it checks is that the full-size
// GPU programs run to the end (a dispatch that holds the GPU too long is aborted by macOS with
// kIOGPUCommandBufferCallbackErrorImpactingInteractivity) and produce the image those weights imply (uniform
// mid-gray), not image quality; the real checkpoint is tests/modalities/diffusion/sdxl_test.go.
func TestSDXL_EndToEnd(t *testing.T) {
	requireE2E(t)

	runner, err := diffusion.NewSDXLRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false, nil)
	require.NoError(t, err)
	defer func() { require.NoError(t, runner.Close()) }()

	// Measured on an M2 Pro: 105 s (20 predictions at ~5.1 s of GPU time each, the decode ~1.2 s). The budget leaves
	// room for the thermal throttling of a sustained run, which costs this machine up to ~40%.
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()

	t.Run("encodes the prompt with both text encoders", func(t *testing.T) {
		dCtx, err := runner.EncodeDualPrompt(ctx, "A cinematic portrait of an astronaut on Mars")
		require.NoError(t, err)
		require.NotNil(t, dCtx)
		runner.UNet.FreeBufForTest(dCtx)
	})

	t.Run("generates a 1024x1024 image in 10 guided steps", func(t *testing.T) {
		start := time.Now()
		img, err := runner.GenerateImageSDXL(ctx, "A cinematic portrait of an astronaut on Mars", 1024, 1024, 10, 7.5)
		require.NoError(t, err)
		require.NotNil(t, img)
		t.Logf("generated in %v", time.Since(start))

		assert.Equal(t, 3, img.Channels)
		assert.Equal(t, 1024, img.Width)
		assert.Equal(t, 1024, img.Height)
		require.Len(t, img.Data, 3*1024*1024)
		// Zero weights decode every latent to 0, which the decoder's output mapping (x + 1) / 2 turns into mid-gray;
		// a dispatch that was aborted or read stale memory leaves something else.
		for i, v := range img.Data {
			require.Equalf(t, float32(0.5), v, "pixel %d", i)
		}
	})
}
