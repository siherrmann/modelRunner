package diffusion

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gengine "github.com/siherrmann/gpuer/core/engine"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/pipeline"
)

func newTestPipeline(t *testing.T) *Pipeline {
	t.Helper()
	bmr := newCPUBase(t)
	pipe := &Pipeline{
		TextEncoder: NewCLIPTextEncoder(bmr, nil),
		UNet:        NewUNetDenoisingRunner(bmr, nil),
		VAE:         NewVAEConvDecoder(bmr, nil),
		Scheduler:   gengine.NewEulerDiscreteScheduler(1000, 0.00085, 0.012),
		Weights:     core.NewWeightManager(bmr, nil, nil),
	}
	t.Cleanup(func() { _ = pipe.Close() })
	return pipe
}

func TestPipeline_TextToImage(t *testing.T) {
	pipe := newTestPipeline(t)

	t.Run("a tiny generation honours the requested size", func(t *testing.T) {
		opts := GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 42}
		img, err := pipe.TextToImage(context.Background(), "test prompt", opts)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Width)
		assert.Equal(t, 64, img.Height)
		assert.Equal(t, 3, img.Channels)
	})

	t.Run("the same seed reproduces the same image", func(t *testing.T) {
		opts := GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 7}
		a, err := pipe.TextToImage(context.Background(), "same", opts)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := pipe.TextToImage(context.Background(), "same", opts)
		require.NoError(t, err)
		assert.Equal(t, a.Data, b.Data)
	})

	t.Run("a cancelled context is surfaced as an error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		opts := GenerationOptions{Width: 64, Height: 64, Steps: 2, GuidanceScale: 7.5, Seed: 1}
		_, err := pipe.TextToImage(ctx, "cancelled", opts)
		skipIfNoCompiledPath(t, err)
		assert.Error(t, err)
	})

	t.Run("a control hint is accepted", func(t *testing.T) {
		hint := image.NewImageTensor(3, 8, 8)
		opts := GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 1, ControlHint: hint}
		img, err := pipe.TextToImage(context.Background(), "hinted", opts)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotNil(t, img)
	})

	t.Run("a ControlNet with a zero per-generation scale is not run", func(t *testing.T) {
		p := *pipe
		p.ControlNet = NewControlNetRunner(p.UNet.Base, nil)
		zero := float32(0)
		opts := GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 1, ControlHint: image.NewImageTensor(3, 8, 8), ControlScale: &zero}
		img, err := p.TextToImage(context.Background(), "off", opts)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotNil(t, img)
	})

	t.Run("an active ControlNet without a control image is an error", func(t *testing.T) {
		p := *pipe
		p.ControlNet = NewControlNetRunner(p.UNet.Base, nil)
		_, err := p.TextToImage(context.Background(), "x", GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 1})
		skipIfNoCompiledPath(t, err)
		assert.ErrorContains(t, err, "no control image")
	})
}

func TestPipeline_NewSession(t *testing.T) {
	pipe := &Pipeline{}

	t.Run("defaults are SD-style 512x512, 20 steps, scale 7.5", func(t *testing.T) {
		sess, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		ds, ok := sess.(*DiffusionSession)
		require.True(t, ok)
		defer ds.Close()
		assert.Same(t, pipe, ds.pipe)
		assert.Equal(t, 512, ds.opts.Width)
		assert.Equal(t, 512, ds.opts.Height)
		assert.Equal(t, 20, ds.opts.Steps)
		assert.Equal(t, float32(7.5), ds.opts.GuidanceScale)
	})

	t.Run("options override the defaults", func(t *testing.T) {
		sess, err := pipe.NewSession(context.Background(),
			pipeline.WithDimensions(256, 128), pipeline.WithSteps(5), pipeline.WithSeed(9))
		require.NoError(t, err)
		ds := sess.(*DiffusionSession)
		defer ds.Close()
		assert.Equal(t, 256, ds.opts.Width)
		assert.Equal(t, 128, ds.opts.Height)
		assert.Equal(t, 5, ds.opts.Steps)
		assert.Equal(t, int64(9), ds.opts.Seed)
	})

	t.Run("the session context is derived from the parent", func(t *testing.T) {
		parent, cancel := context.WithCancel(context.Background())
		sess, err := pipe.NewSession(parent)
		require.NoError(t, err)
		ds := sess.(*DiffusionSession)
		defer ds.Close()
		require.NoError(t, ds.ctx.Err())
		cancel()
		assert.Error(t, ds.ctx.Err())
	})
}

func TestPipeline_Close(t *testing.T) {
	t.Run("an empty pipeline closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&Pipeline{}).Close())
	})

	t.Run("a pipeline with a UNet closes its base runner", func(t *testing.T) {
		bmr := newCPUBase(t)
		pipe := &Pipeline{
			UNet:    NewUNetDenoisingRunner(bmr, nil),
			Weights: core.NewWeightManager(bmr, nil, nil),
		}
		assert.NoError(t, pipe.Close())
	})

	t.Run("an attached ControlNet is closed", func(t *testing.T) {
		bmr := newCPUBase(t)
		path := filepath.Join(t.TempDir(), "diffusion_pytorch_model.safetensors")
		writeSafetensorsF32(t, path, tinyControlNetTensors())
		cn, err := LoadControlNet(bmr, path)
		require.NoError(t, err)
		pipe := &Pipeline{UNet: NewUNetDenoisingRunner(bmr, nil), ControlNet: cn}
		assert.NoError(t, pipe.Close())
		assert.NoError(t, os.Remove(path), "the checkpoint file is unmapped")
	})

	t.Run("a UNet without a base is skipped", func(t *testing.T) {
		pipe := &Pipeline{UNet: &UNetDenoisingRunner{}}
		assert.NoError(t, pipe.Close())
	})
}

func TestPipeline_ApplyLoRA(t *testing.T) {
	newPipe := func(t *testing.T) (*Pipeline, map[string][]float32) {
		t.Helper()
		unet, clip, w := loraTestModel(t)
		return &Pipeline{UNet: unet, TextEncoder: clip}, w
	}
	down, up := seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)

	t.Run("the adapter is merged and replaced by the next one", func(t *testing.T) {
		pipe, w := newPipe(t)
		require.NoError(t, pipe.ApplyLoRA(writeTestLoRA(t, down, up), 1))
		require.NotNil(t, pipe.LoRA)
		assert.True(t, pipe.LoRA.Applied())

		down2, up2 := seq(12, -0.3, 0.07), seq(8, 0.2, 0.11)
		require.NoError(t, pipe.ApplyLoRA(writeTestLoRA(t, down2, up2), 0.5))
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], down2, up2, 2, 6, 4, 0.5),
			devRead(t, pipe.UNet.Driver, pipe.UNet.Weights.GetGPUWeight(loraTestLinear), 24), "second adapter at scale 0.5")
	})

	t.Run("a pipeline without a UNet and a bad file are errors", func(t *testing.T) {
		assert.ErrorContains(t, (&Pipeline{}).ApplyLoRA("x", 1), "no UNet")
		pipe, _ := newPipe(t)
		assert.Error(t, pipe.ApplyLoRA(filepath.Join(t.TempDir(), "absent.safetensors"), 1))
		assert.Nil(t, pipe.LoRA)
	})
}

func TestPipeline_RemoveLoRA(t *testing.T) {
	t.Run("without an adapter it is a no-op", func(t *testing.T) {
		assert.NoError(t, (&Pipeline{}).RemoveLoRA())
	})

	t.Run("the original weights come back exactly", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		pipe := &Pipeline{UNet: unet, TextEncoder: clip}
		require.NoError(t, pipe.ApplyLoRA(writeTestLoRA(t, seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)), 1))
		require.NoError(t, pipe.RemoveLoRA())
		assert.Nil(t, pipe.LoRA)
		assert.Equal(t, w[loraTestLinear], devRead(t, unet.Driver, unet.Weights.GetGPUWeight(loraTestLinear), 24))
	})
}
