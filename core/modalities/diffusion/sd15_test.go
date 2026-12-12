package diffusion

import (
	"context"
	"encoding/binary"
	"image"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

func newTestT2I(t *testing.T) *TextToImageRunner {
	t.Helper()
	runner, err := NewTextToImageRunnerWithModel("", gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	require.NotNil(t, runner)
	t.Cleanup(func() { _ = runner.Close() })
	return runner
}

// writeTinySafetensors writes a valid safetensors file with a single F32 tensor.
func writeTinySafetensors(t *testing.T, path string) {
	t.Helper()
	hdr := []byte(`{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`)
	buf := make([]byte, 8, 8+len(hdr)+8)
	binary.LittleEndian.PutUint64(buf, uint64(len(hdr)))
	buf = append(buf, hdr...)
	buf = append(buf, core.Float32ToBytes([]float32{1, 2})...)
	require.NoError(t, os.WriteFile(path, buf, 0o600))
}

func TestNewTextToImageRunner(t *testing.T) {
	t.Run("without a model on disk the runner has no weights", func(t *testing.T) {
		t.Chdir(t.TempDir())
		runner, err := NewTextToImageRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer runner.Close()
		assert.Nil(t, runner.GGUFReader)
		assert.Nil(t, runner.Provider)
	})

	t.Run("a model in a known cache location is picked up", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.MkdirAll(filepath.Join(dir, ".cache"), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(dir, ".cache", "v1-5-pruned_Q8_0.gguf"),
			buildTinyGGUF(t, map[string][]float32{"w": {1, 2}}), 0o600))
		t.Chdir(dir)

		runner, err := NewTextToImageRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer runner.Close()
		releaseModelFiles(t, runner)
		assert.NotNil(t, runner.GGUFReader)
		assert.NotNil(t, runner.Provider)
	})

	t.Run("an unknown platform is an error", func(t *testing.T) {
		t.Chdir(t.TempDir())
		runner, err := NewTextToImageRunner(gpuer.Platform(999), core.OFFLOAD_RAM, false)
		assert.Error(t, err)
		assert.Nil(t, runner)
	})
}

func TestNewTextToImagePipeline(t *testing.T) {
	t.Chdir(t.TempDir())
	pipe, err := NewTextToImagePipeline(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	require.NotNil(t, pipe)
	defer pipe.Close()
	assert.NotNil(t, pipe.UNet)
	assert.NotNil(t, pipe.VAE)
	assert.NotNil(t, pipe.CLIP)
}

func TestNewTextToImagePipelineWithModel(t *testing.T) {
	t.Run("an empty path builds a weightless runner", func(t *testing.T) {
		pipe, err := NewTextToImagePipelineWithModel("", gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.Nil(t, pipe.Provider)
	})

	t.Run("a GGUF path is loaded", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(path, buildTinyGGUF(t, map[string][]float32{"w": {1}}), 0o600))
		pipe, err := NewTextToImagePipelineWithModel(path, gpuer.PLATFORM_CPU)
		require.NoError(t, err)
		defer pipe.Close()
		releaseModelFiles(t, pipe)
		assert.NotNil(t, pipe.GGUFReader)
	})
}

func TestNewTextToImageRunnerWithModel(t *testing.T) {
	newRunner := func(t *testing.T, path string, verbose bool) *TextToImageRunner {
		t.Helper()
		r, err := NewTextToImageRunnerWithModel(path, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, verbose)
		require.NoError(t, err)
		require.NotNil(t, r)
		t.Cleanup(func() { _ = r.Close() })
		releaseModelFiles(t, r)
		return r
	}

	t.Run("defaults: Euler scheduler, no guidance rescale, components wired", func(t *testing.T) {
		r := newRunner(t, "", false)
		sched, ok := r.Scheduler.(*NoiseScheduler)
		require.True(t, ok)
		assert.Equal(t, SchedulerType(SCHEDULER_EULER), sched.Type)
		assert.Equal(t, float32(0), r.GuidanceRescale)
		assert.NotNil(t, r.VAE)
		assert.NotNil(t, r.CLIP)
		assert.NotNil(t, r.UNet)
		assert.Nil(t, r.Provider)
	})

	t.Run("the CLIP encoder knows the checkpoint so the vocabulary is searched next to it", func(t *testing.T) {
		r := newRunner(t, filepath.Join("some", "dir", "model.gguf"), false)
		assert.Equal(t, filepath.Join("some", "dir", "model.gguf"), r.CLIP.ModelPath)
	})

	t.Run("the components share the UNet stream", func(t *testing.T) {
		r := newRunner(t, "", false)
		if r.UNet.Stream == nil {
			t.Skip("the CPU backend exposes no stream")
		}
		assert.Equal(t, r.UNet.Stream, r.CLIP.Stream)
		assert.Equal(t, r.UNet.Stream, r.VAE.Stream)
	})

	t.Run("a GGUF file is parsed into reader and provider", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(path, buildTinyGGUF(t, map[string][]float32{"w": {1, 2}}), 0o600))
		r := newRunner(t, path, true)
		assert.NotNil(t, r.GGUFReader)
		assert.NotNil(t, r.Provider)
		assert.NotNil(t, r.UNet.Resolver)
	})

	t.Run("a safetensors file becomes the provider but not the GGUF reader", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "m.safetensors")
		writeTinySafetensors(t, path)
		r := newRunner(t, path, true)
		assert.Nil(t, r.GGUFReader)
		assert.NotNil(t, r.Provider)
	})

	t.Run("a directory of safetensors shards becomes the provider", func(t *testing.T) {
		dir := t.TempDir()
		writeTinySafetensors(t, filepath.Join(dir, "model.safetensors"))
		r := newRunner(t, dir, true)
		assert.Nil(t, r.GGUFReader)
		assert.NotNil(t, r.Provider)
	})

	t.Run("unreadable models leave the runner weightless instead of failing", func(t *testing.T) {
		for _, p := range []string{"missing.safetensors", "missing.json", "missing.gguf", t.TempDir()} {
			r := newRunner(t, p, true)
			assert.Nil(t, r.Provider, p)
			assert.Nil(t, r.GGUFReader, p)
		}
	})

	t.Run("an unknown platform is an error", func(t *testing.T) {
		r, err := NewTextToImageRunnerWithModel("", gpuer.Platform(999), core.OFFLOAD_RAM, false)
		assert.Error(t, err)
		assert.Nil(t, r)
	})
}

func TestTextToImageRunner_SetVocabularyFiles(t *testing.T) {
	t.Run("forwards to the CLIP encoder", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles("vocab.json", "merges.txt")
		assert.Equal(t, "vocab.json", r.CLIP.VocabPath)
		assert.Equal(t, "merges.txt", r.CLIP.MergesPath)
	})

	t.Run("a runner without CLIP ignores the call", func(t *testing.T) {
		assert.NotPanics(t, func() { (&TextToImageRunner{}).SetVocabularyFiles("a", "b") })
	})
}

func TestTextToImageRunner_SetScheduler(t *testing.T) {
	r := newTestT2I(t)
	tests := []struct {
		name string
		in   string
		want SchedulerType
	}{
		{"euler", "euler", SCHEDULER_EULER},
		{"dpm_solver", "dpm_solver", SCHEDULER_DPM_SOLVER},
		{"ddim", "ddim", SCHEDULER_DDIM},
		{"unknown names fall back to DDIM", "bogus", SCHEDULER_DDIM},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r.SetScheduler(tc.in)
			sched, ok := r.Scheduler.(*NoiseScheduler)
			require.True(t, ok)
			assert.Equal(t, tc.want, sched.Type)
		})
	}
}

func TestTextToImageRunner_SetGuidanceRescale(t *testing.T) {
	r := newTestT2I(t)
	r.SetGuidanceRescale(0.7)
	assert.Equal(t, float32(0.7), r.GuidanceRescale)
	r.SetGuidanceRescale(0)
	assert.Equal(t, float32(0), r.GuidanceRescale)
}

func TestTextToImageRunner_AttachLoRA(t *testing.T) {
	r := newTestT2I(t)
	lora := NewLoRAManager(4.0, 1.0)
	r.AttachLoRA(lora)
	assert.Same(t, lora, r.LoRA)
	r.AttachLoRA(nil)
	assert.Nil(t, r.LoRA)
}

func TestTextToImageRunner_AttachControlNet(t *testing.T) {
	r := newTestT2I(t)
	cnet := NewControlNetRunner(r.Base, nil)
	r.AttachControlNet(cnet)
	assert.Same(t, cnet, r.ControlNet)
	r.AttachControlNet(nil)
	assert.Nil(t, r.ControlNet)
}

func TestTextToImageRunner_runDenoisingLoopGPU(t *testing.T) {
	ctx := context.Background()

	t.Run("a prompt that cannot be encoded stops the generation instead of drawing from zero embeddings", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles(filepath.Join(t.TempDir(), "missing", "vocab.json"), "")
		_, _, _, cleanup, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 1, 7.5, nil, 42, nil)
		assert.Nil(t, cleanup)
		require.Error(t, err)
		assert.ErrorContains(t, err, "text conditioning failed")
		assert.ErrorContains(t, err, "CLIP tokenizer")
	})

	t.Run("returns the latent buffer, its size and a cleanup func", func(t *testing.T) {
		r := newTestT2I(t)
		dLat, lh, lw, cleanup, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 1, 7.5, nil, 42, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dLat)
		require.NotNil(t, cleanup)
		defer cleanup()
		assert.Equal(t, 8, lh)
		assert.Equal(t, 8, lw)
		assert.True(t, allFinite(devRead(t, r.UNet.Driver, dLat, 4*8*8)))
		assert.Positive(t, r.LastPreVAELatentStdDev)
	})

	t.Run("onStep hears every finished step", func(t *testing.T) {
		r := newTestT2I(t)
		var heard []int
		_, _, _, cleanup, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 2, 7.5, nil, 42, func(step int) { heard = append(heard, step) })
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		cleanup()
		assert.Equal(t, []int{1, 2}, heard)
	})

	t.Run("a cancelled context aborts before the first step", func(t *testing.T) {
		r := newTestT2I(t)
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		_, _, _, _, err := r.runDenoisingLoopGPU(cctx, "p", "", 64, 64, 2, 7.5, nil, 1, nil)
		skipIfNoCompiledPath(t, err)
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("guidance rescale selects the rescaled CFG", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetGuidanceRescale(0.7)
		_, _, _, cleanup, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 1, 7.5, nil, 3, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		cleanup()
	})

	t.Run("a latent too small for the three downsamples is reported as an error", func(t *testing.T) {
		r := newTestT2I(t)
		_, _, _, _, err := r.runDenoisingLoopGPU(ctx, "p", "", 4, 4, 1, 7.5, nil, 3, nil)
		skipIfNoCompiledPath(t, err)
		assert.Error(t, err)
	})

	t.Run("an active ControlNet without a control image fails before the first step", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = NewControlNetRunner(r.Base, nil)
		_, _, _, cleanup, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 1, 7.5, nil, 1, nil)
		skipIfNoCompiledPath(t, err)
		require.Error(t, err)
		assert.Nil(t, cleanup)
		assert.ErrorContains(t, err, "no control image")
	})

	t.Run("a missing UNet is reported instead of dereferenced", func(t *testing.T) {
		r := newTestT2I(t)
		r.UNet = nil
		assert.NotPanics(t, func() {
			_, _, _, _, err := r.runDenoisingLoopGPU(ctx, "p", "", 64, 64, 1, 7.5, nil, 1, nil)
			assert.Error(t, err)
		})
	})
}

func TestTextToImageRunner_GenerateLatentsWithSeed(t *testing.T) {
	r := newTestT2I(t)
	ctx := context.Background()

	t.Run("returns 4 x latentH x latentW values", func(t *testing.T) {
		latents, lH, lW, err := r.GenerateLatentsWithSeed(ctx, "a minimal test", 64, 64, 1, 7.5, 42)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, latents, 4*8*8)
		assert.Equal(t, 8, lH)
		assert.Equal(t, 8, lW)
		assert.True(t, allFinite(latents))
	})

	t.Run("the same seed reproduces and a different seed changes the latents", func(t *testing.T) {
		a, _, _, err := r.GenerateLatentsWithSeed(ctx, "p", 64, 64, 1, 7.5, 5)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, _, _, err := r.GenerateLatentsWithSeed(ctx, "p", 64, 64, 1, 7.5, 5)
		require.NoError(t, err)
		c, _, _, err := r.GenerateLatentsWithSeed(ctx, "p", 64, 64, 1, 7.5, 6)
		require.NoError(t, err)
		assert.Equal(t, a, b)
		assert.NotEqual(t, a, c)
	})

	t.Run("a cancelled context is returned as an error", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		latents, _, _, err := r.GenerateLatentsWithSeed(cctx, "p", 64, 64, 2, 7.5, 1)
		skipIfNoCompiledPath(t, err)
		assert.Error(t, err)
		assert.Nil(t, latents)
	})
}

func TestTextToImageRunner_GenerateImageWithControlAndSeed(t *testing.T) {
	r := newTestT2I(t)
	ctx := context.Background()

	t.Run("returns an RGB tensor of the requested size", func(t *testing.T) {
		img, err := r.GenerateImageWithControlAndSeed(ctx, "p", 64, 64, 1, 7.5, nil, 42)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Width)
		assert.Equal(t, 64, img.Height)
		assert.Equal(t, 3, img.Channels)
		assert.Len(t, img.Data, 3*64*64)
		assert.True(t, inUnit(img.Data))
	})

	t.Run("a control hint is accepted", func(t *testing.T) {
		hint := mediaimage.NewImageTensor(3, 8, 8)
		img, err := r.GenerateImageWithControlAndSeed(ctx, "p", 64, 64, 1, 7.5, hint, 1)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotNil(t, img)
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		img, err := r.GenerateImageWithControlAndSeed(cctx, "p", 64, 64, 2, 7.5, nil, 1)
		skipIfNoCompiledPath(t, err)
		assert.Error(t, err)
		assert.Nil(t, img)
	})
}

func TestTextToImageRunner_GenerateImageWithSeed(t *testing.T) {
	r := newTestT2I(t)
	img, err := r.GenerateImageWithSeed(context.Background(), "a test prompt", 64, 64, 1, 7.5, 42)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	require.NotNil(t, img)
	assert.Equal(t, 64, img.Width)
	assert.Equal(t, 64, img.Height)

	again, err := r.GenerateImageWithSeed(context.Background(), "a test prompt", 64, 64, 1, 7.5, 42)
	require.NoError(t, err)
	assert.Equal(t, img.Data, again.Data)
}

func TestTextToImageRunner_GenerateImageWithControl(t *testing.T) {
	r := newTestT2I(t)
	r.Seed = 11
	img, err := r.GenerateImageWithControl(context.Background(), "p", 64, 64, 1, 7.5, nil)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	want, err := r.GenerateImageWithControlAndSeed(context.Background(), "p", 64, 64, 1, 7.5, nil, 11)
	require.NoError(t, err)
	assert.Equal(t, want.Data, img.Data, "the runner seed is used")
}

func TestTextToImageRunner_GenerateImage(t *testing.T) {
	r := newTestT2I(t)
	img, err := r.GenerateImage(context.Background(), "p", 64, 64, 1, 7.5)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
	require.NotNil(t, img)
	assert.Equal(t, 3, img.Channels)
	assert.Len(t, img.Data, 3*64*64)
}

func TestTextToImageRunner_GenerateImageWithCustomNoise(t *testing.T) {
	t.Run("a prompt that cannot be encoded is an error", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles(filepath.Join(t.TempDir(), "missing", "vocab.json"), "")
		img, err := r.GenerateImageWithCustomNoise(context.Background(), "p", 64, 64, 1, 7.5, nil)
		assert.Nil(t, img)
		assert.ErrorContains(t, err, "text conditioning failed")
	})

	r := newTestT2I(t)
	ctx := context.Background()

	t.Run("a noise tensor of the latent size is accepted", func(t *testing.T) {
		img, err := r.GenerateImageWithCustomNoise(ctx, "p", 64, 64, 1, 7.5, make([]float32, 4*8*8))
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Width)
		assert.Len(t, img.Data, 3*64*64)
	})

	t.Run("a noise tensor of the wrong size falls back to seeded noise", func(t *testing.T) {
		img, err := r.GenerateImageWithCustomNoise(ctx, "p", 64, 64, 1, 7.5, []float32{1, 2, 3})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotNil(t, img)
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		_, err := r.GenerateImageWithCustomNoise(cctx, "p", 64, 64, 2, 7.5, make([]float32, 4*8*8))
		assert.Error(t, err)
	})
}

func TestTextToImageRunner_ExportToRGBA(t *testing.T) {
	r := &TextToImageRunner{}

	t.Run("planar float RGB becomes interleaved opaque RGBA", func(t *testing.T) {
		tensor := &mediaimage.ImageTensor{
			Width: 2, Height: 1, Channels: 3,
			Data: []float32{1, 0 /*R*/, 0.5, 0 /*G*/, 0, 1 /*B*/},
		}
		img := r.ExportToRGBA(tensor)
		require.NotNil(t, img)
		assert.Equal(t, image.Rect(0, 0, 2, 1), img.Bounds())
		assert.Equal(t, []uint8{255, 127, 0, 255, 0, 0, 255, 255}, img.Pix)
	})

	t.Run("out-of-range values are clamped", func(t *testing.T) {
		tensor := &mediaimage.ImageTensor{
			Width: 1, Height: 1, Channels: 3,
			Data: []float32{5, -3, 0.2},
		}
		img := r.ExportToRGBA(tensor)
		assert.Equal(t, []uint8{255, 0, 51, 255}, img.Pix)
	})

	t.Run("nil and empty tensors give a blank 512x512 image", func(t *testing.T) {
		for _, tensor := range []*mediaimage.ImageTensor{nil, {}, {Width: 0, Height: 4}} {
			img := r.ExportToRGBA(tensor)
			require.NotNil(t, img)
			assert.Equal(t, image.Rect(0, 0, 512, 512), img.Bounds())
		}
	})
}

func TestTextToImageRunner_Close(t *testing.T) {
	t.Run("a runner without a base closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&TextToImageRunner{}).Close())
	})

	t.Run("a runner with a base closes it", func(t *testing.T) {
		r, err := NewTextToImageRunnerWithModel("", gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		assert.NoError(t, r.Close())
	})

	t.Run("an attached ControlNet is closed too", func(t *testing.T) {
		r, err := NewTextToImageRunnerWithModel("", gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		path := filepath.Join(t.TempDir(), "diffusion_pytorch_model.safetensors")
		writeSafetensorsF32(t, path, tinyControlNetTensors())
		require.NoError(t, r.LoadControlNet(path, 1))
		require.NoError(t, r.Close())
		assert.NoError(t, os.Remove(path), "the checkpoint file is unmapped")
	})

	t.Run("the compiled programs of every component are released", func(t *testing.T) {
		r, err := NewTextToImageRunnerWithModel("", gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		fake := func() *ggraph.Graph { return ggraph.NewGraph(&ggraph.PlannedExecutor{}, nil) }
		r.UNet.graphCache.entries = map[unetGraphKey]*compiledUNetGraph{{latentChannels: 4, h: 8, w: 8}: {g: fake()}}
		r.VAE.graphCache.entries = map[vaeGraphKey]*compiledVAEGraph{{4, 8, 8}: {g: fake()}}
		r.CLIP.graphCache.entry = &compiledCLIPGraph{g: fake()}
		require.NoError(t, r.Close())
		assert.Empty(t, r.UNet.graphCache.entries)
		assert.Empty(t, r.VAE.graphCache.entries)
		assert.Nil(t, r.CLIP.graphCache.entry)
	})

	t.Run("the model files are released", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(path, buildTinyGGUF(t, map[string][]float32{"w": {1}}), 0o600))
		r, err := NewTextToImageRunnerWithModel(path, gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
		require.NoError(t, err)
		require.NoError(t, r.Close())
		assert.NoError(t, os.Remove(path))
	})
}

func TestTextToImageRunner_Run(t *testing.T) {
	r := newTestT2I(t)
	ctx := context.Background()

	t.Run("a typed input produces an RGBA image of the requested size", func(t *testing.T) {
		res, err := r.Run(ctx, TextToImageInput{Prompt: "a test prompt", Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		img, ok := res.(*image.RGBA)
		require.True(t, ok)
		assert.Equal(t, image.Rect(0, 0, 64, 64), img.Bounds())
	})

	t.Run("unset typed fields fall back to the 64x64 / 1 step defaults", func(t *testing.T) {
		res, err := r.Run(ctx, TextToImageInput{Prompt: "x"})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Equal(t, image.Rect(0, 0, 64, 64), res.(*image.RGBA).Bounds())
	})

	t.Run("a map input with int fields is honoured", func(t *testing.T) {
		res, err := r.Run(ctx, map[string]any{"prompt": "a test prompt", "width": 128, "height": 64, "steps": 1})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Equal(t, image.Rect(0, 0, 128, 64), res.(*image.RGBA).Bounds())
	})

	t.Run("any other input uses the default prompt", func(t *testing.T) {
		res, err := r.Run(ctx, "a fallback string")
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotNil(t, res)
	})

	t.Run("a cancelled context is an error", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		res, err := r.Run(cctx, TextToImageInput{Prompt: "x", Steps: 2})
		skipIfNoCompiledPath(t, err)
		assert.Error(t, err)
		assert.Nil(t, res)
	})

	t.Run("JSON-style float64 map numbers are honoured", func(t *testing.T) {
		res, err := r.Run(ctx, map[string]any{"prompt": "x", "width": float64(128), "height": float64(64), "steps": float64(1)})
		require.NoError(t, err)
		assert.Equal(t, image.Rect(0, 0, 128, 64), res.(*image.RGBA).Bounds())
	})
}

func Test_computeGPUStdDev(t *testing.T) {
	env := newCPUEnv(t)

	t.Run("population standard deviation of the buffer", func(t *testing.T) {
		p := env.up(t, []float32{1, 3})
		assert.InDelta(t, 1.0, computeGPUStdDev(env.g.Driver, p, 2), 1e-6)
	})

	t.Run("a constant buffer has zero deviation", func(t *testing.T) {
		p := env.up(t, fill(8, 4))
		assert.InDelta(t, 0.0, computeGPUStdDev(env.g.Driver, p, 8), 1e-6)
	})

	t.Run("invalid arguments give zero", func(t *testing.T) {
		p := env.up(t, []float32{1, 3})
		assert.Equal(t, float32(0), computeGPUStdDev(nil, p, 2))
		assert.Equal(t, float32(0), computeGPUStdDev(env.g.Driver, nil, 2))
		assert.Equal(t, float32(0), computeGPUStdDev(env.g.Driver, p, 0))
	})
}

// releaseModelFiles closes the weight provider so that Windows can delete the
// temporary model file; TextToImageRunner.Close does not do it (see
// TestTextToImageRunner_Close).
func releaseModelFiles(t *testing.T, r *TextToImageRunner) {
	t.Helper()
	t.Cleanup(func() {
		if c, ok := r.Provider.(io.Closer); ok {
			_ = c.Close()
		}
	})
}

func Test_mapFloat(t *testing.T) {
	t.Run("ints and floats of every width convert", func(t *testing.T) {
		for _, v := range []any{int(3), int32(3), int64(3), float32(3), float64(3)} {
			f, ok := mapFloat(v)
			assert.True(t, ok)
			assert.Equal(t, 3.0, f)
		}
	})

	t.Run("other types are rejected", func(t *testing.T) {
		_, ok := mapFloat("3")
		assert.False(t, ok)
		_, ok = mapFloat(nil)
		assert.False(t, ok)
	})
}

func Test_mapInt(t *testing.T) {
	t.Run("a JSON number becomes an int", func(t *testing.T) {
		n, ok := mapInt(float64(128))
		assert.True(t, ok)
		assert.Equal(t, 128, n)
	})

	t.Run("a non-number is rejected", func(t *testing.T) {
		_, ok := mapInt("x")
		assert.False(t, ok)
	})
}

// loraTestRunner is a text-to-image runner whose UNet and CLIP hold the tiny
// LoRA test model on the CPU backend.
func loraTestRunner(t *testing.T) (*TextToImageRunner, map[string][]float32) {
	t.Helper()
	unet, clip, w := loraTestModel(t)
	return &TextToImageRunner{Base: unet.Base, UNet: unet, CLIP: clip}, w
}

// writeTestLoRA writes a kohya-style adapter for the tiny model's attention
// projection (rank 2 on the 4 x 6 weight), with alpha 2 so the scale is 1.
func writeTestLoRA(t *testing.T, down, up []float32) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "lora.safetensors")
	base := "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q"
	writeSafetensorsF32(t, path, map[string]stTensor{
		base + ".lora_down.weight": {Shape: []int64{2, 6}, Vals: down},
		base + ".lora_up.weight":   {Shape: []int64{4, 2}, Vals: up},
		base + ".alpha":            {Shape: []int64{}, Vals: []float32{2}},
	})
	return path
}

func TestTextToImageRunner_SetAdapter(t *testing.T) {
	down, up := seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)

	t.Run("the adapter is merged into the weights and attached", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down, up), 0.5))
		require.NotNil(t, r.LoRA)
		assert.True(t, r.LoRA.Applied())
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], down, up, 2, 6, 4, 0.5),
			devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24), "merged weight")
	})

	t.Run("scale 0 merges the adapter at full strength", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down, up), 0))
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], down, up, 2, 6, 4, 1),
			devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24), "merged weight")
	})

	t.Run("an empty path removes the adapter and restores the weights", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down, up), 1))
		require.NoError(t, r.SetAdapter("", 0))
		assert.Nil(t, r.LoRA)
		assert.Equal(t, w[loraTestLinear], devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24))
	})

	t.Run("loading another adapter replaces the first instead of stacking", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down, up), 1))
		down2, up2 := seq(12, -0.3, 0.07), seq(8, 0.2, 0.11)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down2, up2), 1))
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], down2, up2, 2, 6, 4, 1),
			devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24), "second adapter only")
	})

	t.Run("errors: no UNet, missing file, adapter for another model", func(t *testing.T) {
		assert.ErrorContains(t, (&TextToImageRunner{}).SetAdapter("x.safetensors", 1), "UNet uninitialized")

		r, w := loraTestRunner(t)
		assert.Error(t, r.SetAdapter(filepath.Join(t.TempDir(), "absent.safetensors"), 1))
		assert.Nil(t, r.LoRA)

		path := filepath.Join(t.TempDir(), "other.safetensors")
		writeSafetensorsF32(t, path, map[string]stTensor{
			"lora_unet_down_blocks_2_resnets_0_conv1.lora_down.weight": {Shape: []int64{1, 4}, Vals: seq(4, 0, 1)},
			"lora_unet_down_blocks_2_resnets_0_conv1.lora_up.weight":   {Shape: []int64{4, 1}, Vals: seq(4, 0, 1)},
		})
		err := r.SetAdapter(path, 1)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "other.safetensors")
		assert.Contains(t, err.Error(), "input_blocks.7.0.in_layers.2.weight")
		assert.Nil(t, r.LoRA)
		assert.Equal(t, w[loraTestLinear], devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24))
	})
}

func TestTextToImageRunner_SetLoRAScale(t *testing.T) {
	down, up := seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)

	t.Run("without an adapter it is an error", func(t *testing.T) {
		r, _ := loraTestRunner(t)
		assert.ErrorContains(t, r.SetLoRAScale(1), "no adapter attached")
	})

	t.Run("the adapter is re-merged at the new scale, and scale 0 restores the model", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, down, up), 1))
		read := func() []float32 {
			return append([]float32(nil), devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24)...)
		}
		require.NoError(t, r.SetLoRAScale(2))
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], down, up, 2, 6, 4, 2), read(), "scale 2")
		require.NoError(t, r.SetLoRAScale(0))
		assert.Equal(t, w[loraTestLinear], read(), "scale 0 is the original model, bit for bit")
	})
}

func TestTextToImageRunner_UnloadLoRA(t *testing.T) {
	t.Run("without an adapter it is a no-op", func(t *testing.T) {
		r, _ := loraTestRunner(t)
		assert.NoError(t, r.UnloadLoRA())
	})

	t.Run("the original weights come back exactly", func(t *testing.T) {
		r, w := loraTestRunner(t)
		require.NoError(t, r.SetAdapter(writeTestLoRA(t, seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)), 1))
		require.NoError(t, r.UnloadLoRA())
		assert.Nil(t, r.LoRA)
		assert.Equal(t, w[loraTestLinear], devRead(t, r.UNet.Driver, r.UNet.Weights.GetGPUWeight(loraTestLinear), 24))
	})
}

func TestTextToImageRunner_LoadControlNet(t *testing.T) {
	t.Run("a checkpoint is attached with the given scale", func(t *testing.T) {
		r := newTestT2I(t)
		path := filepath.Join(t.TempDir(), "diffusion_pytorch_model.safetensors")
		writeSafetensorsF32(t, path, tinyControlNetTensors())
		require.NoError(t, r.LoadControlNet(path, 0.8))
		require.NotNil(t, r.ControlNet)
		t.Cleanup(func() { _ = r.ControlNet.Close() }) // unmap the file before the temp dir is removed
		assert.Equal(t, float32(0.8), r.ControlNet.Scale)
		assert.True(t, r.ControlNet.Provider.HasTensor("controlnet_mid_block.weight"))
	})

	t.Run("a bad path is an error and attaches nothing", func(t *testing.T) {
		r := newTestT2I(t)
		assert.Error(t, r.LoadControlNet(filepath.Join(t.TempDir(), "absent"), 1))
		assert.Nil(t, r.ControlNet)
	})
}

func TestTextToImageRunner_setupControl(t *testing.T) {
	hint := mediaimage.NewImageTensor(3, 16, 16)
	for i := range hint.Data {
		hint.Data[i] = 0.25
	}
	zero := float32(0)

	t.Run("no ControlNet attached: the image is ignored", func(t *testing.T) {
		r := newTestT2I(t)
		d, err := r.setupControl(hint, 8, 8)
		assert.NoError(t, err)
		assert.Nil(t, d)
	})

	t.Run("scale 0, from the ControlNet or the override, turns it off", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = NewControlNetRunner(r.Base, nil)
		r.ControlNet.Scale = 0
		d, err := r.setupControl(hint, 8, 8)
		assert.NoError(t, err)
		assert.Nil(t, d)

		r.ControlNet.Scale = 1
		r.ControlScale = &zero
		d, err = r.setupControl(hint, 8, 8)
		assert.NoError(t, err)
		assert.Nil(t, d)
	})

	t.Run("an active ControlNet without an image is an error", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = NewControlNetRunner(r.Base, nil)
		_, err := r.setupControl(nil, 8, 8)
		assert.ErrorContains(t, err, "no control image")
	})

	t.Run("an invalid image is an error", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = NewControlNetRunner(r.Base, nil)
		_, err := r.setupControl(&mediaimage.ImageTensor{}, 8, 8)
		assert.ErrorContains(t, err, "empty")
	})

	t.Run("the image is resized to 8x the latent size, uploaded and handed to the UNet", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = fakeResolvedControlNet(t, r.UNet)
		r.ControlNet.Scale = 0.7
		d, err := r.setupControl(hint, 4, 6)
		require.NoError(t, err)
		require.NotNil(t, d)
		defer func() {
			r.UNet.SetControl(nil, 0, nil, 0, 0)
			r.UNet.FreeBufForTest(d)
		}()
		assert.Equal(t, int64(3*32*48*4), d.Size())
		c, scale, dHint, h, w := r.UNet.controlState()
		assert.Same(t, r.ControlNet, c)
		assert.Equal(t, float32(0.7), scale)
		assert.Equal(t, d, dHint)
		assert.Equal(t, [2]int{32, 48}, [2]int{h, w})
		for _, v := range devRead(t, r.UNet.Driver, d, 3*32*48) {
			assert.InDelta(t, 0.25, float64(v), 1e-5)
		}
	})

	t.Run("the per-generation scale overrides the ControlNet scale", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = fakeResolvedControlNet(t, r.UNet)
		half := float32(0.5)
		r.ControlScale = &half
		d, err := r.setupControl(hint, 2, 2)
		require.NoError(t, err)
		defer func() {
			r.UNet.SetControl(nil, 0, nil, 0, 0)
			r.UNet.FreeBufForTest(d)
		}()
		_, scale, _, _, _ := r.UNet.controlState()
		assert.Equal(t, float32(0.5), scale)
	})
}
