package diffusion

import (
	"bytes"
	"context"
	"image/png"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// assertPNG checks that b is a PNG of w x h pixels.
func assertPNG(t *testing.T, b []byte, w, h int) {
	t.Helper()
	img, err := png.Decode(bytes.NewReader(b))
	require.NoError(t, err)
	assert.Equal(t, w, img.Bounds().Dx())
	assert.Equal(t, h, img.Bounds().Dy())
}

func TestTextToImageRunner_CreateImage(t *testing.T) {
	ctx := context.Background()
	base := model.Image{Model: "sd", Prompt: "p", Width: 64, Height: 64, Steps: 2, Seed: 1}

	t.Run("generates a png and emits every step", func(t *testing.T) {
		r := newTestT2I(t)
		var steps []model.ImageStep
		in := base
		got, err := r.CreateImage(ctx, &in, func(s model.ImageStep) { steps = append(steps, s) })
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assertPNG(t, got.PNG, 64, 64)
		assert.Equal(t, []model.ImageStep{{Step: 1, Steps: 2}, {Step: 2, Steps: 2}}, steps)
		assert.Nil(t, in.PNG, "the input is not changed")
		assert.Equal(t, "p", got.Prompt)
	})

	t.Run("a nil emit is fine and a negative prompt is taken", func(t *testing.T) {
		r := newTestT2I(t)
		in := base
		in.Negative = "blurry"
		got, err := r.CreateImage(ctx, &in, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.NotEmpty(t, got.PNG)
	})

	t.Run("an unknown scheduler is invalid", func(t *testing.T) {
		in := base
		in.Scheduler = "euler_a"
		_, err := newTestT2I(t).CreateImage(ctx, &in, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a named scheduler is set", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles(filepath.Join(t.TempDir(), "missing", "vocab.json"), "")
		in := base
		in.Scheduler = "ddim"
		_, err := r.CreateImage(ctx, &in, nil)
		require.Error(t, err)
		sched, ok := r.Scheduler.(*NoiseScheduler)
		require.True(t, ok)
		assert.Equal(t, SCHEDULER_DDIM, sched.Type)
	})

	t.Run("a control image without a ControlNet is invalid", func(t *testing.T) {
		in := base
		in.ControlImage = "edges.png"
		_, err := newTestT2I(t).CreateImage(ctx, &in, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a control image that cannot be read is an error", func(t *testing.T) {
		r := newTestT2I(t)
		r.ControlNet = NewControlNetRunner(r.Base, nil)
		in := base
		in.ControlImage = filepath.Join(t.TempDir(), "absent.png")
		_, err := r.CreateImage(ctx, &in, nil)
		assert.ErrorContains(t, err, "absent.png")
	})

	t.Run("the control scale reaches the runner", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles(filepath.Join(t.TempDir(), "missing", "vocab.json"), "")
		scale := float32(0.5)
		in := base
		in.ControlScale = &scale
		_, err := r.CreateImage(ctx, &in, nil)
		require.Error(t, err)
		assert.Same(t, &scale, r.ControlScale)
	})

	t.Run("a generation error is returned", func(t *testing.T) {
		r := newTestT2I(t)
		r.SetVocabularyFiles(filepath.Join(t.TempDir(), "missing", "vocab.json"), "")
		in := base
		_, err := r.CreateImage(ctx, &in, nil)
		assert.ErrorContains(t, err, "text conditioning failed")
	})
}

func TestSDXLRunner_CreateImage(t *testing.T) {
	ctx := context.Background()
	base := model.Image{Model: "sdxl", Prompt: "p", Width: 64, Height: 64, Steps: 2, GuidanceScale: 5}

	t.Run("generates a png and emits every step", func(t *testing.T) {
		var steps []model.ImageStep
		in := base
		got, err := newTestSDXL(t).CreateImage(ctx, &in, func(s model.ImageStep) { steps = append(steps, s) })
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assertPNG(t, got.PNG, 64, 64)
		assert.Equal(t, []model.ImageStep{{Step: 1, Steps: 2}, {Step: 2, Steps: 2}}, steps)
	})

	t.Run("SD 1.5 options are invalid", func(t *testing.T) {
		scale := float32(1)
		for _, in := range []model.Image{
			{Model: "sdxl", Prompt: "p", Scheduler: "ddim"},
			{Model: "sdxl", Prompt: "p", ControlImage: "edges.png"},
			{Model: "sdxl", Prompt: "p", ControlScale: &scale},
		} {
			_, err := newTestSDXL(t).CreateImage(ctx, &in, nil)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
	})

	t.Run("a generation error is returned", func(t *testing.T) {
		in := base
		in.Width = 70
		_, err := newTestSDXL(t).CreateImage(ctx, &in, nil)
		assert.ErrorContains(t, err, "multiple of 8")
	})
}

func TestFLUXRunner_CreateImage(t *testing.T) {
	ctx := context.Background()

	t.Run("options FLUX does not have are invalid", func(t *testing.T) {
		scale := float32(1)
		for _, in := range []model.Image{
			{Model: "flux", Prompt: "p", Negative: "n"},
			{Model: "flux", Prompt: "p", GuidanceScale: 3},
			{Model: "flux", Prompt: "p", Scheduler: "ddim"},
			{Model: "flux", Prompt: "p", ControlImage: "edges.png"},
			{Model: "flux", Prompt: "p", ControlScale: &scale},
		} {
			_, err := newTinyFluxRunner(t).CreateImage(ctx, &in, nil)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
	})

	t.Run("the request reaches the generation", func(t *testing.T) {
		_, err := newTinyFluxRunner(t).CreateImage(ctx, &model.Image{Model: "flux", Prompt: "p", Width: 100, Height: 100}, nil)
		assert.ErrorContains(t, err, "multiple of 16")
	})

	t.Run("a cancelled context is returned", func(t *testing.T) {
		c, cancel := context.WithCancel(ctx)
		cancel()
		_, err := newTinyFluxRunner(t).CreateImage(c, &model.Image{Model: "flux", Prompt: "p"}, nil)
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func Test_orDefault(t *testing.T) {
	t.Run("zero takes the default", func(t *testing.T) {
		assert.Equal(t, 512, orDefault(0, 512))
		assert.Equal(t, float32(7.5), orDefault(float32(0), 7.5))
	})

	t.Run("a value is kept", func(t *testing.T) {
		assert.Equal(t, 64, orDefault(64, 512))
		assert.Equal(t, float32(3), orDefault(float32(3), 7.5))
	})
}

func Test_stepEmitter(t *testing.T) {
	t.Run("without emit there is no callback", func(t *testing.T) {
		assert.Nil(t, stepEmitter(nil, 4))
	})

	t.Run("a step is emitted with the step count", func(t *testing.T) {
		var got []model.ImageStep
		stepEmitter(func(s model.ImageStep) { got = append(got, s) }, 4)(3)
		assert.Equal(t, []model.ImageStep{{Step: 3, Steps: 4}}, got)
	})
}

func Test_withPNG(t *testing.T) {
	t.Run("encodes the tensor into a copy of the image", func(t *testing.T) {
		in := &model.Image{Model: "m", Prompt: "p"}
		img := &mediaimage.ImageTensor{Data: make([]float32, 3*2*3), Height: 2, Width: 3, Channels: 3}
		got, err := withPNG(in, img)
		require.NoError(t, err)
		assertPNG(t, got.PNG, 3, 2)
		assert.Nil(t, in.PNG)
		assert.Equal(t, "p", got.Prompt)
	})
}
