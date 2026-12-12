package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/model"
)

// fakeImager records the image it was asked for and emits steps steps.
type fakeImager struct {
	plainEngine
	in    *model.Image
	steps int
	err   error
}

// CreateImage records i, emits its steps and returns i with a PNG, or fails
// with err.
func (f *fakeImager) CreateImage(_ context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
	f.in = i
	if f.err != nil {
		return nil, f.err
	}
	for s := 1; s <= f.steps; s++ {
		if emit != nil {
			emit(model.ImageStep{Step: s, Steps: f.steps})
		}
	}
	out := *i
	out.PNG = []byte("png")
	return &out, nil
}

// writeModelIndex writes a diffusers folder whose model_index.json names class.
func writeModelIndex(t *testing.T, class string) string {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model_index.json"), []byte(`{"_class_name":"`+class+`"}`), 0o600))
	return dir
}

func TestModelRunner_loadImage(t *testing.T) {
	ctx := context.Background()
	cpu := func(t *testing.T) *ModelRunner {
		mr, err := Open(ctx, Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		return mr
	}

	t.Run("a missing checkpoint is refused instead of drawing with random weights", func(t *testing.T) {
		_, err := cpu(t).loadImage(ctx, &model.Model{Kind: model.KIND_IMAGE, Path: filepath.Join(t.TempDir(), "nope.gguf")})
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("a ControlNet or an adapter on a diffusers folder is invalid", func(t *testing.T) {
		for _, m := range []*model.Model{
			{Kind: model.KIND_IMAGE, Path: writeModelIndex(t, "FluxPipeline"), ControlNet: "cn.safetensors"},
			{Kind: model.KIND_IMAGE, Path: writeModelIndex(t, "StableDiffusionXLPipeline"), Adapter: "lora.safetensors"},
		} {
			_, err := cpu(t).loadImage(ctx, m)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
	})

	t.Run("a FLUX folder without its files fails", func(t *testing.T) {
		_, err := cpu(t).loadImage(ctx, &model.Model{Kind: model.KIND_IMAGE, Path: writeModelIndex(t, "FluxPipeline")})
		assert.ErrorContains(t, err, "load image")
	})

	t.Run("an SDXL folder without its files fails", func(t *testing.T) {
		_, err := cpu(t).loadImage(ctx, &model.Model{Kind: model.KIND_IMAGE, Path: writeModelIndex(t, "StableDiffusionXLPipeline")})
		assert.ErrorContains(t, err, "load image")
	})

	t.Run("an adapter that cannot be read fails the load", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "sd.safetensors")
		require.NoError(t, os.WriteFile(path, nil, 0o600))
		_, err := cpu(t).loadImage(ctx, &model.Model{Kind: model.KIND_IMAGE, Path: path, Adapter: filepath.Join(t.TempDir(), "absent.safetensors")})
		assert.ErrorContains(t, err, "load image adapter")
	})

	t.Run("a ControlNet that cannot be read fails the load", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "sd.safetensors")
		require.NoError(t, os.WriteFile(path, nil, 0o600))
		_, err := cpu(t).loadImage(ctx, &model.Model{Kind: model.KIND_IMAGE, Path: path, ControlNet: filepath.Join(t.TempDir(), "absent")})
		assert.ErrorContains(t, err, "load image ControlNet")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		c, cancel := context.WithCancel(ctx)
		cancel()
		_, err := cpu(t).loadImage(c, &model.Model{Kind: model.KIND_IMAGE, Path: "/models/sd"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateImage(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the image of the engine and passes its steps on", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeImager{steps: 2}
		addFake(mr, "sd", model.KIND_IMAGE, f)

		var steps []model.ImageStep
		in := &model.Image{Model: "sd", Prompt: "a cat", Width: 64}
		got, err := mr.CreateImage(ctx, in, func(s model.ImageStep) { steps = append(steps, s) })
		require.NoError(t, err)
		assert.Equal(t, []byte("png"), got.PNG)
		assert.Same(t, in, f.in)
		assert.Equal(t, []model.ImageStep{{Step: 1, Steps: 2}, {Step: 2, Steps: 2}}, steps)
	})

	t.Run("an invalid image is refused before the engine", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeImager{}
		addFake(mr, "sd", model.KIND_IMAGE, f)
		for _, in := range []*model.Image{{Model: "sd"}, {Prompt: "p"}, {Model: "sd", Prompt: "p", Width: -1}} {
			_, err := mr.CreateImage(ctx, in, nil)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
		assert.Nil(t, f.in)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateImage(ctx, &model.Image{Model: "nope", Prompt: "p"}, nil)
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.CreateImage(ctx, &model.Image{Model: "e", Prompt: "p"}, nil)
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("an engine error names the model", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "sd", model.KIND_IMAGE, &fakeImager{err: boom})
		_, err := mr.CreateImage(ctx, &model.Image{Model: "sd", Prompt: "p"}, nil)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `model "sd"`)
	})
}
