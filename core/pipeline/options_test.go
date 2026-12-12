package pipeline

import (
	"context"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultOptions(t *testing.T) {
	t.Run("documented defaults", func(t *testing.T) {
		o := DefaultOptions()
		assert.Equal(t, float32(0.0), o.Temperature)
		assert.Equal(t, float32(1.0), o.TopP)
		assert.Equal(t, float32(1.0), o.RepetitionPenalty)
		assert.Equal(t, 128, o.MaxTokens)
		assert.Equal(t, gpuer.PLATFORM_AUTO, o.Platform)
	})
	t.Run("diffusion fields are zero", func(t *testing.T) {
		o := DefaultOptions()
		assert.Zero(t, o.Steps)
		assert.Zero(t, o.GuidanceScale)
		assert.Zero(t, o.Width)
		assert.Zero(t, o.Height)
		assert.Zero(t, o.Seed)
	})
	t.Run("returns independent values", func(t *testing.T) {
		a := DefaultOptions()
		a.MaxTokens = 1
		assert.Equal(t, 128, DefaultOptions().MaxTokens)
	})
}

func TestWithPlatform(t *testing.T) {
	for name, p := range map[string]gpuer.Platform{"metal": gpuer.PLATFORM_METAL, "auto": gpuer.PLATFORM_AUTO} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithPlatform(p)(&o)
			assert.Equal(t, p, o.Platform)
		})
	}
}

func TestWithMaxTokens(t *testing.T) {
	for name, n := range map[string]int{"positive": 64, "zero": 0, "negative": -1} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithMaxTokens(n)(&o)
			assert.Equal(t, n, o.MaxTokens)
		})
	}
}

func TestWithTemperature(t *testing.T) {
	for name, v := range map[string]float32{"greedy": 0, "creative": 1.0, "mid": 0.7} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithTemperature(v)(&o)
			assert.Equal(t, v, o.Temperature)
		})
	}
}

func TestWithTopP(t *testing.T) {
	for name, v := range map[string]float32{"all": 1.0, "nucleus": 0.9, "zero": 0} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithTopP(v)(&o)
			assert.Equal(t, v, o.TopP)
		})
	}
}

func TestWithRepetitionPenalty(t *testing.T) {
	for name, v := range map[string]float32{"none": 1.0, "penalty": 1.1} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithRepetitionPenalty(v)(&o)
			assert.Equal(t, v, o.RepetitionPenalty)
		})
	}
}

func TestWithSeed(t *testing.T) {
	for name, v := range map[string]int64{"fixed": 42, "random": 0, "negative": -7} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithSeed(v)(&o)
			assert.Equal(t, v, o.Seed)
		})
	}
}

func TestWithSteps(t *testing.T) {
	for name, v := range map[string]int{"few": 2, "many": 50, "zero": 0} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithSteps(v)(&o)
			assert.Equal(t, v, o.Steps)
		})
	}
}

func TestWithGuidanceScale(t *testing.T) {
	for name, v := range map[string]float32{"typical": 7.5, "off": 0, "one": 1} {
		t.Run(name, func(t *testing.T) {
			o := DefaultOptions()
			WithGuidanceScale(v)(&o)
			assert.Equal(t, v, o.GuidanceScale)
		})
	}
}

func TestWithDimensions(t *testing.T) {
	t.Run("sets width and height independently", func(t *testing.T) {
		o := DefaultOptions()
		WithDimensions(512, 768)(&o)
		assert.Equal(t, 512, o.Width)
		assert.Equal(t, 768, o.Height)
	})
	t.Run("does not touch other fields", func(t *testing.T) {
		o := DefaultOptions()
		before := o
		WithDimensions(1, 2)(&o)
		o.Width, o.Height = 0, 0
		assert.Equal(t, before, o)
	})
}

func TestOptions_Apply(t *testing.T) {
	t.Run("every option is applied", func(t *testing.T) {
		o := DefaultOptions()
		o.Apply(
			WithPlatform(gpuer.PLATFORM_METAL),
			WithMaxTokens(64),
			WithTemperature(0.7),
			WithTopP(0.9),
			WithRepetitionPenalty(1.1),
			WithSeed(42),
			WithSteps(20),
			WithGuidanceScale(7.5),
			WithDimensions(512, 768),
		)
		assert.Equal(t, gpuer.PLATFORM_METAL, o.Platform)
		assert.Equal(t, 64, o.MaxTokens)
		assert.Equal(t, float32(0.7), o.Temperature)
		assert.Equal(t, float32(0.9), o.TopP)
		assert.Equal(t, float32(1.1), o.RepetitionPenalty)
		assert.Equal(t, int64(42), o.Seed)
		assert.Equal(t, 20, o.Steps)
		assert.Equal(t, float32(7.5), o.GuidanceScale)
		assert.Equal(t, 512, o.Width)
		assert.Equal(t, 768, o.Height)
	})

	t.Run("ordered and cumulative", func(t *testing.T) {
		o := DefaultOptions()
		o.Apply(WithMaxTokens(10), WithMaxTokens(20))
		assert.Equal(t, 20, o.MaxTokens, "the last option wins")
		o.Apply(WithTemperature(0.5))
		assert.Equal(t, 20, o.MaxTokens, "a later Apply must not reset untouched fields")
		assert.Equal(t, float32(0.5), o.Temperature)
	})

	t.Run("no options is a no-op", func(t *testing.T) {
		o := DefaultOptions()
		before := o
		o.Apply()
		assert.Equal(t, before, o)
	})

	t.Run("custom option", func(t *testing.T) {
		o := DefaultOptions()
		o.Apply(func(o *Options) { o.Seed = 9 })
		assert.Equal(t, int64(9), o.Seed)
	})

	// The Pipeline/Session contract (declared in pipeline.go, which has no
	// functions of its own) is exercised here because options are what
	// NewSession consumes.
	ctx := context.Background()

	t.Run("diffusion pipeline streams image steps", func(t *testing.T) {
		img := &image.ImageTensor{Width: 512, Height: 512, Channels: 3}
		p := &fakePipeline[ImageStep]{events: []ImageStep{
			{Step: 1, TotalSteps: 2, Progress: 0.5},
			{Step: 2, TotalSteps: 2, Progress: 1.0, Image: img, Done: true},
		}}
		var diffPipe DiffusionPipeline = p
		sess, err := diffPipe.NewSession(ctx, WithSteps(2))
		require.NoError(t, err)
		defer sess.Close()
		require.NoError(t, sess.Prefill("A high resolution photo"))

		var steps []ImageStep
		for s := range sess.Run() {
			steps = append(steps, s)
		}
		require.Len(t, steps, 2)
		assert.Equal(t, float32(0.5), steps[0].Progress)
		assert.True(t, steps[1].Done)
		assert.Equal(t, img, steps[1].Image)
		assert.Equal(t, 2, p.applied.Steps)
	})

	t.Run("audio pipeline streams chunks", func(t *testing.T) {
		p := &fakePipeline[AudioChunk]{events: []AudioChunk{
			{Samples: []float32{0.1, 0.2, 0.3}, SampleRate: 24000},
			{Samples: []float32{0.4, 0.5, 0.6}, SampleRate: 24000, Done: true},
		}}
		var audioPipe AudioPipeline = p
		sess, err := audioPipe.NewSession(ctx)
		require.NoError(t, err)
		defer sess.Close()
		require.NoError(t, sess.Prefill("Synthesize this"))

		var chunks []AudioChunk
		for c := range sess.Run() {
			chunks = append(chunks, c)
		}
		require.Len(t, chunks, 2)
		assert.Equal(t, 24000, chunks[0].SampleRate)
		assert.True(t, chunks[1].Done)
		assert.Equal(t, DefaultOptions(), p.applied)
	})
}
