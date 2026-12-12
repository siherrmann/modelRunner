package diffusion

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/pipeline"
)

func newTestSession(opts pipeline.Options) (*DiffusionSession, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	return &DiffusionSession{ctx: ctx, cancel: cancel, opts: opts}, cancel
}

func TestDiffusionSession_Prefill(t *testing.T) {
	t.Run("a string prompt takes the generation shape from the session options", func(t *testing.T) {
		o := pipeline.DefaultOptions()
		o.Apply(pipeline.WithDimensions(768, 512), pipeline.WithSteps(30),
			pipeline.WithGuidanceScale(9), pipeline.WithSeed(7))
		s, cancel := newTestSession(o)
		defer cancel()

		require.NoError(t, s.Prefill("a red bicycle"))
		assert.Equal(t, "a red bicycle", s.prompt)
		assert.Equal(t, 768, s.genOpts.Width)
		assert.Equal(t, 512, s.genOpts.Height)
		assert.Equal(t, 30, s.genOpts.Steps)
		assert.Equal(t, float32(9), s.genOpts.GuidanceScale)
		assert.Equal(t, int64(7), s.genOpts.Seed)
	})

	t.Run("unset diffusion fields fall back to SD-style defaults", func(t *testing.T) {
		s, cancel := newTestSession(pipeline.DefaultOptions())
		defer cancel()

		require.NoError(t, s.Prefill("a cat"))
		assert.Equal(t, 512, s.genOpts.Width)
		assert.Equal(t, 512, s.genOpts.Height)
		assert.Equal(t, 20, s.genOpts.Steps)
		assert.Equal(t, float32(7.5), s.genOpts.GuidanceScale)
	})

	t.Run("GenerationOptions are taken verbatim", func(t *testing.T) {
		s, cancel := newTestSession(pipeline.DefaultOptions())
		defer cancel()

		in := GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 1, Seed: 3}
		require.NoError(t, s.Prefill(in))
		assert.Equal(t, in, s.genOpts)
	})

	t.Run("other input types are rejected", func(t *testing.T) {
		s, cancel := newTestSession(pipeline.DefaultOptions())
		defer cancel()

		err := s.Prefill(42)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "GenerationOptions")
		assert.Contains(t, err.Error(), "int")
	})
}

func TestDiffusionSession_Run(t *testing.T) {
	t.Run("a generation emits one final step carrying the image", func(t *testing.T) {
		pipe := newTestPipeline(t)
		sess, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		defer sess.Close()
		require.NoError(t, sess.Prefill(GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 7.5, Seed: 1}))

		var steps []pipeline.ImageStep
		for st := range sess.Run() {
			steps = append(steps, st)
		}
		require.Len(t, steps, 1)
		if steps[0].Err != nil {
			skipIfNoCompiledPath(t, steps[0].Err)
		}
		require.NoError(t, steps[0].Err)
		assert.True(t, steps[0].Done)
		assert.Equal(t, 1, steps[0].Step)
		assert.Equal(t, 1, steps[0].TotalSteps)
		assert.Equal(t, float32(1.0), steps[0].Progress)
		require.NotNil(t, steps[0].Image)
		assert.Equal(t, 64, steps[0].Image.Width)
	})

	t.Run("a cancelled session reports the error on the final step", func(t *testing.T) {
		pipe := newTestPipeline(t)
		sess, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		require.NoError(t, sess.Prefill(GenerationOptions{Width: 64, Height: 64, Steps: 2, GuidanceScale: 7.5, Seed: 1}))
		require.NoError(t, sess.Close())

		var last pipeline.ImageStep
		for st := range sess.Run() {
			last = st
		}
		assert.True(t, last.Done)
		assert.Error(t, last.Err)
		assert.Nil(t, last.Image)
	})

	t.Run("the channel is closed after the final step", func(t *testing.T) {
		pipe := newTestPipeline(t)
		sess, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		defer sess.Close()
		require.NoError(t, sess.Prefill(GenerationOptions{Width: 64, Height: 64, Steps: 1, GuidanceScale: 1, Seed: 1}))
		ch := sess.Run()
		<-ch
		_, open := <-ch
		assert.False(t, open)
	})
}

func TestDiffusionSession_Close(t *testing.T) {
	t.Run("cancels the session context", func(t *testing.T) {
		s, cancel := newTestSession(pipeline.DefaultOptions())
		defer cancel()

		require.NoError(t, s.Close())
		assert.Error(t, s.ctx.Err(), "Close must cancel the session context")
	})

	t.Run("is idempotent", func(t *testing.T) {
		s, cancel := newTestSession(pipeline.DefaultOptions())
		defer cancel()
		assert.NoError(t, s.Close())
		assert.NoError(t, s.Close())
	})

	t.Run("conforms to the Session interface", func(t *testing.T) {
		assert.Implements(t, (*pipeline.Session[pipeline.ImageStep])(nil), (*DiffusionSession)(nil))
	})
}
