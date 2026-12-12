package segment

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

func TestNewSegmentPipeline(t *testing.T) {
	p := NewSegmentPipeline(gpuer.PLATFORM_CPU, "/some/path")
	require.NotNil(t, p)
	assert.Equal(t, gpuer.PLATFORM_CPU, p.Platform)
	assert.Equal(t, "/some/path", p.ModelPath)
	assert.Nil(t, p.g)
	assert.Nil(t, p.s)
}

func TestSegmentPipeline_Load(t *testing.T) {
	t.Run("errors when no model path is configured", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, "")
		err := p.Load()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no model path configured")
	})

	t.Run("propagates LoadSegment's error for a bad model path", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, filepath.Join(t.TempDir(), "does-not-exist"))
		err := p.Load()
		assert.Error(t, err)
	})

	t.Run("loads once and is idempotent on repeated calls", func(t *testing.T) {
		dir := newSyntheticSaTCheckpoint(t)
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		require.NoError(t, p.Load())
		require.NotNil(t, p.s)
		require.NotNil(t, p.g)
		loadedSegment := p.s
		loadedGpuer := p.g

		require.NoError(t, p.Load())
		assert.Same(t, loadedSegment, p.s)
		assert.Same(t, loadedGpuer, p.g)
	})
}

func TestSegmentPipeline_CreateSegmentation(t *testing.T) {
	dir := newSyntheticSaTCheckpoint(t)

	t.Run("segments real text end to end via the pipeline", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		res, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: "go stop go"})
		require.NoError(t, err)
		out := res
		require.Len(t, out.Sentences, 2)
		assert.Equal(t, "go stop ", out.Sentences[0].Text)
		assert.Equal(t, "go", out.Sentences[1].Text)
	})

	t.Run("zero threshold in the input falls back to DefaultThreshold", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		withDefault, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: "go stop go", Threshold: 0})
		require.NoError(t, err)
		withExplicit, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: "go stop go", Threshold: DEFAULT_THRESHOLD})
		require.NoError(t, err)
		assert.Equal(t, withExplicit.Sentences, withDefault.Sentences)
	})

	t.Run("an explicit non-zero threshold is honored", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		res, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: "hello stop hello", Threshold: 0.9})
		require.NoError(t, err)
		out := res
		require.Len(t, out.Sentences, 2)
		assert.Equal(t, "hello stop ", out.Sentences[0].Text)
		assert.Equal(t, "hello", out.Sentences[1].Text)
	})

	t.Run("empty text errors", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		_, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: ""})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty text")
	})

	t.Run("no model path configured errors before touching the input", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateSegmentation(context.Background(), SegmentInput{Text: "hello"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no model path configured")
	})

	t.Run("an already-canceled context is honored after loading", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		_, err := p.CreateSegmentation(ctx, SegmentInput{Text: "hello"})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestSegmentPipeline_Close(t *testing.T) {
	t.Run("closing an unloaded pipeline is a no-op", func(t *testing.T) {
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, "/some/path")
		assert.NoError(t, p.Close())
	})

	t.Run("closing a loaded pipeline releases and nils both handles", func(t *testing.T) {
		dir := newSyntheticSaTCheckpoint(t)
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		require.NoError(t, p.Load())
		require.NotNil(t, p.s)
		require.NotNil(t, p.g)

		assert.NoError(t, p.Close())
		assert.Nil(t, p.s)
		assert.Nil(t, p.g)
	})

	t.Run("closing twice is safe", func(t *testing.T) {
		dir := newSyntheticSaTCheckpoint(t)
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		require.NoError(t, p.Load())

		assert.NoError(t, p.Close())
		assert.NoError(t, p.Close())
	})

	t.Run("a pipeline can be reloaded after Close", func(t *testing.T) {
		dir := newSyntheticSaTCheckpoint(t)
		p := NewSegmentPipeline(gpuer.PLATFORM_CPU, dir)
		require.NoError(t, p.Load())
		require.NoError(t, p.Close())

		require.NoError(t, p.Load())
		require.NotNil(t, p.s)
		require.NoError(t, p.Close())
	})
}
