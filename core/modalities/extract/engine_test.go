package extract

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

func TestNewExtractPipeline(t *testing.T) {
	p := NewExtractPipeline(gpuer.PLATFORM_CPU, "/some/path")
	require.NotNil(t, p)
	assert.Equal(t, gpuer.PLATFORM_CPU, p.Platform)
	assert.Equal(t, "/some/path", p.ModelPath)
	assert.Nil(t, p.g)
	assert.Nil(t, p.gln)
	assert.Nil(t, p.glr)
}

func TestExtractPipeline_Load(t *testing.T) {
	t.Run("empty ModelPath errors without touching the platform", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		err := p.Load()
		assert.ErrorContains(t, err, "no model path configured")
		assert.Nil(t, p.g)
		assert.Nil(t, p.gln)
	})

	t.Run("real checkpoint loads once and is reused on a second call", func(t *testing.T) {
		dir := requireCheckpoint(t)
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()

		require.NoError(t, p.Load())
		require.NotNil(t, p.g)
		require.NotNil(t, p.gln)
		gFirst, glnFirst := p.g, p.gln

		require.NoError(t, p.Load())
		assert.Same(t, gFirst, p.g)
		assert.Same(t, glnFirst, p.gln)
	})

	t.Run("synthetic checkpoint loads once and is reused", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		require.NoError(t, p.Load())
		gln := p.gln
		require.NotNil(t, gln)
		require.NoError(t, p.Load())
		assert.Same(t, gln, p.gln)
	})

	t.Run("directory without gliner_extra_config.json errors and leaves nothing loaded", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, t.TempDir())
		err := p.Load()
		assert.ErrorContains(t, err, "gliner_extra_config.json")
		assert.Nil(t, p.gln)
		assert.Nil(t, p.g)
	})

	t.Run("unknown platform errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.Platform(999), "/some/path")
		err := p.Load()
		assert.Error(t, err)
		assert.Nil(t, p.gln)
	})

	t.Run("a relation path without a GLiNER model path errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		p.RelationModelPath = "/irrelevant"
		err := p.Load()
		assert.ErrorContains(t, err, "no model path configured")
		assert.Nil(t, p.glr)
	})

	t.Run("real checkpoints with GLiREL load once and are reused on a second call", func(t *testing.T) {
		dir := requireCheckpoint(t)
		glrDir := requireGlirelCheckpoint(t)

		p := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
		p.RelationModelPath = glrDir
		defer p.Close()

		require.NoError(t, p.Load())
		require.NotNil(t, p.glr)
		glrFirst := p.glr

		require.NoError(t, p.Load())
		assert.Same(t, glrFirst, p.glr)
	})

	t.Run("synthetic checkpoints with GLiREL load once and are reused", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		p.RelationModelPath = synthGlirelDir(t)
		defer p.Close()
		require.NoError(t, p.Load())
		glr := p.glr
		require.NotNil(t, glr)
		require.NoError(t, p.Load())
		assert.Same(t, glr, p.glr)
	})

	t.Run("relation dir without glirel_extra_config.json wraps the load error", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		p.RelationModelPath = t.TempDir()
		defer p.Close()
		err := p.Load()
		assert.ErrorContains(t, err, "load GLiREL relation model")
		assert.Nil(t, p.glr)
	})
}

func TestExtractPipeline_CreateExtraction(t *testing.T) {
	ctx := context.Background()

	t.Run("no texts errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateExtraction(ctx, ExtractInput{Labels: []string{"person"}})
		assert.ErrorContains(t, err, "no texts given")
	})

	t.Run("empty text errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{"a", ""}, Labels: []string{"person"}})
		assert.ErrorContains(t, err, "text 1: empty text")
	})

	t.Run("no labels errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{"hello"}})
		assert.ErrorContains(t, err, "no labels given")
	})

	t.Run("unset model path surfaces Load's error", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{"hello"}, Labels: []string{"person"}})
		assert.ErrorContains(t, err, "no model path configured")
	})

	t.Run("synthetic checkpoint: entities index into the returned words", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		res, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{"hello world foo"}, Labels: []string{"person"}, Threshold: 1e-9})
		require.NoError(t, err)
		require.Len(t, res, 1)
		out := res[0]
		assert.Equal(t, []string{"hello", "world", "foo"}, out.Words)
		assert.NotEmpty(t, out.Entities)
		for _, e := range out.Entities {
			assert.GreaterOrEqual(t, e.Start, 0)
			assert.LessOrEqual(t, e.End, 2)
			assert.LessOrEqual(t, e.Start, e.End)
			assert.Equal(t, "person", e.Label)
		}
		assert.Nil(t, out.Relations)
	})

	t.Run("synthetic checkpoint: results are in the order of the texts", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		texts := []string{"a much longer text with many words", "short one"}
		res, err := p.CreateExtraction(ctx, ExtractInput{Texts: texts, Labels: []string{"person"}, Threshold: 1e-9})
		require.NoError(t, err)
		require.Len(t, res, 2)
		assert.Equal(t, []string{"a", "much", "longer", "text", "with", "many", "words"}, res[0].Words)
		assert.Equal(t, []string{"short", "one"}, res[1].Words)
	})

	t.Run("synthetic checkpoint: threshold above 1 yields no entities", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		res, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{"hello world"}, Labels: []string{"person"}, Threshold: 2})
		require.NoError(t, err)
		assert.Empty(t, res[0].Entities)
	})

	t.Run("synthetic checkpoint: cancelled context errors after loading", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		_, err := p.CreateExtraction(cctx, ExtractInput{Texts: []string{"hello world"}, Labels: []string{"person"}})
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("synthetic checkpoint: relations via GLiNER prompting need no relation model", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		res, err := p.CreateExtraction(ctx, ExtractInput{
			Texts: []string{"hello world foo"}, Labels: []string{"person"}, Threshold: 1e-9,
			Relations: []string{"in"}, RelationThreshold: 1e-9,
		})
		require.NoError(t, err)
		out := res[0]
		assert.Nil(t, p.glr)
		for _, r := range out.Relations {
			assert.Equal(t, "in", r.Relation)
			assert.Equal(t, r.Source, entityText(out.Words, out.Entities[r.HeadIdx]))
			assert.Equal(t, r.Target, entityText(out.Words, out.Entities[r.TailIdx]))
		}
	})

	t.Run("synthetic checkpoint: relations via GLiREL index the entities", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		p.RelationModelPath = synthGlirelDir(t)
		defer p.Close()
		res, err := p.CreateExtraction(ctx, ExtractInput{
			Texts: []string{"hello world foo bar"}, Labels: []string{"person"}, Threshold: 1e-9,
			Relations: []string{"in"}, RelationThreshold: 1e-9,
		})
		require.NoError(t, err)
		assert.NotNil(t, p.glr)
		for _, r := range res[0].Relations {
			assert.Less(t, r.HeadIdx, len(res[0].Entities))
			assert.Less(t, r.TailIdx, len(res[0].Entities))
		}
	})

	t.Run("broken relation model path surfaces the load error", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		p.RelationModelPath = t.TempDir()
		defer p.Close()
		_, err := p.CreateExtraction(ctx, ExtractInput{
			Texts: []string{"hello world foo bar"}, Labels: []string{"person"}, Threshold: 1e-9,
			Relations: []string{"in"},
		})
		assert.ErrorContains(t, err, "load GLiREL relation model")
	})

	t.Run("real checkpoint", checkCreateExtractionRealCheckpoint)
}

func TestExtractPipeline_promptRelations(t *testing.T) {
	t.Run("keeps only relations whose ends are entities of the text", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		require.NoError(t, p.Load())
		in := ExtractInput{Texts: []string{"hello world foo"}, Labels: []string{"person"}, Relations: []string{"in"}}
		res := []ExtractResult{{Words: []string{"hello", "world", "foo"}, Entities: []EntitySpan{{Start: 0, End: 0, Label: "person"}}}}
		out, err := p.promptRelations(context.Background(), in, 1e-9, 1e-9, res)
		require.NoError(t, err)
		for _, r := range out[0].Relations {
			assert.Equal(t, "hello", r.Source)
			assert.Equal(t, "hello", r.Target)
			assert.Zero(t, r.HeadIdx)
			assert.Zero(t, r.TailIdx)
		}
	})

	t.Run("a cancelled context errors", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		defer p.Close()
		require.NoError(t, p.Load())
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.promptRelations(ctx, ExtractInput{Texts: []string{"hello"}}, 0.5, 0.5, make([]ExtractResult, 1))
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func checkCreateExtractionRealCheckpoint(t *testing.T) {
	dir := requireCheckpoint(t)
	ref := loadFullRef(t, dir)

	p := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
	defer p.Close()

	t.Run("successful run with default threshold returns entities and the split words", func(t *testing.T) {
		res, err := p.CreateExtraction(context.Background(), ExtractInput{Texts: []string{ref.Text}, Labels: ref.Labels, Threshold: 0})
		require.NoError(t, err)
		out := res[0]
		assert.NotEmpty(t, out.Words)
		assert.Len(t, out.Entities, len(ref.Entities))
		assert.Nil(t, out.Relations)
	})

	t.Run("cancelled context errors once the model is already loaded", func(t *testing.T) {
		require.NoError(t, p.Load())
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{ref.Text}, Labels: ref.Labels})
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("relations via GLiNER's own prompting trick (no RelationModelPath set)", func(t *testing.T) {
		_, err := p.CreateExtraction(context.Background(), ExtractInput{
			Texts:             []string{ref.Text},
			Labels:            ref.Labels,
			Threshold:         0.3,
			Relations:         []string{"located in"},
			RelationThreshold: 0,
		})
		require.NoError(t, err)
	})

	t.Run("relations via a real GLiREL checkpoint when RelationModelPath is set", func(t *testing.T) {
		glrDir := requireGlirelCheckpoint(t)
		p2 := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
		p2.RelationModelPath = glrDir
		defer p2.Close()

		_, err := p2.CreateExtraction(context.Background(), ExtractInput{
			Texts:             []string{ref.Text},
			Labels:            ref.Labels,
			Threshold:         0.3,
			Relations:         []string{"located in"},
			RelationThreshold: 0,
		})
		require.NoError(t, err)
		require.NotNil(t, p2.glr)
	})
}

func TestExtractPipeline_Close(t *testing.T) {
	t.Run("never-loaded pipeline closes cleanly", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, "/never/loaded")
		assert.NoError(t, p.Close())
		assert.NoError(t, p.Close())
	})

	t.Run("real checkpoint: close clears every loaded field and is idempotent", func(t *testing.T) {
		dir := requireCheckpoint(t)
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
		require.NoError(t, p.Load())
		require.NotNil(t, p.gln)

		require.NoError(t, p.Close())
		assert.Nil(t, p.g)
		assert.Nil(t, p.gln)
		assert.Nil(t, p.glr)

		assert.NoError(t, p.Close())
	})

	t.Run("real checkpoint with GLiREL also loaded: close clears glr too", func(t *testing.T) {
		dir := requireCheckpoint(t)
		glrDir := requireGlirelCheckpoint(t)
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, dir)
		p.RelationModelPath = glrDir
		require.NoError(t, p.Load())
		require.NotNil(t, p.glr)

		require.NoError(t, p.Close())
		assert.Nil(t, p.glr)
		assert.Nil(t, p.gln)
		assert.Nil(t, p.g)
	})

	t.Run("synthetic checkpoints: close releases GLiNER and GLiREL and is idempotent", func(t *testing.T) {
		p := NewExtractPipeline(gpuer.PLATFORM_CPU, synthGlinerDir(t))
		p.RelationModelPath = synthGlirelDir(t)
		require.NoError(t, p.Load())
		require.NotNil(t, p.glr)
		require.NotNil(t, p.gln)

		require.NoError(t, p.Close())
		assert.Nil(t, p.glr)
		assert.Nil(t, p.gln)
		assert.Nil(t, p.g)
		assert.NoError(t, p.Close())
	})
}
