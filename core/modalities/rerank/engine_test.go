package rerank

import (
	"context"
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

type pairRef struct {
	InputIDs     []int     `json:"input_ids"`
	TokenTypeIDs []int     `json:"token_type_ids"`
	Logit        []float64 `json:"logit"`
}

type referenceScores struct {
	Query         string  `json:"query"`
	DocRelevant   string  `json:"doc_relevant"`
	DocIrrelevant string  `json:"doc_irrelevant"`
	Relevant      pairRef `json:"relevant"`
	Irrelevant    pairRef `json:"irrelevant"`
}

// requireCheckpoint returns the ms-marco-MiniLM-L6-v2 cross-encoder of the repository's .cache folder. It skips unless
// CODER_E2E=1 (a real checkpoint is loaded) and when the checkpoint is missing.
func requireCheckpoint(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	const dir = "../../../.cache/grapher-models/ms-marco-MiniLM-L6-v2"
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no checkpoint at %s: %v", dir, err)
	}
	return dir
}
func TestNewRerankPipeline(t *testing.T) {
	p := NewRerankPipeline(gpuer.PLATFORM_CPU, "some/dir")
	require.NotNil(t, p)
	assert.Equal(t, gpuer.PLATFORM_CPU, p.Platform)
	assert.Equal(t, "some/dir", p.ModelPath)
}

func TestRerankPipeline_Load(t *testing.T) {
	t.Run("no model path", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, "")
		assert.ErrorContains(t, p.Load(), "no model path")
	})
	t.Run("nonexistent directory", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, t.TempDir()+"/missing")
		defer p.Close()
		assert.Error(t, p.Load())
		assert.Nil(t, p.model)
	})
	t.Run("real checkpoint loads once", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		require.NoError(t, p.Load())
		first := p.model
		require.NotNil(t, first)
		require.NoError(t, p.Load())
		assert.Same(t, first, p.model)
	})
	t.Run("unsupported platform errors", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.Platform(99), "some/dir")
		assert.ErrorContains(t, p.Load(), "initialize platform")
		assert.Nil(t, p.model)
	})
	t.Run("synthetic checkpoint loads once", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 1))
		defer p.Close()
		require.NoError(t, p.Load())
		first := p.model
		require.NotNil(t, first)
		require.NotNil(t, p.head)
		assert.Equal(t, 1, p.head.NumLabels)
		require.NoError(t, p.Load())
		assert.Same(t, first, p.model)
	})
	t.Run("checkpoint without a classification head errors and loads nothing", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 0))
		defer p.Close()
		err := p.Load()
		assert.ErrorContains(t, err, "plain embedder")
		assert.Nil(t, p.model)
		assert.Nil(t, p.head)
		assert.Nil(t, p.g)
	})
}

func TestRerankPipeline_scoreLogits(t *testing.T) {
	t.Run("synthetic checkpoint returns NumLabels logits", func(t *testing.T) {
		for _, n := range []int{1, 3} {
			p := loadedSynthPipeline(t, n)
			ids, types, err := p.model.EncodePairIDs("hello", "world")
			require.NoError(t, err)
			logits, err := p.scoreLogits(ids, types)
			require.NoError(t, err)
			assert.Len(t, logits, n)
		}
	})
	t.Run("input longer than the position table errors", func(t *testing.T) {
		p := loadedSynthPipeline(t, 1)
		ids, types, err := p.model.EncodeSingleIDs(longText)
		require.NoError(t, err)
		_, err = p.scoreLogits(ids, types)
		assert.Error(t, err)
	})
	t.Run("real checkpoint returns NumLabels logits", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		require.NoError(t, p.Load())
		ids, types, err := p.model.EncodePairIDs("query", "document")
		require.NoError(t, err)
		logits, err := p.scoreLogits(ids, types)
		require.NoError(t, err)
		assert.Len(t, logits, p.head.NumLabels)
	})
}

func TestRerankPipeline_rerank(t *testing.T) {
	t.Run("empty query", func(t *testing.T) {
		p := &RerankPipeline{}
		_, err := p.rerank(RerankInput{Documents: []string{"x"}})
		assert.ErrorContains(t, err, "empty query")
	})
	t.Run("no documents", func(t *testing.T) {
		p := &RerankPipeline{}
		_, err := p.rerank(RerankInput{Query: "q"})
		assert.ErrorContains(t, err, "no documents")
	})
	t.Run("multi-label head rejected", func(t *testing.T) {
		p := &RerankPipeline{head: &encoder.ClassifierHead{NumLabels: 3}}
		_, err := p.rerank(RerankInput{Query: "q", Documents: []string{"d"}})
		assert.ErrorContains(t, err, "3 output labels")
	})
	t.Run("synthetic checkpoint ranks every document best first", func(t *testing.T) {
		p := loadedSynthPipeline(t, 1)
		docs := []string{"hello", "world foo", "bar the a", "an"}
		results, err := p.rerank(RerankInput{Query: "hello world", Documents: docs})
		require.NoError(t, err)
		require.Len(t, results, len(docs))
		seen := map[int]bool{}
		for i, r := range results {
			assert.Equal(t, docs[r.Index], r.Document)
			seen[r.Index] = true
			if i > 0 {
				assert.GreaterOrEqual(t, results[i-1].Score, r.Score)
			}
		}
		assert.Len(t, seen, len(docs))
	})
	t.Run("same input scores the same", func(t *testing.T) {
		p := loadedSynthPipeline(t, 1)
		a, err := p.rerank(RerankInput{Query: "hello", Documents: []string{"world"}})
		require.NoError(t, err)
		b, err := p.rerank(RerankInput{Query: "hello", Documents: []string{"world"}})
		require.NoError(t, err)
		assert.Equal(t, a[0].Score, b[0].Score)
	})
	t.Run("document too long for the checkpoint errors with its index", func(t *testing.T) {
		p := loadedSynthPipeline(t, 1)
		_, err := p.rerank(RerankInput{Query: "hello", Documents: []string{"world", longText}})
		assert.ErrorContains(t, err, "document 1")
	})
	t.Run("real checkpoint matches PyTorch reference", func(t *testing.T) {
		dir := requireCheckpoint(t)
		refBytes, err := os.ReadFile(dir + "/reference_scores.json")
		if err != nil {
			t.Skip("skipping: no reference_scores.json")
		}
		var ref referenceScores
		require.NoError(t, json.Unmarshal(refBytes, &ref))

		p := NewRerankPipeline(gpuer.PLATFORM_CPU, dir)
		defer p.Close()
		require.NoError(t, p.Load())
		res, err := p.rerank(RerankInput{
			Query:     ref.Query,
			Documents: []string{ref.DocIrrelevant, ref.DocRelevant},
		})
		require.NoError(t, err)
		results := res
		require.Len(t, results, 2)
		assert.Equal(t, ref.DocRelevant, results[0].Document)
		assert.Equal(t, 1, results[0].Index)
		assert.Equal(t, ref.DocIrrelevant, results[1].Document)
		assert.InDelta(t, float32(ref.Relevant.Logit[0]), results[0].Score, 1e-2)
		assert.InDelta(t, float32(ref.Irrelevant.Logit[0]), results[1].Score, 1e-2)
	})
}

func TestRerankPipeline_classify(t *testing.T) {
	t.Run("empty text", func(t *testing.T) {
		p := &RerankPipeline{}
		_, err := p.classify(ClassifyInput{})
		assert.ErrorContains(t, err, "empty text")
	})
	t.Run("synthetic checkpoint returns one logit per label", func(t *testing.T) {
		p := loadedSynthPipeline(t, 3)
		res, err := p.classify(ClassifyInput{Text: "hello world"})
		require.NoError(t, err)
		assert.Len(t, res.Logits, 3)
	})
	t.Run("text too long for the checkpoint errors", func(t *testing.T) {
		p := loadedSynthPipeline(t, 3)
		_, err := p.classify(ClassifyInput{Text: longText})
		assert.ErrorContains(t, err, "classify")
	})
	t.Run("real checkpoint returns logits", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		require.NoError(t, p.Load())
		res, err := p.classify(ClassifyInput{Text: "hello world"})
		require.NoError(t, err)
		assert.Len(t, res.Logits, p.head.NumLabels)
	})
}

func TestRerankPipeline_CreateRanking(t *testing.T) {
	t.Run("no model path", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateRanking(context.Background(), RerankInput{Query: "q", Documents: []string{"d"}})
		assert.ErrorContains(t, err, "no model path")
	})
	t.Run("synthetic checkpoint loads on first call and ranks", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 1))
		defer p.Close()
		res, err := p.CreateRanking(context.Background(), RerankInput{Query: "hello", Documents: []string{"world", "foo"}})
		require.NoError(t, err)
		assert.Len(t, res, 2)
		assert.NotNil(t, p.model)
	})
	t.Run("synthetic checkpoint with a cancelled context errors after loading", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 1))
		defer p.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.CreateRanking(ctx, RerankInput{Query: "q", Documents: []string{"d"}})
		assert.ErrorIs(t, err, context.Canceled)
		assert.NotNil(t, p.model)
	})
	t.Run("synthetic multi-label checkpoint is rejected for ranking", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 2))
		defer p.Close()
		_, err := p.CreateRanking(context.Background(), RerankInput{Query: "hello", Documents: []string{"world"}})
		assert.ErrorContains(t, err, "2 output labels")
	})
	t.Run("empty query", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		_, err := p.CreateRanking(context.Background(), RerankInput{Documents: []string{"x"}})
		assert.Error(t, err)
	})
	t.Run("no documents", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		_, err := p.CreateRanking(context.Background(), RerankInput{Query: "q"})
		assert.Error(t, err)
	})
	t.Run("a cancelled context errors after loading", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.CreateRanking(ctx, RerankInput{Query: "q", Documents: []string{"d"}})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestRerankPipeline_CreateClassification(t *testing.T) {
	t.Run("no model path", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, "")
		_, err := p.CreateClassification(context.Background(), ClassifyInput{Text: "t"})
		assert.ErrorContains(t, err, "no model path")
	})
	t.Run("synthetic checkpoint loads on first call and classifies", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 2))
		defer p.Close()
		res, err := p.CreateClassification(context.Background(), ClassifyInput{Text: "hello world"})
		require.NoError(t, err)
		assert.Len(t, res.Logits, 2)
	})
	t.Run("synthetic checkpoint with a cancelled context errors after loading", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 2))
		defer p.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.CreateClassification(ctx, ClassifyInput{Text: "t"})
		assert.ErrorIs(t, err, context.Canceled)
	})
	t.Run("empty text", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		_, err := p.CreateClassification(context.Background(), ClassifyInput{})
		assert.ErrorContains(t, err, "empty text")
	})
	t.Run("a cancelled context errors after loading", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		defer p.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := p.CreateClassification(ctx, ClassifyInput{Text: "t"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestRerankPipeline_Close(t *testing.T) {
	t.Run("unloaded pipeline", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, "")
		assert.NoError(t, p.Close())
	})
	t.Run("idempotent after load", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, requireCheckpoint(t))
		require.NoError(t, p.Load())
		assert.NoError(t, p.Close())
		assert.Nil(t, p.model)
		assert.Nil(t, p.head)
		assert.NoError(t, p.Close())
	})
	t.Run("synthetic checkpoint is idempotent after load", func(t *testing.T) {
		p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, 1))
		require.NoError(t, p.Load())
		assert.NoError(t, p.Close())
		assert.Nil(t, p.model)
		assert.Nil(t, p.head)
		assert.Nil(t, p.g)
		assert.NoError(t, p.Close())
	})
}
