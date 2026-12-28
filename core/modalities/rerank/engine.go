// Package rerank is Phase 2 of the ranking/extraction/embedding plan (see
// modalities/encoder's package doc for Phase 0, modalities/embed for Phase
// 1): a cross-encoder reranker AND a single-input classifier, both loaded
// as a bidirectional-encoder checkpoint (modalities/encoder) plus a linear
// classification head (encoder.ClassifierHead) on top of the [CLS] token's
// pooled hidden state -- the same shape transformers.BertForSequenceClassification
// uses. A pair input ([CLS] query [SEP] doc [SEP], num_labels=1) is
// reranking; a single input ([CLS] text [SEP], num_labels>=1) is
// classification, e.g. a command-safety/guard checkpoint. Both are the same
// head on the same foundation, differing only in whether EncodePairIDs or
// EncodeSingleIDs is used and in how many logits come out.
//
// Until Round 3 (2026-09-06) this package returned a string-length
// heuristic dressed up as cross-encoder output; from then until this round
// it returned ErrNotImplemented rather than degrade silently again (see
// git history / TASKS.md for that reasoning). This is the real
// implementation: see engine_test.go for its floating-point-precision
// validation against a real cross-encoder checkpoint
// (cross-encoder/ms-marco-MiniLM-L6-v2) and a real PyTorch reference.
package rerank

import (
	"context"
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// RerankResult contains scoring for a document relative to a search query.
type RerankResult struct {
	Document string
	Score    float32
	Index    int // the document's position in the original input list
}

// RerankInput represents input query and document list.
type RerankInput struct {
	Query     string
	Documents []string
}

// ClassifyInput is a single-input classification request (e.g. "is this
// shell command safe to run?"), as opposed to RerankInput's pair-input
// relevance scoring.
type ClassifyInput struct {
	Text string
}

// ClassifyResult holds the raw (no softmax/sigmoid applied) logits from the
// classification head, one per label the checkpoint was trained with.
type ClassifyResult struct {
	Logits []float32
}

// RerankPipeline loads a bidirectional-encoder checkpoint with a
// sequence-classification head (modalities/encoder + encoder.ClassifierHead)
// and serves both CreateRanking and CreateClassification.
type RerankPipeline struct {
	Platform  gpuer.Platform
	ModelPath string

	g     *gpuer.Gpuer
	model *encoder.LoadedModel
	head  *encoder.ClassifierHead
}

// NewRerankPipeline is the pipeline of the cross-encoder checkpoint at
// modelPath on platform; it loads nothing until Load or the first call.
func NewRerankPipeline(platform gpuer.Platform, modelPath string) *RerankPipeline {
	return &RerankPipeline{Platform: platform, ModelPath: modelPath}
}

// Load loads the encoder and its classification head on the device; a loaded
// checkpoint stays, so a second Load does nothing, and a failed one leaves
// nothing loaded.
func (p *RerankPipeline) Load() error {
	if p.model != nil {
		return nil
	}
	if p.ModelPath == "" {
		return fmt.Errorf("rerank: no model path configured")
	}

	g, err := gpuer.New(p.Platform)
	if err != nil {
		return fmt.Errorf("rerank: initialize platform %s: %w", p.Platform, err)
	}
	if g == nil || g.Driver == nil {
		return fmt.Errorf("rerank: platform %s produced no usable driver", p.Platform)
	}

	ctx := backend.DriverContext{Driver: g.Driver}
	model, extractor, closeFn, err := encoder.LoadFromHFDirectory(ctx, g.Engine, p.ModelPath, nil)
	if err != nil {
		_ = g.Close()
		return err
	}
	head, err := encoder.LoadClassifierHead(g.Driver, extractor, model.HiddenDim())
	_ = closeFn()
	if err != nil {
		model.Close()
		_ = g.Close()
		return fmt.Errorf("rerank: %w (this checkpoint may be a plain embedder with no classification head -- see modalities/embed for that case)", err)
	}

	p.g = g
	p.model = model
	p.head = head
	return nil
}

// scoreLogits runs one encoded input through the encoder, the pooler and the
// head and reads the logits back.
func (p *RerankPipeline) scoreLogits(tokenIDs, tokenTypeIDs []int32) ([]float32, error) {
	dCLS, err := p.model.CLSHiddenDevice(tokenIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}
	dPooled, err := p.model.PoolerDevice(dCLS)
	if err != nil {
		return nil, err
	}
	dLogits, err := p.head.ApplyDevice(p.model.Ctx(), p.model.Engine(), dPooled)
	if err != nil {
		return nil, err
	}
	defer func() { _ = p.model.Driver().Free(dLogits) }()

	logits := make([]float32, p.head.NumLabels)
	if err := backend.ReadSlice(p.model.Driver(), dLogits, logits); err != nil {
		return nil, err
	}
	return logits, nil
}

// rerank scores every document against the query on the loaded checkpoint,
// best first.
func (p *RerankPipeline) rerank(in RerankInput) ([]RerankResult, error) {
	if in.Query == "" {
		return nil, fmt.Errorf("rerank: empty query")
	}
	if len(in.Documents) == 0 {
		return nil, fmt.Errorf("rerank: no documents")
	}
	if p.head.NumLabels != 1 {
		return nil, fmt.Errorf("rerank: checkpoint has %d output labels, expected 1 (a relevance-scoring cross-encoder) -- use CreateClassification for a multi-label classifier", p.head.NumLabels)
	}

	results := make([]RerankResult, len(in.Documents))
	for i, doc := range in.Documents {
		tokenIDs, typeIDs, err := p.model.EncodePairIDs(in.Query, doc)
		if err != nil {
			return nil, fmt.Errorf("rerank: document %d: %w", i, err)
		}
		logits, err := p.scoreLogits(tokenIDs, typeIDs)
		if err != nil {
			return nil, fmt.Errorf("rerank: document %d: %w", i, err)
		}
		results[i] = RerankResult{Document: doc, Score: logits[0], Index: i}
	}

	sort.SliceStable(results, func(a, b int) bool { return results[a].Score > results[b].Score })
	return results, nil
}

// classify scores one text on the loaded checkpoint.
func (p *RerankPipeline) classify(in ClassifyInput) (ClassifyResult, error) {
	if in.Text == "" {
		return ClassifyResult{}, fmt.Errorf("rerank: empty text")
	}
	tokenIDs, typeIDs, err := p.model.EncodeSingleIDs(in.Text)
	if err != nil {
		return ClassifyResult{}, fmt.Errorf("rerank: classify: %w", err)
	}
	logits, err := p.scoreLogits(tokenIDs, typeIDs)
	if err != nil {
		return ClassifyResult{}, fmt.Errorf("rerank: classify: %w", err)
	}
	return ClassifyResult{Logits: logits}, nil
}

// CreateRanking scores in.Documents against in.Query, best first, loading the
// checkpoint first if Load has not.
func (p *RerankPipeline) CreateRanking(ctx context.Context, in RerankInput) ([]RerankResult, error) {
	if err := p.Load(); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return p.rerank(in)
}

// CreateClassification returns the label logits of in.Text, loading the
// checkpoint first if Load has not.
func (p *RerankPipeline) CreateClassification(ctx context.Context, in ClassifyInput) (ClassifyResult, error) {
	if err := p.Load(); err != nil {
		return ClassifyResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return ClassifyResult{}, err
	}
	return p.classify(in)
}

// Close frees the head, the encoder and the device; a second Close does
// nothing.
func (p *RerankPipeline) Close() error {
	if p.head != nil {
		p.head.Close()
		p.head = nil
	}
	if p.model != nil {
		p.model.Close()
		p.model = nil
	}
	if p.g != nil {
		err := p.g.Close()
		p.g = nil
		return err
	}
	return nil
}
