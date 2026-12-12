// Package embed is the first modality built on modelrunner/modalities/encoder's
// bidirectional-encoder foundation (Phase 1 of the ranking/extraction/
// embedding plan -- see modalities/rerank's and modalities/encoder's doc
// comments for the rest of that plan). Unlike modalities/rerank and
// modalities/vlm's VisionPipeline, this is a REAL implementation: it loads
// an actual BERT-family checkpoint and runs it end to end. See
// modalities/encoder/model_test.go for the floating-point-precision
// validation against a real PyTorch model this is built on.
package embed

import (
	"context"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// EmbedInput is one CreateEmbedding call: Texts and Items, one vector each
// (DoLowerCase overrides the checkpoint's own tokenizer_config.json when set,
// for checkpoints that ship without one; it applies when the call loads the
// checkpoint).
type EmbedInput struct {
	Texts       []string
	DoLowerCase *bool
	// Items are EmbeddingGemma 2 inputs (text, code, images, audio, mixed);
	// one embedding per item, after any Texts. BERT-family checkpoints only
	// accept Texts.
	Items []EmbedItem
	// Dim truncates every vector to its first Dim components and normalizes
	// it again (Matryoshka); 0 keeps the full width of the checkpoint.
	Dim int
}

// EmbedResult holds one L2-normalized embedding vector per input text, in
// the same order.
type EmbedResult struct {
	Embeddings [][]float32
	Dim        int
}

// EmbedPipeline loads an embedding checkpoint on first use and embeds with it.
//
//   - EmbeddingGemma 2 (text, code, images, audio, mixed): ONE path on every platform, the batched, packed
//     (length-sorted, padding-free, de-duplicated) forward of gemma2Batch.go; the platform only supplies the math
//     kernels and the GEMM (ROCm, CPU, CUDA; Metal is an open gap and returns an error). See README.md.
//   - BERT-family checkpoints run via encoder.LoadedModel.Embed, one text at a time.
//
// Every output vector is L2-normalized (sentence-transformers' convention, which makes cosine similarity a plain dot
// product).
type EmbedPipeline struct {
	Platform  gpuer.Platform
	ModelPath string

	// MaxBatchTokens is the packed batch size in tokens of the EmbeddingGemma 2 path (0 = 4096; 2048..16384 perform
	// within 10 % on ROCm). An input longer than that gets a batch of its own (up to 32768 tokens per input).
	MaxBatchTokens int
	// LastStats holds the phase timings of the last EmbeddingGemma 2 CreateEmbedding.
	LastStats BatchStats

	g     *gpuer.Gpuer
	model *encoder.LoadedModel
	gemma *gemma2Embedder // set instead of model for EmbeddingGemma 2 checkpoints
}

// NewEmbedPipeline is the pipeline of the embedding checkpoint at modelPath on
// platform; it loads nothing until Load or the first CreateEmbedding.
func NewEmbedPipeline(platform gpuer.Platform, modelPath string) *EmbedPipeline {
	return &EmbedPipeline{Platform: platform, ModelPath: modelPath}
}

// Load loads the checkpoint on the device; doLowerCaseOverride (nil: the
// checkpoint's own setting) forces the lower-casing of a BERT-family
// tokenizer. A loaded checkpoint stays, so a second Load does nothing, and a
// failed one leaves nothing loaded.
func (p *EmbedPipeline) Load(doLowerCaseOverride *bool) error {
	if p.model != nil || p.gemma != nil {
		return nil
	}
	if p.ModelPath == "" {
		return fmt.Errorf("embed: no model path configured")
	}

	g, err := gpuer.New(p.Platform)
	if err != nil {
		return fmt.Errorf("embed: initialize platform %s: %w", p.Platform, err)
	}
	if g == nil || g.Driver == nil {
		return fmt.Errorf("embed: platform %s produced no usable driver", p.Platform)
	}

	if isGemma2Dir(p.ModelPath) {
		ge, err := newGemma2Embedder(g, p.ModelPath)
		if err != nil {
			_ = g.Close()
			return err
		}
		p.g = g
		p.gemma = ge
		return nil
	}

	ctx := backend.DriverContext{Driver: g.Driver}
	model, err := loadCheckpoint(ctx, g.Engine, p.ModelPath, doLowerCaseOverride)
	if err != nil {
		_ = g.Close()
		return err
	}

	p.g = g
	p.model = model
	return nil
}

// CreateEmbedding embeds in.Texts, then in.Items, one L2-normalized vector
// each, loading the checkpoint first if Load has not.
func (p *EmbedPipeline) CreateEmbedding(ctx context.Context, in EmbedInput) (EmbedResult, error) {
	if len(in.Texts) == 0 && len(in.Items) == 0 {
		return EmbedResult{}, fmt.Errorf("embed: no input text")
	}
	if in.Dim < 0 {
		return EmbedResult{}, fmt.Errorf("embed: negative dimension %d", in.Dim)
	}
	if err := p.Load(in.DoLowerCase); err != nil {
		return EmbedResult{}, err
	}
	res, err := p.embed(ctx, in)
	if err != nil || in.Dim == 0 {
		return res, err
	}
	if in.Dim > res.Dim {
		return EmbedResult{}, fmt.Errorf("embed: dimension %d is wider than the %d of the checkpoint", in.Dim, res.Dim)
	}
	for i, v := range res.Embeddings {
		v = v[:in.Dim]
		l2Normalize(v)
		res.Embeddings[i] = v
	}
	res.Dim = in.Dim
	return res, nil
}

// embed runs the loaded checkpoint on in, one L2-normalized vector per text
// and item at the full width.
func (p *EmbedPipeline) embed(ctx context.Context, in EmbedInput) (EmbedResult, error) {

	if p.gemma != nil {
		items := make([]EmbedItem, 0, len(in.Texts)+len(in.Items))
		for _, t := range in.Texts {
			items = append(items, EmbedItem{Text: t})
		}
		items = append(items, in.Items...)
		vecs, st, err := p.gemma.EmbedBatch(ctx, items, p.MaxBatchTokens)
		if err != nil {
			return EmbedResult{}, err
		}
		p.LastStats = st
		return EmbedResult{Embeddings: vecs, Dim: len(vecs[0])}, nil
	}
	if len(in.Items) > 0 {
		return EmbedResult{}, fmt.Errorf("embed: media/EmbedItem inputs need an EmbeddingGemma 2 checkpoint")
	}

	out := make([][]float32, len(in.Texts))
	dim := 0
	for i, t := range in.Texts {
		select {
		case <-ctx.Done():
			return EmbedResult{}, ctx.Err()
		default:
		}
		vec, err := p.model.Embed(t)
		if err != nil {
			return EmbedResult{}, fmt.Errorf("embed: text %d: %w", i, err)
		}
		l2Normalize(vec)
		out[i] = vec
		dim = len(vec)
	}

	return EmbedResult{Embeddings: out, Dim: dim}, nil
}

// l2Normalize scales v to unit length in place; a zero vector stays as it is.
func l2Normalize(v []float32) {
	var sumSq float64
	for _, x := range v {
		sumSq += float64(x) * float64(x)
	}
	if sumSq == 0 {
		return
	}
	norm := float32(math.Sqrt(sumSq))
	for i := range v {
		v[i] /= norm
	}
}

// Close frees the checkpoint and the device; a second Close does nothing.
func (p *EmbedPipeline) Close() error {
	if p.gemma != nil {
		p.gemma.Close()
		p.gemma = nil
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

// Loaded reports that the weights are on the device (they load on Load or the first CreateEmbedding). The VRAM rule of the host (llm.PlanVRAM) asks it to know whether the footprint of this
// model is part of the free memory it measures.
func (p *EmbedPipeline) Loaded() bool { return p.g != nil }
