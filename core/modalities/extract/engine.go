// Package extract is Phase 3 of the ranking/extraction/embedding plan
// (modalities/encoder: Phase 0 foundation; modalities/embed: Phase 1;
// modalities/rerank: Phase 2): GLiNER-style zero-shot entity extraction on
// top of the DeBERTa-v3 disentangled-attention foundation. Ported from the
// real gliner Python package's UniEncoderSpanModel inference path
// (github.com/urchade/GLiNER) -- prompt construction with <<ENT>>/<<SEP>>
// marker tokens, whitespace+punctuation word splitting, first-subtoken
// word pooling, a bidirectional LSTM, SpanMarkerV0 span representations, a
// prompt MLP, dot-product span-vs-label scoring, and sigmoid+threshold+
// greedy-NMS decoding -- see model.go, load.go, lstm.go, spanrep.go, and
// decode.go for each stage, and predict_test.go for validation against a
// real checkpoint's own captured intermediates at every stage, not just
// final output.
package extract

import (
	"context"
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// ExtractInput requests entity extraction for Texts against Labels
// (arbitrary user-specified entity type names -- GLiNER's zero-shot
// premise, no fixed label vocabulary), one label set for every text.
// Threshold defaults to 0.5 (the library's own default) when zero. When
// Relations is non-empty, the results also hold edges between the extracted
// entities for each given relation type, using RelationThreshold (also
// defaulting to 0.5) -- via a real GLiREL checkpoint when
// ExtractPipeline.RelationModelPath is set, or GLiNER's own two-stage
// prompting trick otherwise (see relations.go and glirel_predict.go's doc
// comments for the difference). Batch tunes the packed batches.
type ExtractInput struct {
	Texts             []string
	Labels            []string
	Threshold         float32
	Relations         []string
	RelationThreshold float32
	Batch             BatchOptions
}

// ExtractResult holds decoded entities (nodes) plus the whitespace-split
// words they index into (so a caller can reconstruct entity text or
// character offsets without re-implementing this package's word
// splitter), and any decoded relations (edges) when ExtractInput.Relations
// was given.
type ExtractResult struct {
	Entities  []EntitySpan
	Words     []string
	Relations []Relation
}

// ExtractPipeline loads a GLiNER checkpoint and, when RelationModelPath is
// set, a GLiREL checkpoint beside it that scores the relations instead of
// GLiNER's own prompting trick; it serves CreateExtraction.
type ExtractPipeline struct {
	Platform          gpuer.Platform
	ModelPath         string
	RelationModelPath string

	g   *gpuer.Gpuer
	gln *LoadedGliner
	glr *LoadedGlirel
}

// NewExtractPipeline is the pipeline of the GLiNER checkpoint at modelPath on
// platform; it loads nothing until Load or the first CreateExtraction.
func NewExtractPipeline(platform gpuer.Platform, modelPath string) *ExtractPipeline {
	return &ExtractPipeline{Platform: platform, ModelPath: modelPath}
}

// Load loads the GLiNER checkpoint and, with RelationModelPath, the GLiREL
// checkpoint on the same device. What is loaded stays, so a second Load does
// nothing; a failed GLiNER load leaves nothing loaded.
func (p *ExtractPipeline) Load() error {
	if p.gln == nil {
		if p.ModelPath == "" {
			return fmt.Errorf("extract: no model path configured")
		}
		g, err := gpuer.New(p.Platform)
		if err != nil {
			return fmt.Errorf("extract: initialize platform %s: %w", p.Platform, err)
		}
		if g == nil || g.Driver == nil {
			return fmt.Errorf("extract: platform %s produced no usable driver", p.Platform)
		}
		gln, err := LoadGliner(backend.DriverContext{Driver: g.Driver}, g.Engine, p.ModelPath)
		if err != nil {
			_ = g.Close()
			return err
		}
		p.g = g
		p.gln = gln
	}
	if p.RelationModelPath == "" || p.glr != nil {
		return nil
	}
	glr, err := LoadGlirel(backend.DriverContext{Driver: p.g.Driver}, p.g.Engine, p.RelationModelPath)
	if err != nil {
		return fmt.Errorf("extract: load GLiREL relation model: %w", err)
	}
	p.glr = glr
	return nil
}

// CreateExtraction extracts the entities of every text and, with
// in.Relations, the relations between them. Texts are packed into
// padding-free batches sorted by length (see batch.go); one text is a batch
// of one. Results are index-aligned with in.Texts, and every relation's
// HeadIdx/TailIdx index its result's Entities. Platform-neutral: every
// operation is a backend.MathEngine operation (cpu, rocm, cuda, metal).
func (p *ExtractPipeline) CreateExtraction(ctx context.Context, in ExtractInput) ([]ExtractResult, error) {
	if len(in.Texts) == 0 {
		return nil, fmt.Errorf("extract: no texts given")
	}
	for i, t := range in.Texts {
		if t == "" {
			return nil, fmt.Errorf("extract: text %d: empty text", i)
		}
	}
	if len(in.Labels) == 0 {
		return nil, fmt.Errorf("extract: no labels given")
	}
	thr := in.Threshold
	if thr == 0 {
		thr = 0.5
	}
	if err := p.Load(); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ents, words, err := p.gln.ExtractEntitiesMany(in.Texts, in.Labels, thr, in.Batch)
	if err != nil {
		return nil, err
	}
	res := make([]ExtractResult, len(in.Texts))
	for i := range res {
		res[i] = ExtractResult{Entities: ents[i], Words: words[i]}
	}
	if len(in.Relations) == 0 {
		return res, nil
	}
	rthr := in.RelationThreshold
	if rthr == 0 {
		rthr = 0.5
	}
	if p.glr == nil {
		return p.promptRelations(ctx, in, thr, rthr, res)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	items := make([]RelInput, len(in.Texts))
	for i, t := range in.Texts {
		refs := make([]EntityRef, len(ents[i]))
		for k, e := range ents[i] {
			refs[k] = EntityRef{Start: e.Start, End: e.End, Text: entityText(words[i], e)}
		}
		items[i] = RelInput{Text: t, Entities: refs}
	}
	rels, err := p.glr.ExtractRelationsMany(items, in.Relations, rthr, in.Batch)
	if err != nil {
		return nil, err
	}
	for i := range res {
		res[i].Relations = rels[i]
	}
	return res, nil
}

// promptRelations fills the relations of res with GLiNER's own prompting
// trick, one text at a time. That trick names a relation's ends by their
// text only, so each end is matched to the first entity of the result with
// that text; a relation whose target is no entity of the text is dropped,
// since a relation names its ends by entity.
func (p *ExtractPipeline) promptRelations(ctx context.Context, in ExtractInput, thr, rthr float32, res []ExtractResult) ([]ExtractResult, error) {
	for i, t := range in.Texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rels, err := p.gln.ExtractRelations(t, in.Labels, in.Relations, thr, rthr)
		if err != nil {
			return nil, err
		}
		index := map[string]int{}
		for k := len(res[i].Entities) - 1; k >= 0; k-- {
			index[entityText(res[i].Words, res[i].Entities[k])] = k
		}
		for _, r := range rels {
			head, okHead := index[r.Source]
			tail, okTail := index[r.Target]
			if !okHead || !okTail {
				continue
			}
			r.HeadIdx, r.TailIdx = head, tail
			res[i].Relations = append(res[i].Relations, r)
		}
	}
	return res, nil
}

// Close frees both checkpoints and the device; a second Close does nothing.
func (p *ExtractPipeline) Close() error {
	if p.glr != nil {
		p.glr.Close()
		p.glr = nil
	}
	if p.gln != nil {
		p.gln.Close()
		p.gln = nil
	}
	if p.g != nil {
		err := p.g.Close()
		p.g = nil
		return err
	}
	return nil
}
