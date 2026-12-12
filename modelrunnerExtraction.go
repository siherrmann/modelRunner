package modelrunner

import (
	"context"
	"fmt"
	"slices"
	"unicode/utf8"

	"github.com/siherrmann/modelrunner/core/modalities/extract"
	"github.com/siherrmann/modelrunner/model"
)

// extractor is a loaded zero-shot extraction model: GLiNER, with a GLiREL
// checkpoint beside it when the model has a RelationPath.
type extractor interface {
	CreateExtraction(ctx context.Context, in extract.ExtractInput) ([]extract.ExtractResult, error)
}

// loadExtraction loads the GLiNER checkpoint at m.Path and, with
// m.RelationPath, the GLiREL checkpoint that scores the relations.
func (mr *ModelRunner) loadExtraction(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := extract.NewExtractPipeline(mr.o.Platform, m.Path)
	p.RelationModelPath = m.RelationPath
	if err := p.Load(); err != nil {
		_ = p.Close()
		return nil, fmt.Errorf("load extraction %s: %w", m.Path, err)
	}
	return p, nil
}

// CreateExtraction finds the entities of every item of e on the model e.Model
// and, with e.Relations, the relations between them: scored by the GLiREL
// checkpoint when the model has one, else by GLiNER's own relation prompting.
// Items come back in their order with their results.
func (mr *ModelRunner) CreateExtraction(ctx context.Context, e *model.ExtractionSet) (*model.ExtractionSet, error) {
	if err := model.Validate(e, model.TAG_CREATE); err != nil {
		return nil, err
	}
	texts := make([]string, len(e.Items))
	for i, it := range e.Items {
		if it.Text == "" {
			return nil, fmt.Errorf("%w: item %d has no text", model.ErrInvalid, i)
		}
		texts[i] = it.Text
	}
	ex, done, err := engineOf[extractor](mr, e.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := ex.CreateExtraction(ctx, extract.ExtractInput{
		Texts:             texts,
		Labels:            e.Labels,
		Threshold:         e.Threshold,
		Relations:         e.Relations,
		RelationThreshold: e.RelationThreshold,
	})
	if err != nil {
		return nil, fmt.Errorf("create extraction on model %q: %w", e.Model, err)
	}
	if len(res) != len(texts) {
		return nil, fmt.Errorf("create extraction on model %q: %d results for %d items", e.Model, len(res), len(texts))
	}
	out := *e
	out.Items = slices.Clone(e.Items)
	for i, r := range res {
		item, err := extraction(texts[i], r)
		if err != nil {
			return nil, fmt.Errorf("create extraction on model %q: item %d: %w", e.Model, i, err)
		}
		out.Items[i] = item
	}
	return &out, nil
}

// extraction is the result r of the engine for text as a model.Extraction:
// the word spans of its entities become byte offsets into text.
func extraction(text string, r extract.ExtractResult) (model.Extraction, error) {
	_, words := extract.WordOffsets(text)
	bytes := runeBytes(text)
	out := model.Extraction{Text: text}
	for _, s := range r.Entities {
		if s.Start < 0 || s.Start > s.End || s.End >= len(words) {
			return model.Extraction{}, fmt.Errorf("entity words [%d,%d] outside the %d words", s.Start, s.End, len(words))
		}
		start, end := bytes[words[s.Start][0]], bytes[words[s.End][1]]
		out.Entities = append(out.Entities, model.Entity{Text: text[start:end], Label: s.Label, Start: start, End: end, Score: s.Score})
	}
	for _, rel := range r.Relations {
		if rel.HeadIdx < 0 || rel.HeadIdx >= len(out.Entities) || rel.TailIdx < 0 || rel.TailIdx >= len(out.Entities) {
			return model.Extraction{}, fmt.Errorf("relation %q between entities %d and %d of %d", rel.Relation, rel.HeadIdx, rel.TailIdx, len(out.Entities))
		}
		out.Relations = append(out.Relations, model.Relation{Head: rel.HeadIdx, Tail: rel.TailIdx, Type: rel.Relation, Score: rel.Score})
	}
	return out, nil
}

// runeBytes maps the index of every code point of s to its byte offset; the
// entry past the last code point is len(s). The extractor counts its word
// offsets in code points.
func runeBytes(s string) []int {
	out := make([]int, 0, utf8.RuneCountInString(s)+1)
	for i := range s {
		out = append(out, i)
	}
	return append(out, len(s))
}
