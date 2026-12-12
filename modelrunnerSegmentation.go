package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/segment"
	"github.com/siherrmann/modelrunner/model"
)

// segmenter is a loaded sentence segmentation model.
type segmenter interface {
	CreateSegmentation(ctx context.Context, in segment.SegmentInput) (segment.SegmentResult, error)
}

// loadSegmentation loads the SaT checkpoint at m.Path.
func (mr *ModelRunner) loadSegmentation(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := segment.NewSegmentPipeline(mr.o.Platform, m.Path)
	if err := p.Load(); err != nil {
		return nil, fmt.Errorf("load segmentation %s: %w", m.Path, err)
	}
	return p, nil
}

// CreateSegmentation splits the text of s into sentences on the model
// s.Model.
func (mr *ModelRunner) CreateSegmentation(ctx context.Context, s *model.Segmentation) (*model.Segmentation, error) {
	if err := model.Validate(s, model.TAG_CREATE); err != nil {
		return nil, err
	}
	sg, done, err := engineOf[segmenter](mr, s.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := sg.CreateSegmentation(ctx, segment.SegmentInput{Text: s.Text, Threshold: s.Threshold})
	if err != nil {
		return nil, fmt.Errorf("create segmentation on model %q: %w", s.Model, err)
	}
	out := *s
	out.Sentences = make([]model.Sentence, len(res.Sentences))
	for i, se := range res.Sentences {
		out.Sentences[i] = model.Sentence{Text: se.Text, Start: se.Start, End: se.End}
	}
	return &out, nil
}
