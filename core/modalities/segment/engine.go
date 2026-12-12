package segment

import (
	"context"
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

// SegmentInput requests sentence segmentation for Text. Threshold defaults
// to DEFAULT_THRESHOLD when zero.
type SegmentInput struct {
	Text      string
	Threshold float32
}

// SegmentResult holds the decoded sentences, in order.
type SegmentResult struct {
	Sentences []Sentence
}

// SegmentPipeline loads a SaT checkpoint and serves CreateSegmentation,
// matching modalities/extract's ExtractPipeline and modalities/embed's
// EmbedPipeline conventions.
type SegmentPipeline struct {
	Platform  gpuer.Platform
	ModelPath string

	g *gpuer.Gpuer
	s *LoadedSegment
}

// NewSegmentPipeline is the pipeline of the SaT checkpoint at modelPath on
// platform; it loads nothing until Load or the first CreateSegmentation.
func NewSegmentPipeline(platform gpuer.Platform, modelPath string) *SegmentPipeline {
	return &SegmentPipeline{Platform: platform, ModelPath: modelPath}
}

// Load loads the checkpoint on the device; a loaded checkpoint stays, so a
// second Load does nothing, and a failed one leaves nothing loaded.
func (p *SegmentPipeline) Load() error {
	if p.s != nil {
		return nil
	}
	if p.ModelPath == "" {
		return fmt.Errorf("segment: no model path configured")
	}

	g, err := gpuer.New(p.Platform)
	if err != nil {
		return fmt.Errorf("segment: initialize platform %s: %w", p.Platform, err)
	}
	if g == nil || g.Driver == nil {
		return fmt.Errorf("segment: platform %s produced no usable driver", p.Platform)
	}

	ctx := backend.DriverContext{Driver: g.Driver}
	s, err := LoadSegment(ctx, g.Engine, p.ModelPath)
	if err != nil {
		_ = g.Close()
		return err
	}

	p.g = g
	p.s = s
	return nil
}

// CreateSegmentation splits in.Text into sentences, loading the checkpoint
// first if Load has not.
func (p *SegmentPipeline) CreateSegmentation(ctx context.Context, in SegmentInput) (SegmentResult, error) {
	if in.Text == "" {
		return SegmentResult{}, fmt.Errorf("segment: empty text")
	}
	threshold := in.Threshold
	if threshold == 0 {
		threshold = DEFAULT_THRESHOLD
	}

	if err := p.Load(); err != nil {
		return SegmentResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return SegmentResult{}, err
	}

	sentences, err := p.s.Split(in.Text, threshold)
	if err != nil {
		return SegmentResult{}, err
	}
	return SegmentResult{Sentences: sentences}, nil
}

// Close frees the checkpoint and the device; a second Close does nothing.
func (p *SegmentPipeline) Close() error {
	if p.s != nil {
		p.s.Close()
		p.s = nil
	}
	if p.g != nil {
		err := p.g.Close()
		p.g = nil
		return err
	}
	return nil
}
