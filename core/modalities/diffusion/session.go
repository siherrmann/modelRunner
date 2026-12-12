package diffusion

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/pipeline"
)

// DiffusionSession implements pipeline.Session[pipeline.ImageStep] for latent diffusion pipelines.
type DiffusionSession struct {
	pipe    *Pipeline
	ctx     context.Context
	cancel  context.CancelFunc
	opts    pipeline.Options
	prompt  string
	genOpts GenerationOptions
}

// TODO: add comment
func (s *DiffusionSession) Prefill(input any) error {
	switch v := input.(type) {
	case string:
		s.prompt = v
		s.genOpts = GenerationOptions{
			Width:         s.opts.Width,
			Height:        s.opts.Height,
			Steps:         s.opts.Steps,
			GuidanceScale: s.opts.GuidanceScale,
			Seed:          s.opts.Seed,
		}
		if s.genOpts.Width <= 0 {
			s.genOpts.Width = 512
		}
		if s.genOpts.Height <= 0 {
			s.genOpts.Height = 512
		}
		if s.genOpts.Steps <= 0 {
			s.genOpts.Steps = 20
		}
		if s.genOpts.GuidanceScale <= 0 {
			s.genOpts.GuidanceScale = 7.5
		}
	case GenerationOptions:
		s.genOpts = v
	default:
		return fmt.Errorf("diffusion session expects string prompt or GenerationOptions, got %T", input)
	}
	return nil
}

// TODO: add comment
func (s *DiffusionSession) Run() <-chan pipeline.ImageStep {
	ch := make(chan pipeline.ImageStep, 16)
	go func() {
		defer close(ch)
		img, err := s.pipe.TextToImage(s.ctx, s.prompt, s.genOpts)
		if err != nil {
			ch <- pipeline.ImageStep{Done: true, Err: err}
			return
		}
		ch <- pipeline.ImageStep{
			Step:       s.genOpts.Steps,
			TotalSteps: s.genOpts.Steps,
			Progress:   1.0,
			Image:      img,
			Done:       true,
		}
	}()
	return ch
}

// TODO: add comment
func (s *DiffusionSession) Close() error {
	s.cancel()
	return nil
}

// Compile-time interface check.
var _ pipeline.Session[pipeline.ImageStep] = (*DiffusionSession)(nil)
