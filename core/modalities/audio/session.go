package audio

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/pipeline"
)

// TODO: add comment
func (p *AudioPipeline) NewSession(ctx context.Context, opts ...pipeline.Option) (pipeline.Session[pipeline.AudioChunk], error) {
	if p.Runner == nil {
		return nil, fmt.Errorf("audio runner is nil")
	}
	o := pipeline.DefaultOptions()
	o.Apply(opts...)
	cctx, cancel := context.WithCancel(ctx)
	return &audioSTTSession{p: p, ctx: cctx, cancel: cancel}, nil
}

// audioSTTSession implements pipeline.Session[pipeline.AudioChunk] on top of
// AudioPipeline.CreateTranscription. The Conformer/CTC decoder produces a whole
// transcription in one pass (see AudioChunk's doc comment), so Run emits
// exactly one chunk rather than a stream of deltas.
type audioSTTSession struct {
	p      *AudioPipeline
	ctx    context.Context
	cancel context.CancelFunc
	input  AudioInput
	set    bool
}

// TODO: add comment
func (s *audioSTTSession) Prefill(input any) error {
	inp, err := parseAudioInput(input)
	if err != nil {
		return err
	}
	task := inp.Task
	if task == "" {
		task = s.p.Task
	}
	switch task {
	case "stt", "transcribe", "":
	default:
		return fmt.Errorf("audio session: unknown task %q (only speech-to-text is)", task)
	}
	s.input = inp
	s.set = true
	return nil
}

func (s *audioSTTSession) Run() <-chan pipeline.AudioChunk {
	ch := make(chan pipeline.AudioChunk, 1)
	if !s.set {
		ch <- pipeline.AudioChunk{Done: true, Err: fmt.Errorf("must call Prefill before Run")}
		close(ch)
		return ch
	}
	go func() {
		defer close(ch)
		text, err := s.p.CreateTranscription(s.ctx, s.input)
		if err != nil {
			select {
			case ch <- pipeline.AudioChunk{Done: true, Err: err}:
			case <-s.ctx.Done():
			}
			return
		}
		select {
		case ch <- pipeline.AudioChunk{Text: text, Done: true}:
		case <-s.ctx.Done():
		}
	}()
	return ch
}

func (s *audioSTTSession) Close() error {
	if s.cancel != nil {
		s.cancel()
	}
	return nil
}

var _ pipeline.Pipeline[pipeline.AudioChunk] = (*AudioPipeline)(nil)
