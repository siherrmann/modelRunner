package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/tts"
	"github.com/siherrmann/modelrunner/model"
)

// speaker is a loaded text-to-speech model.
type speaker interface {
	CreateSpeech(ctx context.Context, text string, o tts.Options) (<-chan tts.AudioChunk, *tts.Result, error)
	SampleRate() int
}

// loadSpeech loads the text-to-speech checkpoint folder at m.Path (Pocket TTS:
// model.safetensors, tokenizer.model and its voices/).
func (mr *ModelRunner) loadSpeech(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s, err := tts.NewSynthesizer(m.Path, mr.o.Platform)
	if err != nil {
		return nil, fmt.Errorf("load speech %s: %w", m.Path, err)
	}
	return s, nil
}

// CreateSpeech speaks the text of s with its voice on the model s.Model and
// returns s with PCM and SampleRate filled; emit (when not nil) hears the
// audio of every text chunk as soon as it is synthesised.
func (mr *ModelRunner) CreateSpeech(ctx context.Context, s *model.Speech, emit func(model.AudioChunk)) (*model.Speech, error) {
	if err := model.Validate(s, model.TAG_CREATE); err != nil {
		return nil, err
	}
	sp, done, err := engineOf[speaker](mr, s.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	chunks, res, err := sp.CreateSpeech(ctx, s.Text, tts.Options{Voice: s.Voice, Temperature: s.Temperature, Seed: s.Seed})
	if err != nil {
		return nil, fmt.Errorf("create speech on model %q: %w", s.Model, err)
	}
	out := *s
	out.PCM = nil
	for c := range chunks {
		out.PCM = append(out.PCM, c.PCM...)
		if emit != nil {
			emit(model.AudioChunk{Chunk: c.ChunkIndex, PCM: c.PCM})
		}
	}
	if err := res.Err(); err != nil {
		return nil, fmt.Errorf("create speech on model %q: %w", s.Model, err)
	}
	out.SampleRate = sp.SampleRate()
	return &out, nil
}
