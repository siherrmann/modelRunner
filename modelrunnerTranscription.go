package modelrunner

import (
	"context"
	"fmt"
	"os"

	"github.com/siherrmann/modelrunner/core/modalities/audio"
	"github.com/siherrmann/modelrunner/model"
)

// transcriber is a loaded speech recognition model.
type transcriber interface {
	CreateTranscription(ctx context.Context, in audio.AudioInput) (string, error)
}

// loadTranscription loads the speech recognition checkpoint at m.Path (a
// FastConformer CTC or Nemotron RNNT GGUF).
func (mr *ModelRunner) loadTranscription(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The pipeline falls back to an empty preset for a file it cannot read, so
	// a missing one is refused here.
	if _, err := os.Stat(m.Path); err != nil {
		return nil, fmt.Errorf("load transcription %s: %w", m.Path, err)
	}
	return audio.NewAudioPipelineWithRunner("stt", mr.o.Platform, m.Path), nil
}

// CreateTranscription transcribes the audio file of t on the model t.Model and
// returns t with Text filled. The recogniser writes the whole transcript in
// one pass, so emit (when not nil) hears it as one token.
func (mr *ModelRunner) CreateTranscription(ctx context.Context, t *model.Transcription, emit func(model.Token)) (*model.Transcription, error) {
	if err := model.Validate(t, model.TAG_CREATE); err != nil {
		return nil, err
	}
	tr, done, err := engineOf[transcriber](mr, t.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	text, err := tr.CreateTranscription(ctx, audio.AudioInput{FilePath: t.Audio, Task: "stt", Language: t.Language})
	if err != nil {
		return nil, fmt.Errorf("create transcription on model %q: %w", t.Model, err)
	}
	if emit != nil {
		emit(model.Token{Text: text})
	}
	out := *t
	out.Text = text
	return &out, nil
}
