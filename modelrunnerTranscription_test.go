package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/audio"
	"github.com/siherrmann/modelrunner/model"
)

// fakeTranscriber records its input and returns text or err.
type fakeTranscriber struct {
	plainEngine
	in   audio.AudioInput
	text string
	err  error
}

// CreateTranscription records in and returns text, or fails with err.
func (f *fakeTranscriber) CreateTranscription(_ context.Context, in audio.AudioInput) (string, error) {
	f.in = in
	return f.text, f.err
}

func TestModelRunner_loadTranscription(t *testing.T) {
	t.Run("a missing checkpoint is refused instead of loading a preset", func(t *testing.T) {
		_, err := testRunner(t).loadTranscription(context.Background(), &model.Model{Kind: model.KIND_TRANSCRIPTION, Path: filepath.Join(t.TempDir(), "nope.gguf")})
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.ErrorContains(t, err, "load transcription")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadTranscription(ctx, &model.Model{Kind: model.KIND_TRANSCRIPTION, Path: "/models/asr.gguf"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateTranscription(t *testing.T) {
	ctx := context.Background()

	t.Run("returns the transcript and emits it as one token", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTranscriber{text: "hello world"}
		addFake(mr, "asr", model.KIND_TRANSCRIPTION, f)

		var tokens []model.Token
		in := &model.Transcription{Model: "asr", Audio: "clip.wav", Language: "en-US"}
		got, err := mr.CreateTranscription(ctx, in, func(tok model.Token) { tokens = append(tokens, tok) })
		require.NoError(t, err)
		assert.Equal(t, "hello world", got.Text)
		assert.Empty(t, in.Text, "the input is not changed")
		assert.Equal(t, audio.AudioInput{FilePath: "clip.wav", Task: "stt", Language: "en-US"}, f.in)
		assert.Equal(t, []model.Token{{Text: "hello world"}}, tokens)
	})

	t.Run("a nil emit is fine", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "asr", model.KIND_TRANSCRIPTION, &fakeTranscriber{text: "x"})
		got, err := mr.CreateTranscription(ctx, &model.Transcription{Model: "asr", Audio: "a.wav"}, nil)
		require.NoError(t, err)
		assert.Equal(t, "x", got.Text)
	})

	t.Run("an invalid transcription is refused before the engine", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeTranscriber{}
		addFake(mr, "asr", model.KIND_TRANSCRIPTION, f)
		for _, in := range []*model.Transcription{{Model: "asr"}, {Audio: "a.wav"}} {
			_, err := mr.CreateTranscription(ctx, in, nil)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
		assert.Empty(t, f.in.FilePath)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateTranscription(ctx, &model.Transcription{Model: "nope", Audio: "a.wav"}, nil)
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("an engine error names the model and emits nothing", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "asr", model.KIND_TRANSCRIPTION, &fakeTranscriber{err: boom})
		emitted := false
		_, err := mr.CreateTranscription(ctx, &model.Transcription{Model: "asr", Audio: "a.wav"}, func(model.Token) { emitted = true })
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `model "asr"`)
		assert.False(t, emitted)
	})
}
