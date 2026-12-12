package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/tts"
	"github.com/siherrmann/modelrunner/model"
)

// fakeSpeaker is a speech model that streams chunks and lists voices, or fails
// with err.
type fakeSpeaker struct {
	plainEngine
	text   string
	o      tts.Options
	chunks []tts.AudioChunk
	voices []string
	err    error
}

// CreateSpeech records the text and the options and streams chunks, or fails
// with err.
func (f *fakeSpeaker) CreateSpeech(_ context.Context, text string, o tts.Options) (<-chan tts.AudioChunk, *tts.Result, error) {
	f.text, f.o = text, o
	if f.err != nil {
		return nil, nil, f.err
	}
	ch := make(chan tts.AudioChunk, len(f.chunks))
	for _, c := range f.chunks {
		ch <- c
	}
	close(ch)
	return ch, &tts.Result{}, nil
}

// SampleRate is 24 kHz.
func (*fakeSpeaker) SampleRate() int { return 24000 }

// ListVoice returns voices, or fails with err.
func (f *fakeSpeaker) ListVoice() ([]string, error) { return f.voices, f.err }

func TestModelRunner_loadSpeech(t *testing.T) {
	t.Run("a folder without a checkpoint fails", func(t *testing.T) {
		_, err := testRunner(t).loadSpeech(context.Background(), &model.Model{Kind: model.KIND_SPEECH, Path: filepath.Join(t.TempDir(), "nope")})
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.ErrorContains(t, err, "load speech")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadSpeech(ctx, &model.Model{Kind: model.KIND_SPEECH, Path: "/models/tts"})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateSpeech(t *testing.T) {
	ctx := context.Background()

	t.Run("joins the chunks, emits each and fills the sample rate", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeSpeaker{chunks: []tts.AudioChunk{{PCM: []float32{1, 2}}, {PCM: []float32{3}, ChunkIndex: 1}}}
		addFake(mr, "tts", model.KIND_SPEECH, f)

		var got []model.AudioChunk
		in := &model.Speech{Model: "tts", Text: "Hello.", Voice: "alba", Temperature: -1, Seed: 7}
		out, err := mr.CreateSpeech(ctx, in, func(c model.AudioChunk) { got = append(got, c) })
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, out.PCM)
		assert.Equal(t, 24000, out.SampleRate)
		assert.Nil(t, in.PCM, "the input is not changed")
		assert.Equal(t, "Hello.", f.text)
		assert.Equal(t, tts.Options{Voice: "alba", Temperature: -1, Seed: 7}, f.o)
		assert.Equal(t, []model.AudioChunk{{Chunk: 0, PCM: []float32{1, 2}}, {Chunk: 1, PCM: []float32{3}}}, got)
	})

	t.Run("a nil emit is fine", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "tts", model.KIND_SPEECH, &fakeSpeaker{chunks: []tts.AudioChunk{{PCM: []float32{1}}}})
		out, err := mr.CreateSpeech(ctx, &model.Speech{Model: "tts", Text: "Hi."}, nil)
		require.NoError(t, err)
		assert.Equal(t, []float32{1}, out.PCM)
	})

	t.Run("an invalid speech is refused before the engine", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeSpeaker{}
		addFake(mr, "tts", model.KIND_SPEECH, f)
		for _, in := range []*model.Speech{{Model: "tts"}, {Text: "Hi."}} {
			_, err := mr.CreateSpeech(ctx, in, nil)
			assert.ErrorIs(t, err, model.ErrInvalid)
		}
		assert.Empty(t, f.text)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateSpeech(ctx, &model.Speech{Model: "nope", Text: "Hi."}, nil)
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("an error before synthesis names the model", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "tts", model.KIND_SPEECH, &fakeSpeaker{err: boom})
		_, err := mr.CreateSpeech(ctx, &model.Speech{Model: "tts", Text: "Hi."}, nil)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `model "tts"`)
	})
}
