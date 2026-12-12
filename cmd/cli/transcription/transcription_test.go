package transcription

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// withTranscription is a mock API on which the model loads as "asr" and
// transcribes want to "hello world", emitting it in two tokens.
func withTranscription(t *testing.T, want *model.Transcription) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_TRANSCRIPTION, Path: "./asr.gguf"}).Return(&model.Model{ID: "asr"}, nil)
	api.EXPECT().CreateTranscription(mock.Anything, want, mock.Anything).
		RunAndReturn(func(_ context.Context, tr *model.Transcription, emit func(model.Token)) (*model.Transcription, error) {
			if emit != nil {
				emit(model.Token{Text: "hello "})
				emit(model.Token{Text: "world"})
			}
			out := *tr
			out.Text = "hello world"
			return &out, nil
		})
	return api
}

func TestTranscription_String(t *testing.T) {
	t.Run("the transcript", func(t *testing.T) {
		assert.Equal(t, "hi", (&Transcription{Transcription: model.Transcription{Text: "hi"}}).String())
	})

	t.Run("only the line break once it was streamed", func(t *testing.T) {
		assert.Equal(t, "\n", (&Transcription{Transcription: model.Transcription{Text: "hi"}, streamed: true}).String())
	})
}

func TestResource(t *testing.T) {
	t.Run("create transcription streams the transcript with -o table", func(t *testing.T) {
		out, _, err := clitest.Run(t, withTranscription(t, &model.Transcription{Model: "asr", Audio: "clip.wav"}), Resource, "",
			"create", "transcription", "--model", "./asr.gguf", "--audio", "clip.wav")
		require.NoError(t, err)
		assert.Equal(t, "hello world\n", out)
	})

	t.Run("--language reaches the call, -o json prints the transcription once", func(t *testing.T) {
		out, _, err := clitest.Run(t, withTranscription(t, &model.Transcription{Model: "asr", Audio: "clip.wav", Language: "fr"}), Resource, "",
			"create", "transcription", "-m", "./asr.gguf", "--audio", "clip.wav", "--language", "fr", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"text": "hello world"`)
		assert.Contains(t, out, `"language": "fr"`)
		assert.NotContains(t, out, "hello \n")
	})

	t.Run("-o id is refused: a transcription has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, withTranscription(t, &model.Transcription{Model: "asr", Audio: "clip.wav"}), Resource, "",
			"create", "transcription", "--model", "./asr.gguf", "--audio", "clip.wav", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("--audio is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "transcription", "--model", "./asr.gguf")
		assert.ErrorContains(t, err, "audio")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "asr"}, nil)
		api.EXPECT().CreateTranscription(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "transcription", "--model", "./asr.gguf", "--audio", "a.wav")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "transcription", "--model", "./asr.gguf", "--audio", "a.wav")
		assert.ErrorIs(t, err, boom)
	})
}
