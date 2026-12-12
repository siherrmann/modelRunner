package voice

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// voices are the voices of the test model.
var voices = Voices{{Name: "alba"}, {Name: "peter_yearsley"}}

// withVoices is a mock API on which the model loads as "tts" and lists voices.
func withVoices(t *testing.T) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_SPEECH, Path: "./tts"}).Return(&model.Model{ID: "tts"}, nil)
	api.EXPECT().ListVoice(mock.Anything, model.VoiceFilter{Model: "tts"}).Return(voices, nil)
	return api
}

func TestVoices_Columns(t *testing.T) {
	t.Run("the name", func(t *testing.T) {
		assert.Equal(t, []string{"name"}, Voices{}.Columns())
	})
}

func TestVoices_Rows(t *testing.T) {
	t.Run("a row per voice in their order", func(t *testing.T) {
		assert.Equal(t, [][]string{{"alba"}, {"peter_yearsley"}}, voices.Rows())
	})
}

func TestVoices_Keys(t *testing.T) {
	t.Run("the names", func(t *testing.T) {
		assert.Equal(t, []string{"alba", "peter_yearsley"}, voices.Keys())
	})
}

func TestResource(t *testing.T) {
	t.Run("list voice prints a row per voice", func(t *testing.T) {
		out, _, err := clitest.Run(t, withVoices(t), Resource, "", "list", "voice", "--model", "./tts")
		require.NoError(t, err)
		assert.Equal(t, "NAME\nalba\npeter_yearsley\n", out)
	})

	t.Run("-o json prints the voices", func(t *testing.T) {
		out, _, err := clitest.Run(t, withVoices(t), Resource, "", "list", "voice", "-m", "./tts", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"name": "alba"`)
	})

	t.Run("-o id prints the names", func(t *testing.T) {
		out, _, err := clitest.Run(t, withVoices(t), Resource, "", "list", "voice", "--model", "./tts", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "alba\npeter_yearsley\n", out)
	})

	t.Run("--model is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "list", "voice")
		assert.ErrorContains(t, err, "model")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "tts"}, nil)
		api.EXPECT().ListVoice(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "voice", "--model", "./tts")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "voice", "--model", "./tts")
		assert.ErrorIs(t, err, boom)
	})
}
