package speech

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"

	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// pcm is half a second of audio at 4 Hz.
var pcm = []float32{0.5, -0.5}

// withSpeech is a mock API on which the model loads as "tts" and speaks want.
func withSpeech(t *testing.T, want *model.Speech) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_SPEECH, Path: "./tts"}).Return(&model.Model{ID: "tts"}, nil)
	out := *want
	out.PCM, out.SampleRate = pcm, 4
	api.EXPECT().CreateSpeech(mock.Anything, want, mock.Anything).Return(&out, nil)
	return api
}

func TestSpeech_Columns(t *testing.T) {
	t.Run("out, seconds, sample rate and voice", func(t *testing.T) {
		assert.Equal(t, []string{"out", "seconds", "sample rate", "voice"}, (&Speech{}).Columns())
	})
}

func TestSpeech_Rows(t *testing.T) {
	t.Run("one row with the file and the audio", func(t *testing.T) {
		s := &Speech{Speech: model.Speech{SampleRate: 24000, Voice: "alba"}, Out: "a.wav", Seconds: 1.5}
		assert.Equal(t, [][]string{{"a.wav", "1.50", "24000", "alba"}}, s.Rows())
	})
}

func TestSpeech_Keys(t *testing.T) {
	t.Run("the file is the key", func(t *testing.T) {
		assert.Equal(t, []string{"a.wav"}, (&Speech{Out: "a.wav"}).Keys())
	})
}

func TestResource(t *testing.T) {
	t.Run("create speech writes the wav and prints its row", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "hi.wav")
		stdout, _, err := clitest.Run(t, withSpeech(t, &model.Speech{Model: "tts", Text: "Hi."}), Resource, "",
			"create", "speech", "--model", "./tts", "--text", "Hi.", "--out", out)
		require.NoError(t, err)
		assert.Contains(t, stdout, "SECONDS")
		assert.Contains(t, stdout, out+"  0.50     4")
		got, sr, err := mediaudio.ReadWAVFile(out)
		require.NoError(t, err)
		assert.Equal(t, 4, sr)
		assert.Len(t, got, 2)
	})

	t.Run("--stdin and --voice, -o json prints the speech without samples", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "hi.wav")
		stdout, _, err := clitest.Run(t, withSpeech(t, &model.Speech{Model: "tts", Text: "Hi there.", Voice: "alba"}), Resource, "Hi there.",
			"create", "speech", "-m", "./tts", "--stdin", "--voice", "alba", "--out", out, "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, stdout, `"voice": "alba"`)
		assert.Contains(t, stdout, `"seconds": 0.5`)
		assert.NotContains(t, stdout, `"pcm"`)
	})

	t.Run("-o id prints the file", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "hi.wav")
		stdout, _, err := clitest.Run(t, withSpeech(t, &model.Speech{Model: "tts", Text: "Hi."}), Resource, "",
			"create", "speech", "--model", "./tts", "--text", "Hi.", "--out", out, "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, out+"\n", stdout)
	})

	t.Run("no text is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "speech", "--model", "./tts", "--out", "a.wav")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("--out is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "speech", "--model", "./tts", "--text", "Hi.")
		assert.ErrorContains(t, err, "out")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "tts"}, nil)
		api.EXPECT().CreateSpeech(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "speech", "--model", "./tts", "--text", "Hi.", "--out", "a.wav")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "speech", "--model", "./tts", "--text", "Hi.", "--out", "a.wav")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_written(t *testing.T) {
	t.Run("writes a mono wav and returns the speech without samples", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "a.wav")
		got, err := written(&model.Speech{Text: "Hi.", PCM: pcm, SampleRate: 4}, out)
		require.NoError(t, err)
		assert.Nil(t, got.PCM)
		assert.InDelta(t, 0.5, got.Seconds, 1e-9)
		assert.Equal(t, out, got.Out)
		assert.FileExists(t, out)
	})

	t.Run("no audio is an error and writes nothing", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "a.wav")
		_, err := written(&model.Speech{SampleRate: 4}, out)
		assert.ErrorContains(t, err, "no audio")
		_, statErr := os.Stat(out)
		assert.ErrorIs(t, statErr, os.ErrNotExist)
	})

	t.Run("a file that cannot be written is an error", func(t *testing.T) {
		_, err := written(&model.Speech{PCM: pcm, SampleRate: 4}, filepath.Join(t.TempDir(), "missing", "a.wav"))
		assert.Error(t, err)
	})
}
