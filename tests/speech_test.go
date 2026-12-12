package tests

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/audio"
	"github.com/siherrmann/modelrunner/model"
)

func TestTranscribeSpeechWav(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, "parakeet-ctc-0.6b-q4_k.gguf")

	t.Run("parakeet transcribes the speech snippet", func(t *testing.T) {
		// The pipeline wires the front end to the checkpoint's preprocessor and gives the runner its stream.
		ap := audio.NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_AUTO, modelPath)
		defer ap.Close()
		require.NotNil(t, ap.Runner, "the checkpoint must load")

		text, err := ap.CreateTranscription(context.Background(), audio.AudioInput{FilePath: SPEECH_SNIPPET})
		require.NoError(t, err)
		assert.Equal(t, "something has happened", text)
	})
}

func TestNemotron35ASRStreamingSpec(t *testing.T) {
	spec := model.PresetNemotron35ASRStreaming()
	assert.Equal(t, 128, spec.Audio.NMels)
	assert.Equal(t, 13088, spec.Audio.VocabSize)
	assert.Equal(t, 13087, spec.Audio.BlankID)
	assert.Equal(t, 57, spec.Audio.SlidingWindow)

	ap := newMelProcessor(t, spec.Audio.NMels)
	pcm := make([]float32, 1600)
	featAny, err := ap.Process(context.Background(), pcm)
	require.NoError(t, err, "AudioProcessor failed for 128 mels")
	melSpec := featAny.([][]float32)
	t.Logf("Nemotron 3.5 Spectrogram: %d mels x %d frames", len(melSpec), len(melSpec[0]))
}
