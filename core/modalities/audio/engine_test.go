package audio

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"
)

// writeTestWAV writes a 16 kHz mono 16-bit PCM WAV with the given samples.
func writeTestWAV(t *testing.T, samples []int16) string {
	t.Helper()
	data := make([]byte, 2*len(samples))
	for i, s := range samples {
		binary.LittleEndian.PutUint16(data[i*2:], uint16(s))
	}
	hdr := make([]byte, 44)
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:], uint32(36+len(data)))
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:], 16)
	binary.LittleEndian.PutUint16(hdr[20:], 1)
	binary.LittleEndian.PutUint16(hdr[22:], 1)
	binary.LittleEndian.PutUint32(hdr[24:], 16000)
	binary.LittleEndian.PutUint32(hdr[28:], 32000)
	binary.LittleEndian.PutUint16(hdr[32:], 2)
	binary.LittleEndian.PutUint16(hdr[34:], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:], uint32(len(data)))
	path := filepath.Join(t.TempDir(), "test.wav")
	require.NoError(t, os.WriteFile(path, append(hdr, data...), 0o644))
	return path
}

func TestNewAudioPipeline(t *testing.T) {
	t.Run("stt on the CPU platform without a model", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.Equal(t, "stt", pipe.Task)
		assert.Equal(t, gpuer.PLATFORM_CPU, pipe.Platform)
		assert.Empty(t, pipe.ModelPath)
		assert.NotNil(t, pipe.Processor)
		assert.NotNil(t, pipe.Runner)
	})

	t.Run("the task selector is stored verbatim", func(t *testing.T) {
		pipe := NewAudioPipeline("tts", gpuer.PLATFORM_CPU)
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.Equal(t, "tts", pipe.Task)
	})

	t.Run("default processor uses the 80 mel preset", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		assert.Equal(t, 80, pipe.Processor.NMels)
		assert.Equal(t, 16000, pipe.Processor.SampleRate)
	})
}

func TestNewAudioPipelineWithRunner(t *testing.T) {
	t.Run("constructor stores the task and model path", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("tts", gpuer.PLATFORM_CPU, "")
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.Equal(t, "tts", pipe.Task)
	})

	t.Run("a missing model file falls back to the preset", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "does_not_exist.gguf")
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.Equal(t, "does_not_exist.gguf", pipe.ModelPath)
		assert.Equal(t, 80, pipe.Processor.NMels)
		assert.True(t, pipe.Processor.Normalize)
		require.NotNil(t, pipe.Runner)
	})

	t.Run("an rnnt checkpoint with normalize NA gets the NeMo style preprocessing", func(t *testing.T) {
		const nMels, numBins, winLength = 128, 257, 400
		fb := make([]float32, nMels*numBins)
		for i := range fb {
			fb[i] = float32(i%7) * 0.01
		}
		win := make([]float32, winLength)
		for i := range win {
			win[i] = float32(math.Sin(float64(i) * 0.01))
		}
		path := writeTestGGUF(t, map[string]any{
			"general.architecture":       "asr",
			"asr.head_type":              "rnnt",
			"asr.preprocessor.normalize": "NA",
		}, []testGGUFTensor{
			{Name: "preprocessor.fb", Dims: []uint64{numBins, nMels}, Data: fb},
			{Name: "preprocessor.window", Dims: []uint64{winLength}, Data: win},
		})

		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, path)
		require.NotNil(t, pipe)
		defer pipe.Close()

		p := pipe.Processor
		assert.Equal(t, nMels, p.NMels)
		assert.False(t, p.Normalize)
		assert.InDelta(t, 0.97, float64(p.Preemphasis), 1e-6)
		assert.False(t, p.WindowPeriodic)
		assert.InDelta(t, 0.15, float64(p.RMSNormalizeTarget), 1e-6)
		assert.True(t, p.RMSBoostOnly)
		assert.False(t, p.Compand)
		require.Len(t, p.MelFilterbank, nMels)
		assert.Equal(t, fb[:numBins], p.MelFilterbank[0])
		assert.Equal(t, win, p.Window)
	})

	t.Run("the preprocessor keys of a ctc checkpoint are followed and nothing is companded", func(t *testing.T) {
		path := writeTestGGUF(t, map[string]any{
			"general.architecture":           "fastconformer",
			"asr.preprocessor.normalize":     "NA",
			"asr.preprocessor.preemph":       float32(0.5),
			"asr.preprocessor.hann_periodic": true,
		}, []testGGUFTensor{
			{Name: "dummy", Dims: []uint64{1}, Data: []float32{1}},
		})
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, path)
		require.NotNil(t, pipe)
		defer pipe.Close()
		assert.False(t, pipe.Processor.Normalize)
		assert.False(t, pipe.Processor.Compand)
		assert.InDelta(t, 0.15, float64(pipe.Processor.RMSNormalizeTarget), 1e-6)
		assert.True(t, pipe.Processor.RMSBoostOnly)
		assert.Equal(t, float32(0.5), pipe.Processor.Preemphasis)
		assert.True(t, pipe.Processor.WindowPeriodic)
	})
}

func Test_parseAudioInput(t *testing.T) {
	t.Run("pcm slice becomes an stt input", func(t *testing.T) {
		pcm := []float32{0.1, 0.2}
		got, err := parseAudioInput(pcm)
		require.NoError(t, err)
		assert.Equal(t, pcm, got.PCM)
		assert.Equal(t, "stt", got.Task)
	})

	t.Run("a wav path becomes a file input", func(t *testing.T) {
		got, err := parseAudioInput("clip.wav")
		require.NoError(t, err)
		assert.Equal(t, "clip.wav", got.FilePath)
		assert.Equal(t, "stt", got.Task)
	})

	t.Run("any other path is a file input too", func(t *testing.T) {
		got, err := parseAudioInput("clip.mp3")
		require.NoError(t, err)
		assert.Equal(t, "clip.mp3", got.FilePath)
		assert.Equal(t, "stt", got.Task)
	})

	t.Run("an AudioInput passes through unchanged", func(t *testing.T) {
		in := AudioInput{FilePath: "x.wav", Task: "stt", Language: "fr", ModelPath: "m.gguf"}
		got, err := parseAudioInput(in)
		require.NoError(t, err)
		assert.Equal(t, in, got)
	})

	t.Run("unsupported types are rejected", func(t *testing.T) {
		for _, in := range []any{12345, nil, 1.5, []int{1}} {
			_, err := parseAudioInput(in)
			assert.ErrorContains(t, err, "invalid input type", "input %v", in)
		}
	})
}

func TestAudioPipeline_CreateTranscription(t *testing.T) {
	t.Run("missing model path", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{PCM: make([]float32, 16000)})
		assert.ErrorContains(t, err, "model file is not specified")
	})

	t.Run("no pcm and no file path", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{ModelPath: "m.gguf"})
		assert.ErrorContains(t, err, "empty audio")
	})

	t.Run("a nonexistent wav file fails in mel processing", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{ModelPath: "m.gguf", FilePath: "nope.wav"})
		assert.ErrorContains(t, err, "mel-spectrogram processing failed")
	})

	t.Run("a nil runner is reported", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		pipe.Runner = nil
		pipe.ModelPath = "m.gguf"
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{PCM: make([]float32, 16000)})
		assert.ErrorContains(t, err, "runner not initialized")
	})

	t.Run("the input model path overrides the pipeline model path", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{ModelPath: "m.gguf", PCM: make([]float32, 16000)})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "model file is not specified")
	})

	t.Run("an runner without weights reports an inference error", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{PCM: make([]float32, 16000)})
		assert.ErrorContains(t, err, "inference failed")
	})

	t.Run("wav file input is read and reaches the runner", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		wav := writeTestWAV(t, make([]int16, 16000))
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{FilePath: wav})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "mel-spectrogram processing failed")
	})

	t.Run("without a driver the runner must not fabricate a transcript", func(t *testing.T) {
		pipe := &AudioPipeline{
			Processor: mediaudio.NewAudioProcessor(16000, 80, 512, 160),
			Runner:    &AudioModelRunner{},
			ModelPath: "m.gguf",
		}
		_, err := pipe.CreateTranscription(context.Background(), AudioInput{PCM: make([]float32, 16000)})
		assert.Error(t, err)
	})
}

func TestAudioPipeline_Run(t *testing.T) {
	t.Run("tts is not an audio task: speech synthesis is modalities/tts", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		res, err := pipe.Run(context.Background(), AudioInput{Task: "tts"})
		assert.Nil(t, res)
		assert.ErrorContains(t, err, "unknown audio task")
	})

	t.Run("stt without a model path errors", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.Run(context.Background(), []float32{0.1, 0.2})
		assert.ErrorContains(t, err, "model file is not specified")
	})

	t.Run("stt with a model path that has no weights errors", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		_, err := pipe.Run(context.Background(), make([]float32, 16000))
		assert.Error(t, err)
	})

	t.Run("invalid input type", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.Run(context.Background(), 12345)
		assert.ErrorContains(t, err, "invalid input type")
	})

	t.Run("unknown task", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		_, err := pipe.Run(context.Background(), AudioInput{Task: "invalid_task"})
		assert.ErrorContains(t, err, "unknown audio task")
	})

	t.Run("the transcribe alias and an empty task both reach the stt path", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		defer pipe.Close()
		for _, task := range []string{"transcribe", "stt"} {
			_, err := pipe.Run(context.Background(), AudioInput{Task: task, ModelPath: "dummy.gguf", PCM: make([]float32, 16000)})
			require.Error(t, err)
			assert.NotContains(t, err.Error(), "unknown audio task")
		}
		pipe.Task = "stt"
		_, err := pipe.Run(context.Background(), AudioInput{Task: "", ModelPath: "dummy.gguf", PCM: make([]float32, 16000)})
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "unknown audio task")
	})

	t.Run("stt wav path input is processed", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		_, err := pipe.Run(context.Background(), writeTestWAV(t, make([]int16, 16000)))
		assert.Error(t, err)
	})
}

func TestAudioPipeline_Close(t *testing.T) {
	t.Run("closes a pipeline with a runner", func(t *testing.T) {
		pipe := NewAudioPipeline("stt", gpuer.PLATFORM_CPU)
		assert.NoError(t, pipe.Close())
	})

	t.Run("a pipeline without a runner closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&AudioPipeline{}).Close())
	})
}
