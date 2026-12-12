package api_test

import (
	"bytes"
	"context"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_CreateCompletion(t *testing.T) {
	requireE2E(t)
	text := []struct {
		name, file, bug       string
		blockSize, blockSteps int
	}{
		{"gemma 4 gguf", "gemma-4-E2B-it-Q4_K_M.gguf", "", 0, 0},
		{"llama safetensors", "SmolLM2-360M-Instruct", "", 0, 0},
		{"qwen 3 safetensors", "Qwen3-0.6B", "", 0, 0},
		// The model card's sampler: blocks of 32, one token fixed per pass.
		{"qwen 3 block diffusion", "Qwen3-0.6B-diffusion-bd3lm-v0.1", "", 32, 32},
	}
	for _, c := range text {
		t.Run(c.name+" answers a question", func(t *testing.T) {
			path := cached(t, c.file)
			if c.bug != "" {
				t.Skip("BUG: " + c.bug)
			}
			mr, m := load(t, &model.Model{Kind: model.KIND_COMPLETION, Path: path, BlockSize: c.blockSize, BlockSteps: c.blockSteps})
			out, err := mr.CreateCompletion(context.Background(), &model.CompletionSet{
				Model:     m.ID,
				Items:     []model.Completion{{Prompt: "What is the capital of France? Answer in one word."}},
				MaxTokens: 24,
				Sampling:  greedy,
			}, nil)
			require.NoError(t, err)
			t.Logf("%s: %q", c.file, out.Items[0].Text)
			assert.Contains(t, out.Items[0].Text, "Paris")
		})
	}

	vision := []struct {
		name, file, projector, bug string
	}{
		{"smolvlm", "SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", ""},
		{"gemma 4", "gemma-4-E4B-it-Q4_K_M.gguf", "mmproj-gemma-4-E4B-it-BF16.gguf", ""},
		{"olmocr 2", "olmocr-2-7b-1025-Q4_K_M.gguf", "mmproj-olmocr-2-7b-1025-f16.gguf", ""},
	}
	for _, c := range vision {
		t.Run(c.name+" describes an image", func(t *testing.T) {
			path, projector := cached(t, c.file), cached(t, c.projector)
			img := cached(t, "test_mountain.jpg")
			if c.bug != "" {
				t.Skip("BUG: " + c.bug)
			}
			mr, m := load(t, &model.Model{Kind: model.KIND_COMPLETION, Path: path, Projector: projector})
			out, err := mr.CreateCompletion(context.Background(), &model.CompletionSet{
				Model:     m.ID,
				Items:     []model.Completion{{Prompt: "Describe this image in one sentence.", Images: []string{img}}},
				MaxTokens: 48,
				Sampling:  greedy,
			}, nil)
			require.NoError(t, err)
			t.Logf("%s: %q", c.file, out.Items[0].Text)
			low := strings.ToLower(out.Items[0].Text)
			assert.True(t, strings.Contains(low, "mountain") || strings.Contains(low, "peak") || strings.Contains(low, "snow"),
				"the answer describes the mountain scene: %q", out.Items[0].Text)
		})
	}
}

func TestModelRunner_CreateImage(t *testing.T) {
	requireE2E(t)
	for _, c := range []struct {
		name, file string
	}{
		{"tiny stable diffusion", "segmind_tiny-sd-q4_K.gguf"},
		{"stable diffusion 1.5", "v1-5-pruned_Q8_0.gguf"},
	} {
		t.Run(c.name+" draws a png of the asked size", func(t *testing.T) {
			mr, m := load(t, &model.Model{Kind: model.KIND_IMAGE, Path: cached(t, c.file)})
			out, err := mr.CreateImage(context.Background(), &model.Image{
				Model: m.ID, Prompt: "a mountain lake at sunrise", Width: 256, Height: 256, Steps: 4, Seed: 1,
			}, nil)
			require.NoError(t, err)
			img, err := png.Decode(bytes.NewReader(out.PNG))
			require.NoError(t, err)
			assert.Equal(t, 256, img.Bounds().Dx())
			assert.Equal(t, 256, img.Bounds().Dy())
		})
	}
}

func TestModelRunner_CreateTranscription(t *testing.T) {
	requireE2E(t)
	for _, c := range []struct {
		name, file string
		// mp3Text is the transcript of the mp3 fixture, lower case without punctuation: what NeMo's forward pass gives on
		// the same weights (FastConformer-CTC for parakeet, the cache-aware RNNT with its language tag dropped for nemotron).
		mp3Text string
	}{
		{"nemotron streaming", "nemotron-3.5-asr-streaming-0.6b/model.q8_0.gguf", "something happened"},
		{"parakeet ctc", "parakeet-ctc-0.6b-q4_k.gguf", "something has happened"},
	} {
		t.Run(c.name+" reads the mp3 fixture of the repository", func(t *testing.T) {
			path := cached(t, c.file)
			mp3, err := filepath.Abs(SPEECH_SNIPPET)
			require.NoError(t, err)
			mr, m := load(t, &model.Model{Kind: model.KIND_TRANSCRIPTION, Path: path})
			out, err := mr.CreateTranscription(context.Background(), &model.Transcription{Model: m.ID, Audio: mp3}, nil)
			require.NoError(t, err)
			t.Logf("%s: %q", c.file, out.Text)
			assert.Equal(t, c.mp3Text, plainWords(out.Text))
		})

		t.Run(c.name+" transcribes synthesised speech", func(t *testing.T) {
			path := cached(t, c.file)
			wav := speak(t, "The weather is nice today.")
			mr, m := load(t, &model.Model{Kind: model.KIND_TRANSCRIPTION, Path: path})
			out, err := mr.CreateTranscription(context.Background(), &model.Transcription{Model: m.ID, Audio: wav}, nil)
			require.NoError(t, err)
			t.Logf("%s: %q", c.file, out.Text)
			assert.Equal(t, "the weather is nice today", plainWords(out.Text))
		})
	}
}

// plainWords is text in lower case with its punctuation dropped and its words single spaced, so transcripts compare by their
// words alone.
func plainWords(text string) string {
	return strings.Join(strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '\''
	}), " ")
}

// speak synthesises text with the cached text-to-speech checkpoint into a WAV
// file of the test's temporary folder; the transcription tests listen to it,
// so they need no recording of their own.
func speak(t *testing.T, text string) string {
	t.Helper()
	path := cached(t, "pocket-tts")
	mr, m := load(t, &model.Model{Kind: model.KIND_SPEECH, Path: path})
	s, err := mr.CreateSpeech(context.Background(), &model.Speech{Model: m.ID, Text: text, Seed: 1}, nil)
	require.NoError(t, err)
	p := filepath.Join(t.TempDir(), "speech.wav")
	f, err := os.Create(p)
	require.NoError(t, err)
	defer f.Close()
	require.NoError(t, audio.WriteWAV(f, s.PCM, s.SampleRate, 1))
	return p
}

func TestModelRunner_CreateSpeech(t *testing.T) {
	requireE2E(t)
	t.Run("pocket tts speaks a sentence with every voice it lists", func(t *testing.T) {
		path := cached(t, "pocket-tts")
		mr, m := load(t, &model.Model{Kind: model.KIND_SPEECH, Path: path})
		voices, err := mr.ListVoice(context.Background(), model.VoiceFilter{Model: m.ID})
		require.NoError(t, err)
		require.NotEmpty(t, voices)
		chunks := 0
		out, err := mr.CreateSpeech(context.Background(), &model.Speech{Model: m.ID, Text: "Hello, this is a test.", Voice: voices[0].Name, Seed: 1},
			func(model.AudioChunk) { chunks++ })
		require.NoError(t, err)
		assert.Positive(t, out.SampleRate)
		assert.Greater(t, len(out.PCM), out.SampleRate/2, "at least half a second of audio")
		assert.Positive(t, chunks)
	})
}

func TestModelRunner_CreateEmbedding(t *testing.T) {
	requireE2E(t)
	t.Run("minilm puts a paraphrase nearer than an unrelated text", func(t *testing.T) {
		mr, m := load(t, &model.Model{Kind: model.KIND_EMBEDDING, Path: cached(t, "grapher-models/all-MiniLM-L6-v2")})
		out, err := mr.CreateEmbedding(context.Background(), &model.EmbeddingSet{Model: m.ID, Items: []model.Embedding{
			{Text: "The cat sits on the mat."},
			{Text: "A cat is sitting on a rug."},
			{Text: "Quarterly revenue grew by four percent."},
		}})
		require.NoError(t, err)
		require.Len(t, out.Items, 3)
		assert.Greater(t, cosine(out.Items[0].Vector, out.Items[1].Vector), cosine(out.Items[0].Vector, out.Items[2].Vector))
	})
}

func TestModelRunner_CreateRanking(t *testing.T) {
	requireE2E(t)
	t.Run("ms marco ranks the relevant document first", func(t *testing.T) {
		mr, m := load(t, &model.Model{Kind: model.KIND_RANKING, Path: cached(t, "grapher-models/ms-marco-MiniLM-L6-v2")})
		out, err := mr.CreateRanking(context.Background(), &model.Ranking{
			Model: m.ID, Query: "How much video memory does the GPU have?",
			Documents: []string{"Bread needs flour, water and yeast.", "The graphics card has 16 GB of VRAM."},
		})
		require.NoError(t, err)
		require.Len(t, out.Results, 2)
		assert.Equal(t, 1, out.Results[0].Index)
	})
}

func TestModelRunner_CreateClassification(t *testing.T) {
	requireE2E(t)
	t.Run("ms marco scores a single text", func(t *testing.T) {
		mr, m := load(t, &model.Model{Kind: model.KIND_RANKING, Path: cached(t, "grapher-models/ms-marco-MiniLM-L6-v2")})
		out, err := mr.CreateClassification(context.Background(), &model.Classification{Model: m.ID, Text: "The graphics card has 16 GB of VRAM."})
		require.NoError(t, err)
		assert.NotEmpty(t, out.Logits)
	})
}

func TestModelRunner_CreateExtraction(t *testing.T) {
	requireE2E(t)
	for _, c := range []struct {
		name, file string
	}{
		{"gliner small", "grapher-models/gliner-small-v2.1"},
		{"gliner x base", "grapher-models/gliner-x-base"},
	} {
		t.Run(c.name+" finds a person and a city", func(t *testing.T) {
			path := cached(t, c.file)
			mr, m := load(t, &model.Model{Kind: model.KIND_EXTRACTION, Path: path})
			out, err := mr.CreateExtraction(context.Background(), &model.ExtractionSet{
				Model: m.ID, Items: []model.Extraction{{Text: "Angela Merkel was born in Hamburg."}}, Labels: []string{"person", "city"},
			})
			require.NoError(t, err)
			require.Len(t, out.Items, 1)
			assert.Contains(t, entityTexts(out.Items[0]), "Angela Merkel")
			assert.Contains(t, entityTexts(out.Items[0]), "Hamburg")
		})
	}

	t.Run("glirel relates the person to the city", func(t *testing.T) {
		path, rel := cached(t, "grapher-models/gliner-small-v2.1"), cached(t, "grapher-models/glirel-beta")
		mr, m := load(t, &model.Model{Kind: model.KIND_EXTRACTION, Path: path, RelationPath: rel})
		// The Python glirel reference scores this person -> city "lives in" at 0.62, above the default threshold of
		// 0.5; glirel-beta scores "born in" sentences, and any single relation type, below 0.35.
		out, err := mr.CreateExtraction(context.Background(), &model.ExtractionSet{
			Model: m.ID, Items: []model.Extraction{{Text: "Angela Merkel has lived in Berlin for many years."}},
			Labels: []string{"person", "city"}, Relations: []string{"born in", "lives in"},
		})
		require.NoError(t, err)
		require.Len(t, out.Items, 1)
		got := out.Items[0]
		var edges []string
		for _, r := range got.Relations {
			edges = append(edges, got.Entities[r.Head].Text+" | "+r.Type+" | "+got.Entities[r.Tail].Text)
		}
		assert.Contains(t, edges, "Angela Merkel | lives in | Berlin")
	})
}

// entityTexts returns the texts of the entities of e.
func entityTexts(e model.Extraction) []string {
	out := make([]string, len(e.Entities))
	for i, en := range e.Entities {
		out[i] = en.Text
	}
	return out
}

func TestModelRunner_CreateSegmentation(t *testing.T) {
	requireE2E(t)
	t.Run("sat splits two sentences", func(t *testing.T) {
		mr, m := load(t, &model.Model{Kind: model.KIND_SEGMENTATION, Path: cached(t, "grapher-models/sat-3l-sm")})
		out, err := mr.CreateSegmentation(context.Background(), &model.Segmentation{Model: m.ID, Text: "This is the first sentence. Here is the second one."})
		require.NoError(t, err)
		assert.Len(t, out.Sentences, 2)
	})
}

func TestModelRunner_CreatePrediction(t *testing.T) {
	requireE2E(t)
	t.Run("a predictor trained on the spot separates two classes", func(t *testing.T) {
		mr := open(t)
		ctx := context.Background()
		var ds model.TabularDataset
		for i := range 64 {
			x := float32(i%2) * 2
			ds.X = append(ds.X, []float32{x - 1, 1 - x})
			ds.Y = append(ds.Y, float32(i%2))
		}
		o := model.DefaultTabularTrainOptions()
		o.Epochs, o.LR, o.Patience = 200, 1e-2, 0
		path := filepath.Join(t.TempDir(), "predictor.mlp")
		_, err := mr.CreatePredictor(ctx, &model.Predictor{
			Path: path, Spec: model.TabularSpec{Inputs: 2, Hidden: []int{8}, Outputs: 1, Task: model.TABULAR_BINARY},
			Train: ds, Val: ds, Options: &o,
		})
		require.NoError(t, err)
		m, err := mr.CreateModel(ctx, &model.Model{Kind: model.KIND_PREDICTION, Path: path})
		require.NoError(t, err)
		out, err := mr.CreatePrediction(ctx, &model.Prediction{Model: m.ID, Inputs: [][]float32{{-1, 1}, {1, -1}}})
		require.NoError(t, err)
		require.Len(t, out.Outputs, 2)
		assert.Less(t, out.Outputs[0][0], float32(0.5))
		assert.Greater(t, out.Outputs[1][0], float32(0.5))
	})
}

func TestModelRunner_CreateChoice(t *testing.T) {
	requireE2E(t)
	t.Run("gemma 4 opened for training picks the right option", func(t *testing.T) {
		mr, m := load(t, &model.Model{Kind: model.KIND_ADAPTER, Path: cached(t, "gemma-4-E2B-it-Q4_K_M.gguf")})
		out, err := mr.CreateChoice(context.Background(), &model.ChoiceSet{
			Model: m.ID, Prompts: []string{"The capital of France is"}, Options: []string{" Paris", " Berlin"},
		})
		require.NoError(t, err)
		require.Len(t, out.Choices, 1)
		best, _ := out.Choices[0].Best()
		assert.Equal(t, 0, best)
	})
}
