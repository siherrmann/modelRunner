// End-to-end Gemma 4 E4B image -> text test through both supported weight
// sources: GGUF text decoder + mmproj GGUF, and the full safetensors
// checkpoint. Skips before touching the GPU unless enabled:
//
//	CODER_E2E=1   enable
//
// The audio test transcribes the first sentence of speech.wav the same way.
//
// Run: CODER_E2E=1 go test -count=1 -timeout 900s ./tests/modalities/vlm/...
package vlm_test

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

const (
	gemma4GGUF        = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
	gemma4MMProj      = "../../../.cache/mmproj-gemma-4-E4B-it-BF16.gguf"
	gemma4Safetensors = "../../../.cache/gemma-4-E4B-it/model.safetensors"
	mountainImage     = "../../../.cache/test_mountain.jpg"
	speechClip        = "../../../.cache/speech.wav"
	speechMP3         = "../../../.cache/speech.mp3"
)

func requireFiles(t *testing.T, paths ...string) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run the real-model e2e test")
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("missing fixture %s: %v", p, err)
		}
	}
}

func TestGiveSenses_gemma4(t *testing.T) {
	t.Run("an image", func(t *testing.T) {
		describe := func(t *testing.T, r *llm.ModelRunner) {
			out, _ := ask(t, r, mountainImage, "", "Describe this image in one sentence.", 32)
			low := strings.ToLower(out)
			assert.True(t, strings.Contains(low, "mountain") || strings.Contains(low, "peak") || strings.Contains(low, "valley"),
				"answer should describe the mountain scene: %q", out)
		}

		t.Run("gguf plus mmproj", func(t *testing.T) {
			requireFiles(t, gemma4GGUF, gemma4MMProj, mountainImage)
			r := sensing(t, gemma4GGUF, gemma4MMProj, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})
			describe(t, r)
		})

		t.Run("safetensors checkpoint", func(t *testing.T) {
			requireFiles(t, gemma4Safetensors, mountainImage)
			r := sensing(t, gemma4Safetensors, "", llm.RunnerOptions{WeightQuant: "q4_k", Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})
			describe(t, r)
		})
	})

	t.Run("an audio clip", func(t *testing.T) {
		transcribe := func(t *testing.T, r *llm.ModelRunner) {
			out, _ := ask(t, r, "", speechClip, "Transcribe this audio.", 24)
			low := strings.ToLower(out)
			assert.Contains(t, low, "happening in our world", "transcript should start with the clip's first sentence: %q", out)
		}

		t.Run("gguf plus mmproj", func(t *testing.T) {
			requireFiles(t, gemma4GGUF, gemma4MMProj, speechClip)
			r := sensing(t, gemma4GGUF, gemma4MMProj, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})
			transcribe(t, r)
		})

		t.Run("safetensors checkpoint", func(t *testing.T) {
			requireFiles(t, gemma4Safetensors, speechClip)
			r := sensing(t, gemma4Safetensors, "", llm.RunnerOptions{WeightQuant: "q4_k", Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})
			transcribe(t, r)
		})
	})

	t.Run("an mp3 clip", func(t *testing.T) {
		requireFiles(t, gemma4GGUF, gemma4MMProj, speechMP3)
		r := sensing(t, gemma4GGUF, gemma4MMProj, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})
		out, _ := ask(t, r, "", speechMP3, "Transcribe this audio.", 24)
		assert.Contains(t, strings.ToLower(out), "happening in our world", "mp3 transcript should start with the clip's first sentence: %q", out)
	})

	t.Run("an image and an audio clip together", func(t *testing.T) {
		requireFiles(t, gemma4GGUF, gemma4MMProj, mountainImage, speechClip)
		r := sensing(t, gemma4GGUF, gemma4MMProj, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false})

		// image block first, audio block second, then the instruction (~1000 media
		// tokens). Each case names what the answer must cover; the order of the
		// asks must not matter for either modality to arrive.
		scene := []string{"mountain", "peak", "valley", "lake", "landscape"}
		speech := []string{"happening in our world", "masses of people"}
		cases := []struct {
			prompt string
			covers [][]string
		}{
			{"What does the picture show, and what is the speaker saying?", [][]string{scene, speech}},
			{"Describe the image in one sentence, then transcribe the audio.", [][]string{scene, speech}},
			{"First, describe the image in one sentence. Then transcribe the audio.", [][]string{scene, speech}},
			{"Describe the image in one sentence.", [][]string{scene}},
			{"Transcribe the audio.", [][]string{speech}},
		}
		for _, c := range cases {
			t.Run(c.prompt, func(t *testing.T) {
				out, _ := ask(t, r, mountainImage, speechClip, c.prompt, 320)
				require.NotEmpty(t, strings.TrimSpace(out), "an empty answer means the turn ended immediately")
				low := strings.ToLower(out)
				for _, any := range c.covers {
					found := false
					for _, w := range any {
						found = found || strings.Contains(low, w)
					}
					assert.True(t, found, "answer should mention one of %v: %q", any, out)
				}
			})
		}
	})
}

// sensing loads the model at path with its towers: those of tower, or with ""
// those that lie next to it.
func sensing(t *testing.T, path, tower string, o llm.RunnerOptions) *llm.ModelRunner {
	t.Helper()
	r, err := llm.NewModelRunner(path, o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	if tower == "" {
		require.NoError(t, vlm.GiveSenses(r, path))
	} else {
		require.NoError(t, vlm.GiveSensesFrom(r, tower))
	}
	return r
}

// ask is what r greedily answers to prompt about an image and an audio clip
// ("" for none).
func ask(t *testing.T, r *llm.ModelRunner, img, clip, prompt string, maxTokens int) (string, llm.BatchedStats) {
	t.Helper()
	row := llm.Row{Prompt: prompt}
	if img != "" {
		f, err := image.OpenFile(img)
		require.NoError(t, err)
		row.Images = []*image.File{f}
	}
	if clip != "" {
		c, err := audio.OpenClip(clip)
		require.NoError(t, err)
		row.Audio = []*audio.Clip{c}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	var st llm.BatchedStats
	out, _, err := r.CreateCompletion(ctx, []llm.Row{row}, llm.CompletionOptions{MaxTokens: maxTokens, Config: text.SamplingConfig{RepetitionPenalty: 1}}, nil, &st)
	require.NoError(t, err)
	t.Logf("answer: %q", out[0])
	return out[0], st
}
