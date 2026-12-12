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

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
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

func TestGemma4Runner_CreateCompletion(t *testing.T) {
	t.Run("an image", func(t *testing.T) {
		describe := func(t *testing.T, r *vlm.Gemma4Runner) {
			out, err := r.CreateCompletion(context.Background(), mountainImage, "", "Describe this image in one sentence.", 32, nil, nil)
			require.NoError(t, err)
			t.Logf("answer: %q", out)
			low := strings.ToLower(out)
			assert.True(t, strings.Contains(low, "mountain") || strings.Contains(low, "peak") || strings.Contains(low, "valley"),
				"answer should describe the mountain scene: %q", out)
		}

		t.Run("gguf plus mmproj", func(t *testing.T) {
			requireFiles(t, gemma4GGUF, gemma4MMProj, mountainImage)
			r, err := vlm.NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4GGUF, gemma4MMProj)
			require.NoError(t, err)
			defer r.Close()
			describe(t, r)
		})

		t.Run("safetensors checkpoint", func(t *testing.T) {
			requireFiles(t, gemma4Safetensors, mountainImage)
			r, err := vlm.NewGemma4Runner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4Safetensors)
			require.NoError(t, err)
			defer r.Close()
			describe(t, r)
		})
	})

	t.Run("an audio clip", func(t *testing.T) {
		transcribe := func(t *testing.T, r *vlm.Gemma4Runner) {
			out, err := r.CreateCompletion(context.Background(), "", speechClip, "Transcribe this audio.", 24, nil, nil)
			require.NoError(t, err)
			t.Logf("transcript: %q", out)
			low := strings.ToLower(out)
			assert.Contains(t, low, "happening in our world", "transcript should start with the clip's first sentence: %q", out)
		}

		t.Run("gguf plus mmproj", func(t *testing.T) {
			requireFiles(t, gemma4GGUF, gemma4MMProj, speechClip)
			r, err := vlm.NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4GGUF, gemma4MMProj)
			require.NoError(t, err)
			defer r.Close()
			transcribe(t, r)
		})

		t.Run("safetensors checkpoint", func(t *testing.T) {
			requireFiles(t, gemma4Safetensors, speechClip)
			r, err := vlm.NewGemma4Runner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4Safetensors)
			require.NoError(t, err)
			defer r.Close()
			transcribe(t, r)
		})
	})

	t.Run("an mp3 clip", func(t *testing.T) {
		requireFiles(t, gemma4GGUF, gemma4MMProj, speechMP3)
		r, err := vlm.NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4GGUF, gemma4MMProj)
		require.NoError(t, err)
		defer r.Close()
		out, err := r.CreateCompletion(context.Background(), "", speechMP3, "Transcribe this audio.", 24, nil, nil)
		require.NoError(t, err)
		t.Logf("mp3 transcript: %q", out)
		assert.Contains(t, strings.ToLower(out), "happening in our world", "mp3 transcript should start with the clip's first sentence: %q", out)
	})

	t.Run("an image and an audio clip together", func(t *testing.T) {
		requireFiles(t, gemma4GGUF, gemma4MMProj, mountainImage, speechClip)
		r, err := vlm.NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, gemma4GGUF, gemma4MMProj)
		require.NoError(t, err)
		defer r.Close()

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
				out, err := r.CreateCompletion(context.Background(), mountainImage, speechClip, c.prompt, 320, nil, nil)
				require.NoError(t, err)
				t.Logf("answer: %q", out)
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
