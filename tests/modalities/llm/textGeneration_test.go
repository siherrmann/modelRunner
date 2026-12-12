package llm_test

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// greedy is plain greedy decoding without a repetition penalty.
var greedy = text.SamplingConfig{TopP: 1, RepetitionPenalty: 1, TopK: 1}

// MODEL is the Gemma 4 E4B checkpoint of the repository's .cache folder.
const MODEL = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"

// e2eModel skips unless CODER_E2E=1 and the model file exists. It runs before
// any GPU access.
func e2eModel(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run the real-model e2e test")
	}
	p := MODEL
	if st, err := os.Stat(p); err != nil || st.Size() < 1<<20 {
		t.Skipf("model file %s not present: %v", p, err)
	}
	return p
}

func TestModelRunner_CreateCompletion(t *testing.T) {
	modelPath := e2eModel(t)

	t.Run("gemma4 answers the France prompt with 16 tokens", func(t *testing.T) {
		mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO})
		require.NoError(t, err)
		defer mr.Close()

		prompt := "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
		toks, err := mr.Tokenizer.Encode(prompt, true, true)
		require.NoError(t, err)

		ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
		defer cancel()
		var st llm.BatchedStats
		out, err := mr.GenerateBatched(ctx, [][]int32{toks}, greedy, 16, nil, &st, nil)
		require.NoError(t, err)

		n, text := st.DecodeTokens, out[0]
		t.Logf("generated %d tokens: %q", n, text)
		assert.LessOrEqual(t, n, 16)
		assert.Greater(t, n, 0)
		assert.Contains(t, text, "Paris")
	})

	t.Run("gemma4 stops at the end-of-turn token and emits nothing after the answer", func(t *testing.T) {
		mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO})
		require.NoError(t, err)
		defer mr.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
		defer cancel()
		var streamed string
		out, _, err := mr.CreateCompletion(ctx, []llm.Row{{Prompt: "What is the capital of France?"}}, llm.CompletionOptions{Config: greedy, MaxTokens: 16}, func(_ int, tok string) { streamed += tok }, nil)
		require.NoError(t, err)
		assert.Equal(t, "The capital of France is **Paris**.", strings.TrimSpace(out[0]))
		assert.Equal(t, strings.TrimSpace(out[0]), strings.TrimSpace(streamed))
	})
}
