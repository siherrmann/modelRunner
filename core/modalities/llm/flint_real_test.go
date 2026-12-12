package llm

// Real-checkpoint tests for Recursive Flint (26 GB, ROCm, ~10 minutes to load on a cold disk): CODER_E2E=1 and
// flint-int4-q4_1.gguf in .cache. One load serves every subtest.

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
)

func flintGen(t *testing.T, p *ModelRunner, prompt string, maxTok int, spec []string) (string, BatchedStats, time.Duration) {
	t.Helper()
	t0 := time.Now()
	var st BatchedStats
	out, _, err := p.CreateCompletion(context.Background(), []Row{{Prompt: prompt}}, CompletionOptions{Config: text.SamplingConfig{Temperature: 0, TopP: 1, RepetitionPenalty: 1}, MaxTokens: maxTok, Speculative: spec, DraftTokens: 4, JacobiWindow: 4}, nil, &st)
	require.NoError(t, err)
	return out[0], st, time.Since(t0)
}

func TestFlintRealModel(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint on the real backend: set CODER_E2E=1")
	}
	path := filepath.Join("..", "..", "..", ".cache", "flint-int4-q4_1.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skip("flint-int4-q4_1.gguf not in .cache")
	}
	// The expert store's pinned host tier and the VRAM it spills into are what this checkpoint is sized for.
	if gpuer.DetectPlatform() != gpuer.PLATFORM_RO_CM {
		t.Skipf("Recursive Flint needs ROCm; this host's GPU is %v", gpuer.DetectPlatform())
	}
	p, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_RO_CM})
	require.NoError(t, err)
	defer p.Close()

	var offOut string
	t.Run("capital_of_france", func(t *testing.T) {
		out, _, _ := flintGen(t, p, "What is the capital of France?", 400, []string{"off"})
		assert.Contains(t, out, "Paris")
		offOut = out
	})
	t.Run("jacobi_matches_off", func(t *testing.T) {
		out, _, _ := flintGen(t, p, "What is the capital of France?", 400, []string{"jacobi"})
		assert.Equal(t, offOut, out, "greedy output with --speculative jacobi must equal off")
	})
}
