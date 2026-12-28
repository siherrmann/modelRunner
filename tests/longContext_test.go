package tests

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// TODO: add comment
func TestLongContextPastLegacyCeiling(t *testing.T) {
	requireE2E(t)
	const legacyCeiling = 4096

	modelPath := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform:       gpuer.PLATFORM_AUTO,
		OffloadStorage: core.OFFLOAD_RAM,
		PinnedRatio:    1.0,
		KVBudgetBytes:  3 << 30,
	})
	require.NoError(t, err)
	defer mr.Close()

	slots, why, err := mr.ContextSlots()
	require.NoError(t, err)
	t.Logf("resolved context: %s", why)
	require.Greater(t, int(slots), legacyCeiling,
		"this test is meaningless unless the resolver grants more than the old %d-token ceiling", legacyCeiling)

	var sb strings.Builder
	sb.WriteString("Background notes, for reference only.\n")
	for i := 1; i <= 250; i++ {
		fmt.Fprintf(&sb, "Note %d: reference entry number %d, code %d.\n", i, i, i*7%1000)
	}
	sb.WriteString("\nEnd of notes.\n\nWhat is the capital of France?")

	toks, err := mr.Tokenizer.Encode(sb.String(), true, false)
	require.NoError(t, err)
	t.Logf("prompt is %d tokens (old ceiling was %d)", len(toks), legacyCeiling)
	require.Greater(t, len(toks), legacyCeiling,
		"prompt must cross the old ceiling for this test to mean anything")
	require.Less(t, len(toks), int(slots), "prompt must still fit the resolved context")

	got, err := completeOne(context.Background(), mr, sb.String(), llm.CompletionOptions{Config: greedy, MaxTokens: 32}, nil)
	require.NoError(t, err, "generation past the old ceiling must succeed")
	got = strings.TrimSpace(got)
	t.Logf("generated: %q", got)
	require.NotEmpty(t, got)

	assert.Contains(t, got, "Paris",
		"the question sits past token %d; not answering it is the symptom of KV writes being dropped past the ceiling: %q",
		legacyCeiling, got)

	assert.False(t, isDegenerateRepetition(got), "output degenerated into a repeated phrase: %q", got)
}

// TODO: add comment
func isDegenerateRepetition(s string) bool {
	words := strings.Fields(strings.ToLower(s))
	if len(words) < 12 {
		return false
	}
	for n := 3; n <= 10 && n*3 <= len(words); n++ {
		counts := map[string]int{}
		for i := 0; i+n <= len(words); i++ {
			counts[strings.Join(words[i:i+n], " ")]++
		}
		for _, c := range counts {
			if c*n >= (len(words)*2)/3 && c >= 3 {
				return true
			}
		}
	}
	return false
}

// TODO: add comment
func TestLongContextFlashKV(t *testing.T) {
	requireE2E(t)
	const legacyCeiling = 4096

	modelPath := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform:       gpuer.PLATFORM_AUTO,
		OffloadStorage: core.OFFLOAD_RAM,
		PinnedRatio:    1.0,
		KVBudgetBytes:  512 << 20,
		KVOffload:      core.KV_OFFLOAD_DISK,
	})
	require.NoError(t, err)
	defer mr.Close()

	slots, why, err := mr.ContextSlots()
	require.NoError(t, err)
	t.Logf("resolved context (flash-backed): %s", why)
	if int(slots) <= legacyCeiling {
		t.Skipf("volume cannot hold a cache past the old ceiling (%s); nothing to prove here", why)
	}

	var sb strings.Builder
	sb.WriteString("Background notes, for reference only.\n")
	for i := 1; i <= 250; i++ {
		fmt.Fprintf(&sb, "Note %d: reference entry number %d, code %d.\n", i, i, i*7%1000)
	}
	sb.WriteString("\nEnd of notes.\n\nWhat is the capital of France?")

	toks, err := mr.Tokenizer.Encode(sb.String(), true, false)
	require.NoError(t, err)
	t.Logf("prompt is %d tokens, context %d", len(toks), int(slots))
	require.Greater(t, len(toks), legacyCeiling)
	require.Less(t, len(toks), int(slots))

	got, err := completeOne(context.Background(), mr, sb.String(), llm.CompletionOptions{Config: greedy, MaxTokens: 32}, nil)
	require.NoError(t, err, "generation against a file-backed KV cache must succeed")
	got = strings.TrimSpace(got)
	t.Logf("generated: %q", got)
	require.NotEmpty(t, got)

	assert.Contains(t, got, "Paris",
		"file-backed KV must behave identically to in-memory KV; not answering means the mapping is not being read back correctly: %q", got)
	assert.False(t, isDegenerateRepetition(got),
		"output degenerated into a repeated phrase, the signature of a KV cache that is not being written: %q", got)
}
