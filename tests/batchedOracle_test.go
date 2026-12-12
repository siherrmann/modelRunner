package tests

// batchedOracle_test.go builds the B=1 correctness oracle asked for in the
// "Make batched generation correct for big batches and long prompts"
// investigation: GenerateBatched run alone (B==1) is defined as correct;
// every sequence inside a larger, possibly-ragged batch must produce the
// IDENTICAL token stream it would get running alone, under greedy decoding
// (Temperature 0, RepetitionPenalty 1.0) with a fixed prompt and
// maxNewTokens. This turns every hypothesis in the investigation into a
// yes/no experiment instead of a code-reading argument.
//
// Needs a real GPU and the Gemma-4 E4B Q4_K_M checkpoint; skips when either
// is missing (same convention as longContext_test.go, which documents why
// this kind of test lives in tests/ rather than beside the engine: it loads
// a full checkpoint + multi-GB KV pool, and sharing a process with
// modalities/llm's unit suite reliably trips a Metal resource trap).
//
// Token identity is checked via the PER-TOKEN decoded text
// GenerateBatched's onToken callback already reports (Decode of exactly
// that one sampled token id) rather than re-deriving token ids: the
// tokenizer is deterministic, so two runs whose per-token decoded strings
// match at every position produce the same output for any purpose this
// investigation cares about, and comparing per-token strings (not just the
// final concatenated text) pinpoints the FIRST position two runs diverge at,
// which is exactly the signal needed to localize a bug.
//
// maxNewTokens in these tests is kept modest (well short of the ~1-ULP
// batched-vs-B=1 near-tied-logit divergence this file's own decode path
// already documents as an accepted norm elsewhere in the codebase -- a tiny
// floating-point non-associativity from a different GEMM row count/tiling
// occasionally flipping an actual near-tie, not a correctness bug). See
// batched.go's runPrefillTile-loop sync comment for the real bug this file
// found and fixed (a missing per-tile device sync that raced a tile's H2D
// writes against the previous tile's still-in-flight GPU reads of the same
// buffers -- SEVERE token-level corruption at any B>1 prefill needing 2+
// tiles, not the tiny FP-tie residual).
//
// KNOWN OPEN ITEM (not yet root-caused): TestBatchedOracle_RaggedLengths's
// short-sequence case still shows a small (single near-tied-digit) token
// divergence earlier than the uniform-length/same-B case does, consistent
// with the same class of FP noise but amplified by how many times a short
// sequence's tail position gets redundantly re-touched while the batch's
// longer sequences still have tiles left to run (see runPrefillTile's tile
// loop and its own doc comment on short sequences re-touching their last
// valid KV slot). The investigation's own suggested fix -- bounding each
// sequence's OWN prefill tiles at its own length instead of clamping through
// to maxPromptLen -- would cut that redundant re-touching and is the
// natural next step; it was not implemented in this pass.

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// TODO: add comment
func newOracleRunner(t *testing.T) *llm.ModelRunner {
	t.Helper()
	mr, err := llm.NewModelRunner(cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf"), llm.RunnerOptions{
		Platform:       gpuer.PLATFORM_AUTO,
		OffloadStorage: core.OFFLOAD_RAM,
		PinnedRatio:    1.0,
		KVBudgetBytes:  3 << 30,
	})
	require.NoError(t, err)
	t.Cleanup(func() { mr.Close() })
	return mr
}

// greedyOracleConfig is the ground-rule config from the investigation:
// greedy, no repetition penalty, so sampling is a pure function of the
// logits and any divergence is a divergence in the model's math, not in
// host-side sampling randomness.
var greedyOracleConfig = text.SamplingConfig{
	Temperature:       0,
	TopP:              0,
	TopK:              0,
	RepetitionPenalty: 1.0,
}

// TODO: add comment
func oracleTokenStream(t *testing.T, mr *llm.ModelRunner, prompts [][]int32, n int) [][]string {
	t.Helper()
	out := make([][]string, len(prompts))
	onTok := func(seq int, s string) {
		out[seq] = append(out[seq], s)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()
	_, err := mr.GenerateBatched(ctx, prompts, greedyOracleConfig, n, onTok, nil, nil)
	require.NoError(t, err)
	return out
}

// TODO: add comment
func runAlone(t *testing.T, mr *llm.ModelRunner, p []int32, n int) []string {
	t.Helper()
	return oracleTokenStream(t, mr, [][]int32{p}, n)[0]
}

func runBatched(t *testing.T, mr *llm.ModelRunner, ps [][]int32, n int) [][]string {
	t.Helper()
	return oracleTokenStream(t, mr, ps, n)
}

// TODO: add comment
func assertMatchesAlone(t *testing.T, mr *llm.ModelRunner, label string, prompt []int32, n int, batchedOut []string) {
	t.Helper()
	alone := runAlone(t, mr, prompt, n)
	m := len(alone)
	if len(batchedOut) < m {
		m = len(batchedOut)
	}
	for i := 0; i < m; i++ {
		if !assert.Equalf(t, alone[i], batchedOut[i], "%s: DIVERGES at token %d/%d\n  alone   =%v\n  batched =%v",
			label, i, n, alone, batchedOut) {
			return
		}
	}
	assert.Lenf(t, batchedOut, len(alone), "%s: length mismatch\n  alone   =%v\n  batched =%v", label, alone, batchedOut)
}

// TODO: add comment
func buildFillerPrompt(t *testing.T, mr *llm.ModelRunner, minTokens int) []int32 {
	t.Helper()
	var sb strings.Builder
	sb.WriteString("You are a careful assistant. Consider the following reference notes.\n")
	for i := 1; sb.Len() < minTokens*8; i++ {
		fmt.Fprintf(&sb, "Note %d: the reference value for entry %d is %d, category %q.\n",
			i, i, (i*97)%10007, []string{"alpha", "beta", "gamma", "delta"}[i%4])
	}
	toks, err := mr.Tokenizer.Encode(sb.String(), true, false)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(toks), minTokens, "filler text too short for requested prompt length")
	return toks[:minTokens]
}

// TODO: add comment
func TestBatchedOracle_BatchSizeSweep(t *testing.T) {
	requireE2E(t)
	mr := newOracleRunner(t)
	const n = 6
	const promptLen = 220
	prompt := buildFillerPrompt(t, mr, promptLen)

	for _, B := range []int{1, 2, 4, 8, 9, 12, 16} {
		B := B
		t.Run(fmt.Sprintf("B=%d", B), func(t *testing.T) {
			prompts := make([][]int32, B)
			for b := range prompts {
				prompts[b] = prompt
			}
			batched := runBatched(t, mr, prompts, n)
			for b := 0; b < B; b++ {
				assertMatchesAlone(t, mr, fmt.Sprintf("B=%d seq=%d", B, b), prompt, n, batched[b])
			}
		})
	}
}

// TODO: add comment
func TestBatchedOracle_RaggedLengths(t *testing.T) {
	requireE2E(t)
	mr := newOracleRunner(t)
	const n = 8
	long := buildFillerPrompt(t, mr, 1500)
	short := long[:200]

	t.Run("uniform_long", func(t *testing.T) {
		prompts := [][]int32{long, long, long}
		batched := runBatched(t, mr, prompts, n)
		for b := range prompts {
			assertMatchesAlone(t, mr, fmt.Sprintf("uniform seq=%d", b), long, n, batched[b])
		}
	})

	t.Run("ragged_long_short_short", func(t *testing.T) {
		prompts := [][]int32{long, short, short}
		batched := runBatched(t, mr, prompts, n)
		assertMatchesAlone(t, mr, "ragged seq=0(long)", long, n, batched[0])
		assertMatchesAlone(t, mr, "ragged seq=1(short)", short, n, batched[1])
		assertMatchesAlone(t, mr, "ragged seq=2(short)", short, n, batched[2])
	})
}

// TestBatchedOracle_WideBatch: sixteen copies of one 220-token prompt, whose
// prefill the tile choice splits across several tiles with a shrunk per-row
// ceiling, each produce the tokens the prompt gets alone.
func TestBatchedOracle_WideBatch(t *testing.T) {
	requireE2E(t)
	mr := newOracleRunner(t)
	const n = 6
	const promptLen = 220
	const B = 16
	prompt := buildFillerPrompt(t, mr, promptLen)
	prompts := make([][]int32, B)
	for b := range prompts {
		prompts[b] = prompt
	}

	batched := runBatched(t, mr, prompts, n)
	for b := 0; b < B; b++ {
		assertMatchesAlone(t, mr, fmt.Sprintf("B=%d seq=%d", B, b), prompt, n, batched[b])
	}
}
