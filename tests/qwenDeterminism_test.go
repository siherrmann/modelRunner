package tests

// Qwen3.5/3.8 generation must be reproducible: the same prompt, at temperature
// 0, from one model load, must produce the same text every time.
//
// It does not. This test is the reproduction, and it is written to FAIL while
// that is true rather than to be skipped — the bug is long-standing, survives
// across processes, and is the single largest correctness problem in the repo.
//
// What is established so far:
//
//   - It varies WITHIN one process from one model load, so it is not
//     per-process initialisation (allocation addresses, page contents).
//   - No NaN or Inf reaches the decode hidden state, yet that hidden state
//     already differs between runs BEFORE the first token is sampled — so the
//     divergence happens during prefill.
//   - It is not weight streaming (all 65 layers are resident) and not GPU QoS
//     (background and default measure the same).
//   - Two real bugs found on the way were fixed and BOTH helped without curing
//     it: mg_dn_tg_sum reused its threadgroup scratch with no barrier before
//     the write, and persistentPool zeroed by multiplying by 0.0, which cannot
//     clear a NaN or Inf and so carried a poisoned DeltaNet recurrence state
//     from one generation into the next.
//
// The next step is to bisect WHICH layer first diverges between two runs in one
// process, by dumping per-layer activations — the divergence is in prefill, so
// it is one of the 65 layers' ops, and the DeltaNet sublayer is the prime
// suspect because it is the only stateful one and the only thing Gemma (which
// is byte-identical run to run) does not have.

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func TestQwenGenerationIsReproducible(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, QWEN_HYBRID_MODEL)

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform:       gpuer.PLATFORM_AUTO,
		OffloadStorage: core.OFFLOAD_RAM,
	})
	require.NoError(t, err)
	defer mr.Close()

	const prompt = "What is the capital of France?"
	const iters = 6

	outs := make([]string, 0, iters)
	for i := 0; i < iters; i++ {
		out, err := completeOne(context.Background(), mr, prompt, llm.CompletionOptions{Config: greedy, MaxTokens: 12}, nil)
		require.NoError(t, err, "iteration %d failed outright", i)
		outs = append(outs, strings.TrimSpace(out))
		t.Logf("iter %d: %q", i, outs[i])
	}

	for i := 1; i < len(outs); i++ {
		require.Equal(t, outs[0], outs[i],
			"generation %d differs from generation 0 on identical input at temperature 0 — "+
				"the forward pass is not reproducible", i)
	}
}
