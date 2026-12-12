package tests

// hybridBatched_test.go: a Qwen 3.5 hybrid model (Gated DeltaNet layers with a full-attention layer every fourth
// block) on the real GPU of the machine. A row past the end of its own prompt, a rejected guess of a speculative
// round and a row that resumes from its prefix checkpoint are all padding to the other rows of a batch, and
// padding must leave a row's recurrent state alone. The checkpoint is the random-weight toy of llmtest, so the
// checks need no download; they compare token streams, which a wrong recurrent state changes.
// Needs CODER_E2E=1.

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// hybridSeeds are seeds of llmtest.WriteTinyQwen35GGUF whose answers are long and varied enough that a wrong
// recurrent state shows.
var hybridSeeds = []int64{2, 6, 12}

// hybridRunner loads the toy hybrid checkpoint at path on the GPU of the machine.
func hybridRunner(t *testing.T, path string, o llm.RunnerOptions) *llm.ModelRunner {
	t.Helper()
	o.Platform = gpuer.PLATFORM_AUTO
	o.OffloadStorage = core.OFFLOAD_RAM
	o.KVBudgetBytes = 256 << 20
	mr, err := llm.NewModelRunner(path, o)
	require.NoError(t, err)
	t.Cleanup(func() { mr.Close() })
	return mr
}

// hybridTokens is n pseudo-random token ids of the toy vocabulary whose first period ids repeat, so a draft from
// the prompt has something to find when period < n.
func hybridTokens(seed, n, period int) []int32 {
	out := make([]int32, n)
	x := uint32(seed*2654435761 + 12345)
	for i := range out {
		if i >= period {
			out[i] = out[i-period]
			continue
		}
		x = x*1664525 + 1013904223
		out[i] = int32(x>>16) % 8
	}
	return out
}

func TestHybridBatched(t *testing.T) {
	requireE2E(t)
	ctx := context.Background()
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}

	t.Run("a ragged batch answers every row as it does alone", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			path := llmtest.WriteTinyQwen35GGUF(t, 4, seed)
			for _, kvq := range []string{"fp32", "q8_0"} {
				mr := hybridRunner(t, path, llm.RunnerOptions{KVQuant: kvq})
				prompts := [][]int32{hybridTokens(1, 150, 150), hybridTokens(2, 9, 9), hybridTokens(3, 70, 70), hybridTokens(4, 33, 33)}
				want := make([]string, len(prompts))
				for i, p := range prompts {
					out, err := mr.GenerateBatched(ctx, [][]int32{p}, cfg, 24, nil, nil, nil)
					require.NoError(t, err)
					want[i] = out[0]
				}
				got, err := mr.GenerateBatched(ctx, prompts, cfg, 24, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, want, got, "seed %d kv %s", seed, kvq)
			}
		}
	})

	t.Run("jacobi rounds answer every row as plain decoding alone does", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			mr := hybridRunner(t, llmtest.WriteTinyQwen35GGUF(t, 4, seed), llm.RunnerOptions{KVQuant: "fp32"})
			prompts := [][]int32{hybridTokens(1, 50, 6), hybridTokens(2, 21, 4), hybridTokens(3, 33, 9)}
			budgets := []int{48, 20, 36}
			alone := make([]string, len(prompts))
			for i, p := range prompts {
				out, err := mr.GenerateBatched(ctx, [][]int32{p}, cfg, 1, nil, nil,
					&llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets[i : i+1], Speculative: []string{"off"}})
				require.NoError(t, err)
				alone[i] = out[0]
			}
			for _, rows := range [][]int{{0}, {1}, {2}, {0, 1, 2}} {
				ps, bs, want := make([][]int32, len(rows)), make([]int, len(rows)), make([]string, len(rows))
				for i, r := range rows {
					ps[i], bs[i], want[i] = prompts[r], budgets[r], alone[r]
				}
				var st llm.BatchedStats
				got, err := mr.GenerateBatched(ctx, ps, cfg, 1, nil, &st,
					&llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: bs, Speculative: []string{"jacobi"}, JacobiWindow: 4})
				require.NoError(t, err)
				require.Equal(t, want, got, "seed %d rows %v", seed, rows)
				require.Greater(t, st.SpecDrafted, 0, "seed %d rows %v: jacobi never drafted", seed, rows)
			}
		}
	})

	t.Run("a batch resumes every row from its own prefix checkpoint and answers as a cold call", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			path := llmtest.WriteTinyQwen35GGUF(t, 4, seed)
			cached := hybridRunner(t, path, llm.RunnerOptions{KVQuant: "fp32", KVCacheSeqs: 4})
			plain := hybridRunner(t, path, llm.RunnerOptions{KVQuant: "fp32"})
			run := func(prompts ...[]int32) llm.BatchedStats {
				var st llm.BatchedStats
				got, err := cached.GenerateBatched(ctx, prompts, cfg, 12, nil, &st, nil)
				require.NoError(t, err)
				want, err := plain.GenerateBatched(ctx, prompts, cfg, 12, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, want, got, "seed %d: the cache must not change the output", seed)
				return st
			}
			a, c := hybridTokens(1, 80, 80), hybridTokens(3, 70, 70)
			run(a)
			run(c)
			st := run(append(c[:len(c):len(c)], hybridTokens(9, 12, 12)...), append(a[:len(a):len(a)], hybridTokens(8, 12, 12)...))
			require.GreaterOrEqual(t, st.CachedTokens, len(a)+len(c)-4, "seed %d: both rows resume from a checkpoint", seed)
		}
	})
}
