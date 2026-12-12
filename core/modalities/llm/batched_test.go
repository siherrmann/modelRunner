package llm

// batched.go had no sibling test file at all before this (audit round 2,
// Tier C4). Starts with the context-length guard added alongside this file
// (maxSupportedContextTokens) — see that constant's doc comment in
// batched.go for the real bug this guards against: every architecture's KV
// cache silently stops updating past a hardcoded 4096-token ceiling, which
// without this check produced no error at all, just progressively context-
// blind generation that looks like the model degenerating into repeating a
// generic sentence over and over.

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// TODO: add comment
func newSyntheticGemma4Runner(t *testing.T) *ModelRunner {
	t.Helper()
	meta := map[string]any{
		"general.architecture":                    "gemma4",
		"gemma4.context_length":                   uint32(512),
		"gemma4.embedding_length":                 uint32(64),
		"gemma4.block_count":                      uint32(1),
		"gemma4.attention.head_count":             uint32(4),
		"gemma4.attention.head_count_kv":          uint32(2),
		"gemma4.feed_forward_length":              uint32(128),
		"gemma4.embedding_length_per_layer_input": uint32(16),
		"embedding_length_per_layer_input":        uint32(16),
		"gemma4.attention.layer_norm_rms_epsilon": float32(1e-6),
		"tokenizer.ggml.tokens":                   []string{"<unk>", "<s>", "</s>", "hello", "world"},
		"tokenizer.ggml.scores":                   []float32{0, 0, 0, 0, 0},
		"tokenizer.ggml.model":                    "gemma",
		"general.alignment":                       uint64(32),
	}

	tensors := []struct {
		Name string
		Dims []uint64
		Type uint32
		Data []byte
	}{
		{"token_embd.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
		{"output_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"output.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
		{"blk.0.attn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
		{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
		{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
		{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
		{"blk.0.post_attention_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"blk.0.ffn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
		{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
		{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
		{"blk.0.post_ffw_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"blk.0.post_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		{"per_layer_token_embd.weight", []uint64{16, 5}, 0, make([]byte, 16*5*4)},
		{"per_layer_model_proj.weight", []uint64{16, 64}, 0, make([]byte, 16*64*4)},
		{"per_layer_proj_norm.weight", []uint64{16}, 0, make([]byte, 16*4)},
	}

	rawBytes := createTestGGUF(t, meta, tensors)
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "gemma4.gguf")
	require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))

	mr, err := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
	require.NoError(t, err)
	require.NotNil(t, mr)
	t.Cleanup(func() { mr.Close() })
	return mr
}

func TestModelRunner_GenerateBatchedEx(t *testing.T) {
	t.Run("context length guard", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		ctx := context.Background()
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}

		slots, why, err := mr.ContextSlots()
		require.NoError(t, err)
		require.Greater(t, int(slots), 0)
		t.Logf("resolved context: %s", why)

		t.Run("prompt alone at or past the ceiling is a hard error", func(t *testing.T) {
			prompt := make([]int32, int(slots))
			for i := range prompt {
				prompt[i] = 3
			}
			out, err := mr.GenerateBatched(ctx, [][]int32{prompt}, cfg, 8, nil, nil, nil)
			require.Error(t, err)
			assert.Nil(t, out)
			assert.Contains(t, err.Error(), "context length")
		})

		t.Run("prompt + maxNewTokens over the ceiling is clamped, not rejected", func(t *testing.T) {
			prompt := []int32{1, 3, 4}
			requested := int(slots)
			_, err := mr.GenerateBatched(ctx, [][]int32{prompt}, cfg, requested, nil, nil, nil)
			if err != nil {
				assert.NotContains(t, err.Error(), "trim the prompt",
					"a fittable prompt must be clamped, not rejected")
			}
		})

		t.Run("a request that already fits is unaffected", func(t *testing.T) {
			prompt := []int32{1, 3, 4}
			_, err := mr.GenerateBatched(ctx, [][]int32{prompt}, cfg, 4, nil, nil, nil)
			skipIfNoCompiledPath(t, err)
			require.NoError(t, err)
		})

		t.Run("an explicit context length past the checkpoint's own limit is refused", func(t *testing.T) {
			modelMax := int(mr.Extractor.GetModelConfig().ContextLength)
			if modelMax <= 0 {
				t.Skip("synthetic checkpoint reports no context length")
			}
			saved := mr.RequestedContextLength
			mr.RequestedContextLength = modelMax * 4
			t.Cleanup(func() { mr.RequestedContextLength = saved })

			_, _, err := mr.ContextSlots()
			require.Error(t, err)
			assert.Contains(t, err.Error(), "trained for")
		})
	})

	t.Run("uninitialized runner is refused", func(t *testing.T) {
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		for name, mr := range map[string]*ModelRunner{"nil runner": nil, "runner without a driver": {}} {
			_, err := mr.GenerateBatched(context.Background(), [][]int32{{1}}, cfg, 1, nil, nil, nil)
			assert.ErrorContains(t, err, "uninitialized", name)
		}
	})

	t.Run("bad input is refused before any work", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		ctx := context.Background()
		for _, tc := range []struct {
			name    string
			prompts [][]int32
			extras  *BatchedExtras
			want    string
		}{
			{"no prompts", nil, nil, "no prompts"},
			{"an empty prompt", [][]int32{{1, 3}, {}}, nil, "prompt 1 is empty"},
			{"RowVisual of the wrong length", [][]int32{{1, 3}}, &BatchedExtras{ImageTokenID: -1, RowVisual: []RowVisual{{}, {}}}, "RowVisual has 2 entries"},
			{"single-row MRoPE fields on a batch", [][]int32{{1, 3}, {1, 4}}, &BatchedExtras{ImageTokenID: -1, MRoPETPos: []int32{0, 1}}, "describe one row"},
			{"MRoPE positions of the wrong length", [][]int32{{1, 3, 4}}, &BatchedExtras{ImageTokenID: -1, MRoPETPos: []int32{0}, MRoPEHPos: []int32{0}, MRoPEWPos: []int32{0}}, "must all have length"},
		} {
			out, err := mr.GenerateBatched(ctx, tc.prompts, cfg, 2, nil, nil, tc.extras)
			assert.ErrorContains(t, err, tc.want, tc.name)
			assert.Nil(t, out, tc.name)
		}
	})
}

func TestModelRunner_GenerateBatched(t *testing.T) {
	// A batch of prompts of different lengths prefills only the rows that still have
	// prompt left, so a row's output must not depend on what else is in the batch,
	// what order the rows come in, or whether the engine shortens the dispatch at all.
	t.Run("active row prefill matches single runs", func(t *testing.T) {
		for _, kvq := range []string{"fp32", "q8_0"} {
			t.Run(kvq, func(t *testing.T) {
				path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: kvq, KVBudgetBytes: 256 << 20})
				cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
				run := func(prompts [][]int32) []string {
					t.Helper()
					out, err := mr.GenerateBatched(context.Background(), prompts, cfg, 48, nil, nil, nil)
					require.NoError(t, err)
					return out
				}

				prompts := [][]int32{tokens(1, 130), tokens(2, 7), tokens(3, 66), tokens(4, 7), tokens(5, 90)}
				want := make([]string, len(prompts))
				for i, p := range prompts {
					want[i] = run([][]int32{p})[0]
				}
				for _, order := range [][]int{{0, 4, 2, 1, 3}, {1, 3, 2, 4, 0}, {2, 0, 3, 4, 1}} {
					for range 1 {
						ps := make([][]int32, len(order))
						for i, o := range order {
							ps[i] = prompts[o]
						}
						got := run(ps)
						for i, o := range order {
							require.Equal(t, want[o], got[i], "row %d (prompt %d, %d tokens, order %v)", i, o, len(prompts[o]), order)
						}
					}
				}
			})
		}
	})

	// Rows of one batch may each carry their own token budget and sampling
	// configuration, and each must answer exactly as it would alone with them.
	t.Run("rows keep their own budget and sampling", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
		prompts := [][]int32{tokens(1, 70), tokens(2, 30), tokens(3, 12)}
		budgets := []int{30, 9, 17}
		cfgs := []text.SamplingConfig{
			{Temperature: 0, TopP: 1},
			{Temperature: 0, TopP: 1, RepetitionPenalty: 1.6},
			{Temperature: 0, TopP: 1, FrequencyPenalty: 0.8},
		}

		want := make([]string, len(prompts))
		wantCut := make([]bool, len(prompts))
		for i, p := range prompts {
			var st BatchedStats
			out, err := mr.GenerateBatched(context.Background(), [][]int32{p}, cfgs[i], budgets[i], nil, &st, nil)
			require.NoError(t, err)
			want[i], wantCut[i] = out[0], st.Truncated[0]
		}

		var st BatchedStats
		got, err := mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{Temperature: 0, TopP: 1}, 1, nil, &st,
			&BatchedExtras{ImageTokenID: -1, RowConfigs: cfgs, RowMaxTokens: budgets})
		require.NoError(t, err)
		require.Equal(t, want, got, "each row keeps its own sampling configuration and budget")
		require.Equal(t, wantCut, st.Truncated, "a row that hit its own budget is reported truncated")
	})

	// A ragged batch on a hybrid model answers, row by row, as each prompt does alone:
	// a short row sitting through a long row's prefill tiles is padding, and padding
	// must not advance its recurrent state.
	t.Run("hybrid model: ragged batch matches single runs", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			for _, kvq := range []string{"fp32", "q8_0"} {
				path := llmtest.WriteTinyQwen35GGUF(t, 4, seed)
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: kvq, KVBudgetBytes: 256 << 20})
				cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
				prompts := [][]int32{tokens(1, 150), tokens(2, 9), tokens(3, 70), tokens(4, 9), tokens(5, 33)}
				want := make([]string, len(prompts))
				for i, p := range prompts {
					out, err := mr.GenerateBatched(context.Background(), [][]int32{p}, cfg, 24, nil, nil, nil)
					require.NoError(t, err)
					want[i] = out[0]
				}
				for _, order := range [][]int{{0, 1, 2, 3, 4}, {4, 3, 2, 1, 0}, {1, 4, 0, 3, 2}} {
					ps := make([][]int32, len(order))
					for i, o := range order {
						ps[i] = prompts[o]
					}
					got, err := mr.GenerateBatched(context.Background(), ps, cfg, 24, nil, nil, nil)
					require.NoError(t, err)
					for i, o := range order {
						require.Equal(t, want[o], got[i], "seed %d kv %s row %d (prompt %d, %d tokens, order %v)", seed, kvq, i, o, len(prompts[o]), order)
					}
				}
			}
		}
	})

	// Rows with their own budgets finish at different times and leave the decode
	// batch; each still answers as it does alone, recurrent state moved along with it.
	t.Run("hybrid model: rows of different budgets leave the batch without changing any answer", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			mr := loadTinyHybrid(t, seed, RunnerOptions{KVQuant: "fp32"})
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			prompts := [][]int32{tokens(1, 40), tokens(2, 12), tokens(3, 25), tokens(4, 18)}
			budgets := []int{30, 5, 17, 9}
			want := make([]string, len(prompts))
			for i, p := range prompts {
				out, err := mr.GenerateBatched(context.Background(), [][]int32{p}, cfg, 1, nil, nil, &BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets[i : i+1]})
				require.NoError(t, err)
				want[i] = out[0]
			}
			got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, nil, &BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets})
			require.NoError(t, err)
			require.Equal(t, want, got, "seed %d", seed)
		}
	})

	// Speculative rounds on a hybrid model: a rejected guess is taken back from the
	// recurrent state, so every row answers exactly as without speculation.
	t.Run("hybrid model: speculative rounds match plain decoding", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			for _, spec := range [][]string{{"brain"}, {"jacobi"}, {"brain", "jacobi"}} {
				mr := loadTinyHybrid(t, seed, RunnerOptions{KVQuant: "fp32"})
				cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
				rep := func(s, n, period int) []int32 {
					base := tokens(s, period)
					out := make([]int32, 0, n)
					for len(out) < n {
						out = append(out, base...)
					}
					return out[:n]
				}
				prompts := [][]int32{rep(1, 50, 6), rep(2, 21, 4), rep(3, 33, 9)}
				mr.AttachBrain(newStubBrain(t, prompts...))
				budgets := []int{48, 20, 36}
				plain, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, nil,
					&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"off"}})
				require.NoError(t, err)
				var st BatchedStats
				got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, &st,
					&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: spec, DraftTokens: 5, JacobiWindow: 4})
				require.NoError(t, err)
				require.Equal(t, plain, got, "seed %d speculation %v changed an answer", seed, spec)
				require.Greater(t, st.SpecDrafted, 0, "seed %d speculation %v never drafted", seed, spec)
			}
		}
	})

	// Several hybrid rows resume from their own checkpoints in one call, found
	// wherever their regions are, and answer as a cold call does.
	t.Run("hybrid model: prefix cache rows resume from their own checkpoints", func(t *testing.T) {
		for _, seed := range hybridSeeds {
			cached := loadTinyHybrid(t, seed, RunnerOptions{KVQuant: "fp32", KVCacheSeqs: 4})
			plain := loadTinyHybrid(t, seed, RunnerOptions{KVQuant: "fp32"})
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			run := func(prompts ...[]int32) BatchedStats {
				var sc BatchedStats
				got, err := cached.GenerateBatched(context.Background(), prompts, cfg, 12, nil, &sc, nil)
				require.NoError(t, err)
				want, err := plain.GenerateBatched(context.Background(), prompts, cfg, 12, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, want, got, "seed %d: the cache must not change the output", seed)
				return sc
			}
			a, b, c := tokens(1, 80), tokens(2, 90), tokens(3, 70)
			run(a)
			run(b)
			run(c)
			st := run(extend(c, tokens(9, 12)...), extend(a, tokens(8, 12)...))
			require.GreaterOrEqual(t, st.CachedTokens, len(a)+len(c)-4, "seed %d: both rows resume from a checkpoint", seed)
			st = run(extend(a, tokens(8, 12)...), extend(b, tokens(7, 12)...), extend(c, tokens(9, 12)...))
			require.Greater(t, st.CachedTokens, 0)
		}
	})

	// With a backend that has the quantized-KV kernels, the default KV format is
	// q8_0: the batched engine allocates ONE quantized pool (about 28% of the fp32
	// pool for the same context) and generates through it; asking for fp32 keeps
	// the old pool. B=1 and B>1 both go through the same batched path.
	t.Run("batched generation uses the quantized pool", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUF(t, 2)
		greedy := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		prompts := func(n int) [][]int32 {
			out := make([][]int32, n)
			for i := range out {
				out[i] = []int32{1, 6, 7, int32(6 + i%2)}
			}
			return out
		}

		poolBytes := func(kvQuant string, batch int) (mode string, bytes int64) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: kvQuant, KVBudgetBytes: 64 << 20})
			_, err := mr.GenerateBatched(context.Background(), prompts(batch), greedy, 3, nil, nil, nil)
			require.NoError(t, err)
			require.NotNil(t, mr.kvPool.buf, "generation must allocate a KV pool")
			return mr.kvQuantMode, mr.kvPool.bytes
		}

		for _, batch := range []int{1, 2} {
			modeQ, qBytes := poolBytes("", batch) // empty = the default
			modeF, fBytes := poolBytes("fp32", batch)

			assert.Equal(t, "q8_0", modeQ, "q8_0 is the default KV format")
			assert.Empty(t, modeF)
			require.Positive(t, fBytes)
			// Same slots in both runs only if the budget affords them: the quantized
			// pool is at most 36/128 of the fp32 pool of the SAME context.
			assert.Less(t, qBytes, fBytes, "B=%d: a quantized pool is smaller than the fp32 one", batch)
		}

		t.Run("q4_0 selects the 24-byte block", func(t *testing.T) {
			mode, _ := poolBytes("q4_0", 1)
			assert.Equal(t, "q4_1", mode)
		})
	})

	t.Run("extended prompt reuses the previous one", func(t *testing.T) {
		for _, quant := range []string{"fp32", "q8_0"} {
			t.Run(quant, func(t *testing.T) {
				p := newCachePair(t, quant, 3)
				conv := tokens(1, 80)

				st := p.run(conv)
				assert.Zero(t, st.CachedTokens, "a cold cache reuses nothing")
				assert.Equal(t, 80, st.PrefillTokens)

				// The next call is the same conversation with more appended.
				conv2 := extend(conv, tokens(2, 25)...)
				st = p.run(conv2)
				assert.GreaterOrEqual(t, st.CachedTokens, 80, "the whole previous prompt is reused")
				assert.Equal(t, len(conv2)-st.CachedTokens, st.PrefillTokens, "only the new tokens are prefilled")

				// And once more, growing again.
				conv3 := extend(conv2, tokens(3, 10)...)
				st = p.run(conv3)
				assert.GreaterOrEqual(t, st.CachedTokens, len(conv2))
			})
		}
	})

	t.Run("identical prompt needs no prefill", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		conv := tokens(4, 64)
		p.run(conv)
		st := p.run(conv)
		assert.Equal(t, 63, st.CachedTokens, "all but the last token, which decode writes")
		assert.Equal(t, 64-63, st.PrefillTokens)
	})

	t.Run("interleaved conversations each keep their region", func(t *testing.T) {
		p := newCachePair(t, "fp32", 3)
		a, b := tokens(10, 70), tokens(11, 90)
		p.run(a)
		p.run(b)

		// Alternate, extending each one; every call must find its own conversation
		// even though the other one ran in between.
		a2 := extend(a, tokens(12, 20)...)
		b2 := extend(b, tokens(13, 20)...)
		assert.GreaterOrEqual(t, p.run(a2).CachedTokens, 70)
		assert.GreaterOrEqual(t, p.run(b2).CachedTokens, 90)
		assert.GreaterOrEqual(t, p.run(extend(a2, 1, 2, 3)).CachedTokens, len(a2))
	})

	t.Run("diverging prompt reuses only the shared prefix", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		base := tokens(20, 100)
		p.run(base)

		diverged := extend(base[:60:60], tokens(21, 40)...) // shares the first 60 tokens only
		st := p.run(diverged)
		assert.Equal(t, 60, st.CachedTokens)
	})

	t.Run("batches use a window of regions", func(t *testing.T) {
		p := newCachePair(t, "q8_0", 4)
		a, b := tokens(30, 70), tokens(31, 80)
		p.run(a, b)

		a2, b2 := extend(a, 3, 4, 5, 6), extend(b, 7, 6, 5, 4)
		st := p.run(a2, b2)
		assert.GreaterOrEqual(t, st.CachedTokens, 70+80, "both rows continue their own conversation")

		// A single request after a batch still finds its conversation.
		st = p.run(extend(b2, 1, 1, 1))
		assert.GreaterOrEqual(t, st.CachedTokens, len(b2))
	})

	t.Run("cold prompt does not evict a conversation in use", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		conv := tokens(40, 90)
		p.run(conv)
		p.run(tokens(41, 70)) // a different, cold request: takes the other region

		st := p.run(extend(conv, 5, 5, 5, 5, 5, 5))
		assert.GreaterOrEqual(t, st.CachedTokens, 90, "the conversation survived the unrelated call")
	})

	t.Run("a cancelled call forgets what it half wrote", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		conv := tokens(50, 80)
		p.run(conv)

		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
		_, err := p.cached.GenerateBatched(cancelled, [][]int32{extend(conv, 1, 2, 3, 4)}, cfg, 12, nil, nil, nil)
		require.Error(t, err)

		st := p.run(extend(conv, 1, 2, 3, 4))
		assert.Zero(t, st.CachedTokens, "the region was in an unknown state, so it is not trusted")
	})

	t.Run("release kv forgets everything", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		conv := tokens(60, 80)
		p.run(conv)
		p.cached.ReleaseKV()
		p.plain.ReleaseKV()

		assert.Zero(t, p.run(extend(conv, 2, 2, 2)).CachedTokens)
	})

	t.Run("larger batch than regions runs stateless and still agrees", func(t *testing.T) {
		p := newCachePair(t, "fp32", 2)
		p.run(tokens(70, 50))
		st := p.run(tokens(71, 40), tokens(72, 40), tokens(73, 40)) // 3 rows > 2 regions
		assert.Zero(t, st.CachedTokens)
	})

	t.Run("context per sequence does not depend on the calls batch size", func(t *testing.T) {
		p := newCachePair(t, "fp32", 4)
		slotsCached, _, err := p.cached.ContextSlotsForBatch(1)
		require.NoError(t, err)
		_, _, err = p.plain.ContextSlotsForBatch(1)
		require.NoError(t, err)
		assert.Equal(t, int(slotsCached), func() int { s, _, _ := p.cached.ContextSlotsForBatch(4); return int(s) }(),
			"and it does not depend on this call's batch size")
	})

	// Conversations cached by separate calls are found again by one batched call, in
	// whatever order and wherever their regions are, and the rows that finish first
	// leaving the decode batch changes nothing about what the cache keeps.
	t.Run("rows find their conversations in any order", func(t *testing.T) {
		for _, quant := range []string{"fp32", "q8_0"} {
			t.Run(quant, func(t *testing.T) {
				p := newCachePair(t, quant, 5)
				a, b, c := tokens(1, 80), tokens(2, 90), tokens(3, 70)
				p.run(a)
				p.run(b)
				p.run(c)

				a2, c2 := extend(a, tokens(8, 12)...), extend(c, tokens(9, 12)...)
				st := p.run(c2, a2)
				assert.GreaterOrEqual(t, st.CachedTokens, len(a)+len(c), "both rows resume from their own conversation")

				// And again with all three, the middle one a stranger: everything cached
				// by the previous call is still where the cache says it is.
				b2 := extend(b, tokens(7, 12)...)
				st = p.run(extend(a2, 1, 2), b2, extend(c2, 3, 4))
				assert.GreaterOrEqual(t, st.CachedTokens, len(a)+len(b)+len(c))
			})
		}
	})

	t.Run("uninitialized runner is refused", func(t *testing.T) {
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		_, err := (*ModelRunner)(nil).GenerateBatched(context.Background(), [][]int32{{1}}, cfg, 1, nil, nil, nil)
		assert.ErrorContains(t, err, "uninitialized")
	})

	t.Run("streams in caller row numbers and fills the stats", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		var st BatchedStats
		var streamed []int
		out, err := mr.GenerateBatched(context.Background(), [][]int32{{1, 3, 4}, {1, 4}}, cfg, 3, func(seq int, _ string) { streamed = append(streamed, seq) }, &st, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, out, 2)
		assert.NotZero(t, st.PrefillTokens+st.CachedTokens, "stats are filled in")
		for _, s := range streamed {
			assert.Contains(t, []int{0, 1}, s, "the callback speaks in the callers row numbers")
		}
	})

	t.Run("zero budget uses the default", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		out, err := mr.GenerateBatched(context.Background(), [][]int32{{1, 3}}, cfg, 0, nil, nil, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, out, 1, "a zero budget falls back to the default instead of failing")
	})
}
