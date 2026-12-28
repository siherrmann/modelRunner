package llm

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// e4bSpec is the KV layout spec of Gemma 4 E4B: 42 layers, every sixth global.
func e4bSpec(batch int) kvlayout.Spec {
	return kvlayout.Spec{
		NumLayers: 42, Batch: batch, NumKVHeads: 2,
		HeadDimFor: graphs.Gemma4ELayerHeadDim(gemma4LayerIsSWA(42, 6), 256),
	}
}

func TestKVBytesPerFP32Byte(t *testing.T) {
	assert.Equal(t, 1.0, kvBytesPerFP32Byte(""))
	assert.Equal(t, 1.0, kvBytesPerFP32Byte("something-else"))
	assert.InDelta(t, 36.0/128.0, kvBytesPerFP32Byte("q8_0"), 1e-9)
	assert.InDelta(t, 24.0/128.0, kvBytesPerFP32Byte("q4_1"), 1e-9)
	assert.Less(t, kvBytesPerFP32Byte("q4_1"), kvBytesPerFP32Byte("q8_0"))
}

// resolveKVBudgetBytes is defined in engineLoad.go and tested in
// engineLoad_test.go (TestResolveKVBudgetBytes) -- it used to live here
// despite belonging to a different source file; moved to keep this
// restructuring's "one test file per source file" convention intact.

func TestResolveContextSlots(t *testing.T) {
	t.Run("auto sizing", func(t *testing.T) {
		t.Run("a generous budget grants the model's full reported context", func(t *testing.T) {
			cfg := formats.ModelConfig{ContextLength: 8192}
			slots, why, err := ResolveContextSlots(cfg, 0, 64<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			assert.Equal(t, graphs.KVSlots(8192), slots)
			assert.Contains(t, why, "full reported context")
		})

		t.Run("a tight budget caps below the model, and says so", func(t *testing.T) {
			cfg := formats.ModelConfig{ContextLength: 32768}
			slots, why, err := ResolveContextSlots(cfg, 0, 2<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			assert.Less(t, int(slots), 32768, "a 2 GB budget cannot hold E4B's full 32K context in fp32")
			assert.Greater(t, int(slots), 0)
			assert.Contains(t, why, "capped by")
			assert.Contains(t, why, "32768", "the explanation must name what the model actually supports")
		})

		t.Run("the result is always a power of two", func(t *testing.T) {
			for _, budget := range []int64{1 << 30, 2 << 30, 4 << 30, 8 << 30, 16 << 30} {
				slots, _, err := ResolveContextSlots(formats.ModelConfig{ContextLength: 32768}, 0, budget, e4bSpec(1), 1.0)
				require.NoError(t, err)
				n := int(slots)
				assert.Equal(t, 0, n&(n-1), "budget %d gave %d, not a power of two", budget, n)
			}
		})

		t.Run("a larger budget monotonically buys more context", func(t *testing.T) {
			var prev graphs.KVSlots
			for _, budget := range []int64{1 << 30, 2 << 30, 4 << 30, 8 << 30, 32 << 30} {
				slots, _, err := ResolveContextSlots(formats.ModelConfig{ContextLength: 131072}, 0, budget, e4bSpec(1), 1.0)
				require.NoError(t, err)
				assert.GreaterOrEqual(t, slots, prev, "budget %d regressed", budget)
				prev = slots
			}
		})

		t.Run("q8_0 KV quantization buys more context on the same budget", func(t *testing.T) {
			cfg := formats.ModelConfig{ContextLength: 131072}
			fp32Slots, _, err := ResolveContextSlots(cfg, 0, 4<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			q8Slots, _, err := ResolveContextSlots(cfg, 0, 4<<30, e4bSpec(1), kvBytesPerFP32Byte("q8_0"))
			require.NoError(t, err)
			assert.Greater(t, q8Slots, fp32Slots, "q8_0 KV must afford more context than fp32 at the same budget")

			q4Slots, _, err := ResolveContextSlots(cfg, 0, 4<<30, e4bSpec(1), kvBytesPerFP32Byte("q4_1"))
			require.NoError(t, err)
			assert.GreaterOrEqual(t, q4Slots, q8Slots)
		})

		t.Run("a batch of B sequences needs B times the pool and can resolve lower", func(t *testing.T) {
			cfg := formats.ModelConfig{ContextLength: 32768}
			one, _, err := ResolveContextSlots(cfg, 0, 4<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			four, _, err := ResolveContextSlots(cfg, 0, 4<<30, e4bSpec(4), 1.0)
			require.NoError(t, err)
			assert.Less(t, four, one)
		})

		t.Run("a model reporting no context length falls back to the historical default", func(t *testing.T) {
			slots, why, err := ResolveContextSlots(formats.ModelConfig{}, 0, 64<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			assert.Equal(t, graphs.DEFAULT_KV_SLOTS, slots)
			assert.NotEmpty(t, why)
		})
	})

	t.Run("explicit requests", func(t *testing.T) {
		cfg := formats.ModelConfig{ContextLength: 32768}

		t.Run("an explicit request that fits is honoured exactly", func(t *testing.T) {
			slots, why, err := ResolveContextSlots(cfg, 6000, 64<<30, e4bSpec(1), 1.0)
			require.NoError(t, err)
			assert.Equal(t, graphs.KVSlots(6000), slots, "an explicit request is not rounded to a power of two")
			assert.Contains(t, why, "explicitly requested")
		})

		t.Run("past the checkpoint's own limit is refused, not clamped", func(t *testing.T) {
			_, _, err := ResolveContextSlots(cfg, 65536, 1<<40, e4bSpec(1), 1.0)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "trained for")
		})

		t.Run("past the budget is refused with the numbers and a way out", func(t *testing.T) {
			_, _, err := ResolveContextSlots(cfg, 32768, 1<<30, e4bSpec(1), 1.0)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "KV cache")
			assert.Contains(t, strings.ToLower(err.Error()), "kv-offload ram or disk", "the error should point at a lever that actually fixes it")
			assert.NotContains(t, strings.ToLower(err.Error()), "q8_0", "and must not send the reader at unimplemented KV quantization")
		})

		t.Run("below the supported minimum is refused", func(t *testing.T) {
			_, _, err := ResolveContextSlots(cfg, 128, 1<<40, e4bSpec(1), 1.0)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "minimum")
		})

		t.Run("a budget too small even for the minimum context is an error, not a silent zero", func(t *testing.T) {
			_, _, err := ResolveContextSlots(cfg, 0, 1<<20, e4bSpec(1), 1.0)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "minimum")
		})
	})

	// TODO: add comment
	t.Run("batch size lowers the per sequence ceiling", func(t *testing.T) {
		cfg := formats.ModelConfig{ContextLength: 131072}
		const q8 = 36.0 / 128.0
		const budget = 4 << 30

		solo, _, err := ResolveContextSlots(cfg, 0, budget, e4bSpec(1), q8)
		require.NoError(t, err)
		full, why, err := ResolveContextSlots(cfg, 0, budget, e4bSpec(8), q8)
		require.NoError(t, err)
		t.Logf("E4B, 4 GB q8_0 KV: batch 1 -> %d slots, batch 8 -> %d slots (%s)", solo, full, why)

		assert.Equalf(t, graphs.KVSlots(8192), full, "a batch of 8 resolved %d slots; coder's own clamp warnings report 8192 for exactly this configuration", full)
		assert.Falsef(t, solo <= full, "a dispatch of one resolved %d slots, no more than a full batch's %d", solo, full)
	})
}

// bufferReporter is a driver stand-in that only reports its largest buffer.
type bufferReporter int64

func (b bufferReporter) MaxBufferBytes() int64 { return int64(b) }

func TestDiskKVBudget(t *testing.T) {
	dir := t.TempDir()
	t.Run("never more than the flash ceiling", func(t *testing.T) {
		got := DiskKVBudget(nil, dir)
		assert.Greater(t, got, int64(0))
		assert.LessOrEqual(t, got, DISK_KV_BUDGET_BYTES)
	})
	t.Run("a driver with a small buffer limit lowers it", func(t *testing.T) {
		assert.Equal(t, int64(1<<20), DiskKVBudget(bufferReporter(1<<20), dir))
	})
	t.Run("a driver reporting more than the ceiling changes nothing", func(t *testing.T) {
		assert.Equal(t, DiskKVBudget(nil, dir), DiskKVBudget(bufferReporter(DISK_KV_BUDGET_BYTES*2), dir))
	})
	t.Run("a driver reporting no limit changes nothing", func(t *testing.T) {
		assert.Equal(t, DiskKVBudget(nil, dir), DiskKVBudget(bufferReporter(0), dir))
	})
	t.Run("a driver without the capability is ignored", func(t *testing.T) {
		assert.Equal(t, DiskKVBudget(nil, dir), DiskKVBudget(struct{}{}, dir))
	})
	t.Run("a scratch directory that does not exist still yields a budget", func(t *testing.T) {
		got := DiskKVBudget(nil, filepath.Join(dir, "missing"))
		assert.Greater(t, got, int64(0))
		assert.LessOrEqual(t, got, DISK_KV_BUDGET_BYTES)
	})
}

func Test_kvSpecFor(t *testing.T) {
	t.Run("gemma4 E derives head dim and window per layer", func(t *testing.T) {
		cfg := formats.ModelConfig{BlockCount: 12, SlidingWindow: 512, LayerIsSWA: gemma4LayerIsSWA(12, 6)}
		spec := kvSpecFor(family{stack: STACK_GEMMA_4_E}, cfg, 2, 256, 3)
		assert.Equal(t, 12, spec.NumLayers)
		assert.Equal(t, 3, spec.Batch)
		assert.Equal(t, 2, spec.NumKVHeads)
		assert.Zero(t, spec.HeadDim)
		require.NotNil(t, spec.HeadDimFor)
		require.NotNil(t, spec.WindowFor)
		assert.Equal(t, 512, spec.WindowFor(0))
		assert.Zero(t, spec.WindowFor(5), "every sixth layer of E4B is global")
		assert.Equal(t, 512, spec.HeadDimFor(5))
	})
	t.Run("gemma4 E2B is global every fifth layer, as its config states", func(t *testing.T) {
		cfg := formats.ModelConfig{BlockCount: 10, SlidingWindow: 512, LayerIsSWA: gemma4LayerIsSWA(10, 5)}
		spec := kvSpecFor(family{stack: STACK_GEMMA_4_E}, cfg, 1, 256, 1)
		assert.Zero(t, spec.WindowFor(4))
		assert.Equal(t, 512, spec.HeadDimFor(4))
		assert.Equal(t, 512, spec.WindowFor(5))
		assert.Equal(t, 256, spec.HeadDimFor(5))
	})
	t.Run("gemma4 A keeps the head dim and uses the gemma window", func(t *testing.T) {
		cfg := formats.ModelConfig{BlockCount: 6, SlidingWindow: 256, LayerIsSWA: gemma4LayerIsSWA(6, 6)}
		spec := kvSpecFor(family{stack: STACK_GEMMA_4_A}, cfg, 2, 128, 1)
		assert.Equal(t, 128, spec.HeadDim)
		assert.Nil(t, spec.HeadDimFor)
		require.NotNil(t, spec.WindowFor)
		assert.Equal(t, 256, spec.WindowFor(1))
		assert.Zero(t, spec.WindowFor(5))
	})
	t.Run("qwen4 adds one index layer per full-attention layer", func(t *testing.T) {
		cfg := formats.ModelConfig{EmbeddingDim: 2048, HeadCount: 16, KVHeadCount: 2, HeadDim: 256,
			LayerIsLinearAttn: []bool{true, false}, LayerRotaryDims: []uint32{64, 64},
			Qwen4: &formats.Qwen4Config{HCCount: 4, IndexerHeads: 4, IndexerHeadDim: 128, IndexerBudget: 2048, IndexerCompress: 4}}
		spec := kvSpecFor(familyOf(cfg, false), cfg, 2, 256, 3)
		assert.Equal(t, 4, spec.NumLayers)
		assert.Equal(t, 3, spec.Batch)
		assert.Equal(t, []bool{false, true, false, true}, []bool{spec.HasKV(0), spec.HasKV(1), spec.HasKV(2), spec.HasKV(3)})
		assert.Equal(t, [2]int{1, 128}, [2]int{spec.KVHeadsFor(3), spec.HeadDimFor(3)})
		assert.Equal(t, [2]int{2, 256}, [2]int{spec.KVHeadsFor(1), spec.HeadDimFor(1)})
	})
	t.Run("a hybrid model counts its linear layers out of the KV", func(t *testing.T) {
		cfg := formats.ModelConfig{LayerIsLinearAttn: []bool{true, true, false, true, false}}
		spec := kvSpecFor(family{stack: STACK_QWEN_35}, cfg, 2, 64, 1)
		assert.Equal(t, 5, spec.NumLayers, "the layer count comes from the layer pattern")
		require.NotNil(t, spec.HasKV)
		got := make([]bool, 5)
		for l := range got {
			got[l] = spec.HasKV(l)
		}
		assert.Equal(t, []bool{false, false, true, false, true}, got)
	})
	t.Run("any other model windows only its sliding layers", func(t *testing.T) {
		cfg := formats.ModelConfig{BlockCount: 2, SlidingWindow: 128, LayerIsSWA: []bool{true, false}}
		spec := kvSpecFor(family{stack: STACK_LLAMA}, cfg, 4, 64, 1)
		assert.Equal(t, 64, spec.HeadDim)
		require.NotNil(t, spec.WindowFor)
		assert.Equal(t, 128, spec.WindowFor(0))
		assert.Zero(t, spec.WindowFor(1))
	})
	t.Run("no sliding window means no window anywhere", func(t *testing.T) {
		spec := kvSpecFor(family{stack: STACK_LLAMA}, formats.ModelConfig{BlockCount: 2}, 4, 64, 1)
		assert.Zero(t, spec.WindowFor(0))
	})
}

func TestKvSpecAt(t *testing.T) {
	t.Run("only the slot count changes", func(t *testing.T) {
		spec := kvlayout.Spec{NumLayers: 4, Batch: 2, NumKVHeads: 2, HeadDim: 64}
		got := kvSpecAt(spec, 512)
		spec.Slots = 512
		assert.Equal(t, spec, got)
	})
}

func Test_ringSlackOf(t *testing.T) {
	base := kvlayout.Spec{NumLayers: 4, Batch: 1, NumKVHeads: 2, HeadDim: 64}
	t.Run("zero when every layer keeps every position", func(t *testing.T) {
		assert.Zero(t, ringSlackOf(base, 4096))
	})
	t.Run("the slack when a windowed layer keeps only a ring", func(t *testing.T) {
		spec := base
		spec.WindowFor = func(l int) int {
			if l == 1 {
				return 256
			}
			return 0
		}
		assert.Equal(t, kvlayout.RING_SLACK_SLOTS, ringSlackOf(spec, 8192))
	})
	t.Run("zero when the window plus slack already covers the context", func(t *testing.T) {
		spec := base
		spec.WindowFor = func(int) int { return 256 }
		assert.Zero(t, ringSlackOf(spec, 512))
	})
	t.Run("does not modify the callers spec", func(t *testing.T) {
		spec := base
		spec.Slots = 7
		ringSlackOf(spec, 4096)
		assert.Equal(t, 7, spec.Slots)
	})
}

func TestModelRunner_ContextSlots(t *testing.T) {
	t.Run("a runner without a model is an error", func(t *testing.T) {
		_, _, err := (&ModelRunner{}).ContextSlots()
		assert.Error(t, err)
		var nilMR *ModelRunner
		_, _, err = nilMR.ContextSlots()
		assert.Error(t, err)
	})
	t.Run("is the single-sequence resolution", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		slots, why, err := mr.ContextSlots()
		require.NoError(t, err)
		one, whyOne, err := mr.ContextSlotsForBatch(1)
		require.NoError(t, err)
		assert.Equal(t, one, slots)
		assert.Equal(t, whyOne, why)
		assert.Equal(t, graphs.KVSlots(512), slots, "the synthetic checkpoint reports a 512 token context")
	})
	t.Run("an explicit request below the minimum is refused", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.RequestedContextLength = 64
		_, _, err := mr.ContextSlots()
		assert.ErrorContains(t, err, "minimum")
	})
}

func TestModelRunner_ContextSlotsForBatch(t *testing.T) {
	t.Run("a runner without a model is an error", func(t *testing.T) {
		_, _, err := (&ModelRunner{}).ContextSlotsForBatch(4)
		assert.ErrorContains(t, err, "no model loaded")
	})
	t.Run("a batch below one counts as one", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		zero, _, err := mr.ContextSlotsForBatch(0)
		require.NoError(t, err)
		one, _, err := mr.ContextSlotsForBatch(1)
		require.NoError(t, err)
		assert.Equal(t, one, zero)
	})
	t.Run("a tight budget gives more sequences less context each", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		// The synthetic checkpoint reports only the 512-token minimum context; with a longer one the budget, not the model, sets the context.
		mr.Extractor = contextLengthExtractor{LayerWeightExtractor: mr.Extractor, contextLength: 8192}
		mr.RequestedContextLength = 0
		mr.KVBudgetBytes = 64 << 20
		one, _, err := mr.ContextSlotsForBatch(1)
		require.NoError(t, err)
		many, _, err := mr.ContextSlotsForBatch(8)
		require.NoError(t, err)
		assert.Less(t, many, one)
		assert.GreaterOrEqual(t, int(many), MIN_CONTEXT_SLOTS)
	})
	t.Run("prefix caching fixes the geometry whatever the call batch", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.kvCacheSeqs = 4
		a, _, err := mr.ContextSlotsForBatch(1)
		require.NoError(t, err)
		b, _, err := mr.ContextSlotsForBatch(4)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})
	t.Run("the quantized KV format buys more context in the same budget", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.KVBudgetBytes = 4 << 20
		fp32, _, errA := mr.ContextSlotsForBatch(1)
		mr.kvQuantMode = "q8_0"
		q8, _, errB := mr.ContextSlotsForBatch(1)
		if errA != nil || errB != nil {
			t.Skip("the synthetic checkpoint cannot afford the minimum context at 4 MiB")
		}
		assert.GreaterOrEqual(t, q8, fp32)
	})
}

// contextLengthExtractor reports the model configuration of the wrapped extractor with another trained context length.
type contextLengthExtractor struct {
	formats.LayerWeightExtractor
	contextLength uint32
}

// GetModelConfig is the wrapped configuration with the context length replaced.
func (e contextLengthExtractor) GetModelConfig() formats.ModelConfig {
	cfg := e.LayerWeightExtractor.GetModelConfig()
	cfg.ContextLength = e.contextLength
	return cfg
}
