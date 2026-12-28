package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
)

func Test_estimateKVPoolBytes(t *testing.T) {
	cfg := formats.ModelConfig{
		Architecture:  "llama",
		ContextLength: 4096,
		BlockCount:    8,
		HeadCount:     8,
		KVHeadCount:   2,
		HeadDim:       64,
	}
	const budget = int64(1 << 30)

	t.Run("matches the layout of the context that would be resolved", func(t *testing.T) {
		got := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 0, budget, "")
		assert.Greater(t, got, int64(0))
		assert.LessOrEqual(t, got, budget)
	})
	t.Run("an explicit context length changes the estimate", func(t *testing.T) {
		small := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 1024, budget, "")
		large := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 4096, budget, "")
		assert.Less(t, small, large)
	})
	t.Run("a quantized KV cache is smaller", func(t *testing.T) {
		fp32 := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 2048, budget, "")
		q8 := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 2048, budget, "q8_0")
		q4 := estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 2048, budget, "q4_1")
		assert.Less(t, q8, fp32)
		assert.Less(t, q4, q8)
	})
	t.Run("a request that cannot be resolved is charged the whole budget", func(t *testing.T) {
		assert.Equal(t, budget, estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 64, budget, ""), "below the minimum context")
		assert.Equal(t, budget, estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 1<<20, budget, ""), "past the checkpoint limit")
	})
	t.Run("without KV heads or head dim the query heads and a default stand in", func(t *testing.T) {
		bare := formats.ModelConfig{Architecture: "llama", ContextLength: 2048, BlockCount: 4, HeadCount: 4}
		assert.Greater(t, estimateKVPoolBytes(familyOf(bare, bare.Architecture == "gemma4"), bare, 1024, budget, ""), int64(0))
	})
	t.Run("a hybrid model keeps KV only for its attention layers", func(t *testing.T) {
		hybrid := cfg
		hybrid.Architecture = "qwen35"
		hybrid.LayerIsLinearAttn = []bool{true, true, true, false, true, true, true, false}
		assert.Less(t, estimateKVPoolBytes(familyOf(hybrid, hybrid.Architecture == "gemma4"), hybrid, 2048, budget, ""), estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 2048, budget, ""))
	})
	t.Run("gemma4 windows the sliding layers", func(t *testing.T) {
		g := cfg
		g.Architecture = "gemma4"
		g.BlockCount = 12
		g.LayerIsSWA = gemma4LayerIsSWA(12, 6)
		g.SlidingWindow = 128
		g.ContextLength = 8192
		windowed := estimateKVPoolBytes(familyOf(g, g.Architecture == "gemma4"), g, 8192, 64<<30, "")
		g.SlidingWindow = 0
		full := estimateKVPoolBytes(familyOf(g, g.Architecture == "gemma4"), g, 8192, 64<<30, "")
		assert.Less(t, windowed, full)
	})
}

func Test_estimateKVPoolBytesBatch(t *testing.T) {
	cfg := formats.ModelConfig{Architecture: "llama", ContextLength: 4096, BlockCount: 8, HeadCount: 8, KVHeadCount: 2, HeadDim: 64}
	const budget = int64(1 << 30)

	t.Run("sequences share the pool: more of them take more room, one is the plain estimate", func(t *testing.T) {
		one := estimateKVPoolBytesBatch(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 1024, budget, "q8_0", 1)
		assert.Equal(t, estimateKVPoolBytes(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 1024, budget, "q8_0"), one)
		assert.Greater(t, estimateKVPoolBytesBatch(familyOf(cfg, cfg.Architecture == "gemma4"), cfg, 1024, budget, "q8_0", 4), one)
	})
	t.Run("a cache outside of the device takes none of its memory", func(t *testing.T) {
		mr := &ModelRunner{Extractor: extractorMock(t, cfg, nil), KVBudgetBytes: budget}
		assert.Positive(t, mr.KVPoolBytes(1))
		for _, place := range []core.KVOffload{core.KV_OFFLOAD_RAM, core.KV_OFFLOAD_DISK} {
			mr.KVOffload = place
			assert.Zero(t, mr.KVPoolBytes(1))
		}
	})
	t.Run("a runner without a model has no pool", func(t *testing.T) {
		var mr *ModelRunner
		assert.Zero(t, mr.KVPoolBytes(4))
		assert.Zero(t, (&ModelRunner{}).KVPoolBytes(4))
	})
	t.Run("the Gemma-4 E4B pool at 32k is far below a 5 GB ceiling", func(t *testing.T) {
		gemma := formats.ModelConfig{Architecture: "gemma4", ContextLength: 131072, BlockCount: 42, HeadCount: 8, KVHeadCount: 2, HeadDim: 256, SlidingWindow: 512, SharedKVLayers: 18, LayerIsSWA: gemma4LayerIsSWA(42, 6)}
		got := estimateKVPoolBytesBatch(familyOf(gemma, gemma.Architecture == "gemma4"), gemma, 32768, 5120<<20, "q8_0", 4)
		t.Logf("gemma4 E4B, 32768 slots, 4 sequences, q8_0: %.2f GB", float64(got)/(1<<30))
		assert.Less(t, got, int64(5120<<20))
	})
}
