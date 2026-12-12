package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

func TestGemma4ABatchedKVLayout(t *testing.T) {
	t.Run("windowed layers keep a ring, every sixth layer is global", func(t *testing.T) {
		kl := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 3, 6, 2, 16, 0, gemma4SWA(6, 6))
		require.Len(t, kl.KOffsets, 6)
		ring := kvlayout.RingSlots(int(DEFAULT_KV_SLOTS), 512)
		require.Less(t, ring, int(DEFAULT_KV_SLOTS), "a windowed layer keeps a ring, not the whole context")
		assert.Equal(t, uint64(ring*2*16), kl.KOffsets[1], "layer 0 is windowed: its region is its ring")
		assert.Equal(t, uint64(5*ring*2*16), kl.KOffsets[5])
		assert.Equal(t, uint64(5*ring*2*16+int(DEFAULT_KV_SLOTS)*2*16), kl.TotalKFloats, "layer 5 is global: it keeps every position")
		assert.Equal(t, ring, kl.RingOf(0))
		assert.Zero(t, kl.RingOf(5))
		assert.Equal(t, 2*kl.TotalKFloats, kl.PerSeqFloats)
		assert.Equal(t, kl.PerSeqFloats*3, kl.TotalFloats)
	})

	t.Run("a smaller sliding window gives a smaller ring", func(t *testing.T) {
		big := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 16, 1024, gemma4SWA(6, 6))
		small := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 16, 128, gemma4SWA(6, 6))
		assert.Less(t, small.RingOf(0), big.RingOf(0))
	})

	t.Run("non-positive kv heads and head dim fall back to 1 and 256", func(t *testing.T) {
		got := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 0, 0, 0, gemma4SWA(6, 6))
		want := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 1, 256, 0, gemma4SWA(6, 6))
		assert.Equal(t, want.KOffsets, got.KOffsets)
		assert.Equal(t, want.TotalKFloats, got.TotalKFloats)
		neg := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, -3, -1, 0, gemma4SWA(6, 6))
		assert.Equal(t, want.TotalKFloats, neg.TotalKFloats)
	})

	t.Run("matches the Gemma-4-E layout for the same geometry", func(t *testing.T) {
		a := Gemma4ABatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 16, 512, gemma4SWA(6, 6))
		assert.Equal(t, a.RingOf(0), Gemma4EBatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 16, 512, gemma4SWA(6, 6)).RingOf(0))
	})
}

func Test_slidingWindowOf(t *testing.T) {
	t.Run("returns the first positive window", func(t *testing.T) {
		ls := []gkvcache.TransformerWeightsLayout{{}, {SlidingWindow: 0}, {SlidingWindow: 512}, {SlidingWindow: 256}}
		assert.Equal(t, 512, slidingWindowOf(ls))
	})

	t.Run("zero when no layer reports one", func(t *testing.T) {
		assert.Equal(t, 0, slidingWindowOf([]gkvcache.TransformerWeightsLayout{{}, {}}))
	})

	t.Run("zero for nil and empty input", func(t *testing.T) {
		assert.Equal(t, 0, slidingWindowOf(nil))
		assert.Equal(t, 0, slidingWindowOf([]gkvcache.TransformerWeightsLayout{}))
	})

	t.Run("negative windows are ignored", func(t *testing.T) {
		assert.Equal(t, 0, slidingWindowOf([]gkvcache.TransformerWeightsLayout{{SlidingWindow: -5}}))
	})
}

func TestBuildGemma4ABatchedKernel(t *testing.T) {
	layouts := gemma4ALayouts()

	t.Run("builds a non-empty program for several batch sizes", func(t *testing.T) {
		for _, B := range []int{1, 2, 4} {
			mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, B)
			res := BuildGemma4ABatchedKernel(
				gprogram.NewProgramBuilder(), mp, 6, 64, 128, 4, 2, 16,
				nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS,
			)
			require.NotNil(t, res, "B=%d", B)
			prog, err := res.Build()
			require.NoError(t, err, "B=%d", B)
			assert.Greater(t, prog.Len(), 0, "B=%d", B)
		}
	})

	t.Run("zero layers append nothing", func(t *testing.T) {
		mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, 1)
		res := BuildGemma4ABatchedKernel(
			gprogram.NewProgramBuilder(), mp, 0, 64, 128, 4, 2, 16,
			nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		prog, err := res.Build()
		require.NoError(t, err)
		assert.Equal(t, 0, prog.Len())
	})

	t.Run("per-layer dimension overrides still build", func(t *testing.T) {
		mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, 1)
		inter := []uint32{128, 128, 128, 128, 128, 128}
		heads := []uint32{4, 4, 4, 4, 4, 4}
		kvHeads := []uint32{2, 2, 2, 2, 2, 2}
		res := BuildGemma4ABatchedKernel(
			gprogram.NewProgramBuilder(), mp, 6, 64, 128, 4, 2, 16,
			inter, heads, kvHeads, nil, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		prog, err := res.Build()
		require.NoError(t, err)
		assert.Greater(t, prog.Len(), 0)
	})
}

func TestBuildGemma4ALayered(t *testing.T) {
	layouts := gemma4ALayouts()

	t.Run("layered split sums to the fused program for several batch sizes", func(t *testing.T) {
		for _, B := range []int{1, 2, 4} {
			mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, B)

			fused := BuildGemma4ABatchedKernel(
				gprogram.NewProgramBuilder(), mp, 6, 64, 128, 4, 2, 16,
				nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS,
			)
			fusedProg, ferr := fused.Build()
			require.NoError(t, ferr, "B=%d", B)

			layered, lerr := BuildGemma4ALayered(
				mp, 6, 64, 128, 4, 2, 16,
				nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS, nil,
			)
			require.NoError(t, lerr, "B=%d", B)

			assert.Nil(t, layered.Pre, "B=%d", B)
			assert.Nil(t, layered.Tail, "B=%d", B)
			require.Len(t, layered.Layers, 6, "B=%d", B)

			total := 0
			for l, p := range layered.Layers {
				require.NotNil(t, p, "B=%d layer=%d", B, l)
				total += p.Len()
			}
			assert.Equal(t, fusedProg.Len(), total, "B=%d", B)
		}
	})

	t.Run("zero layers yield an empty non-nil Layers slice", func(t *testing.T) {
		mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, 1)
		layered, err := BuildGemma4ALayered(
			mp, 0, 64, 128, 4, 2, 16,
			nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil,
		)
		require.NoError(t, err)
		assert.NotNil(t, layered.Layers)
		assert.Empty(t, layered.Layers)
	})

	t.Run("pinned rows route only their layer's FFN through the pinned split", func(t *testing.T) {
		mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, 1)
		layered, err := BuildGemma4ALayered(
			mp, 3, 64, 128, 4, 2, 16,
			nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, testPinned,
		)
		require.NoError(t, err)
		assert.Equal(t, []int{0, 3, 0}, pinnedSplitOps(layered))
	})
}

func Test_gemma4ALayerBuilder(t *testing.T) {
	mp := gengine.CreateActivationMemoryPlan(64, 128, 4, 2, 16, 4096, 1)
	mk := func(ls []gkvcache.TransformerWeightsLayout) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
		return gemma4ALayerBuilder(mp, 6, 64, 128, 4, 2, 16,
			nil, nil, nil, nil, ls, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil)
	}
	buildLen := func(t *testing.T, fn func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder, l int) int {
		t.Helper()
		res := fn(gprogram.NewProgramBuilder(), l)
		require.NotNil(t, res)
		prog, err := res.Build()
		require.NoError(t, err)
		return prog.Len()
	}

	t.Run("every layer index produces a non-empty program", func(t *testing.T) {
		fn := mk(gemma4ALayouts())
		for l := 0; l < 6; l++ {
			assert.Greater(t, buildLen(t, fn, l), 0, "layer %d", l)
		}
	})

	t.Run("the fixture layouts keep QKScale at or below unit scale", func(t *testing.T) {
		for i, l := range gemma4ALayouts() {
			assert.LessOrEqual(t, l.QKScale, float32(1.0), "layer %d", i)
		}
	})

	t.Run("a shared-KV layer referencing an earlier layer builds", func(t *testing.T) {
		ls := gemma4ALayouts()
		ls[2].RefKVLayer = 0
		assert.Greater(t, buildLen(t, mk(ls), 2), 0)
	})

	t.Run("layers beyond the layouts use zero-layout defaults without panicking", func(t *testing.T) {
		fn := mk(gemma4ALayouts()[:2])
		assert.NotPanics(t, func() { fn(gprogram.NewProgramBuilder(), 4) })
	})

	t.Run("per-layer head dims apply when the layout reports none", func(t *testing.T) {
		ls := gemma4ALayouts()
		for i := range ls {
			ls[i].HeadDim = 0
		}
		fn := gemma4ALayerBuilder(mp, 6, 64, 128, 4, 2, 16,
			[]uint32{128}, []uint32{4}, []uint32{2}, []uint32{16}, ls, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil)
		assert.Greater(t, buildLen(t, fn, 0), 0)
	})

	t.Run("explicit sliding windows and rope overrides build", func(t *testing.T) {
		ls := gemma4ALayouts()
		for i := range ls {
			ls[i].SlidingWindow = 128
			ls[i].RoPETheta = 500000
			ls[i].RotaryDim = 8
			ls[i].QKScale = 0.25
		}
		assert.Greater(t, buildLen(t, mk(ls), 0), 0)
	})
}
