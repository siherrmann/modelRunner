package kvlayout

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	REF_SLOTS = 4096 // TODO: add info
)

// The four reference implementations below are verbatim copies of the
// architecture-specific layout functions as they stood before this package
// existed (graphs.LlamaKVLayout, graphs.Gemma4ABatchedKVLayout,
// graphs.Gemma4EKVLayout, graphs.Qwen35FullAttnKVLayout, all at 4096 slots).
// They are the oracle: Build must reproduce their offsets exactly, because a
// KV offset that shifts by even one float sends a layer's attention reads into
// the neighbouring layer's region and the model degrades silently rather than
// failing. They stay here, frozen, so the equivalence is checked against the
// original arithmetic rather than against a paraphrase of it.

func refLlamaKVLayout(numLayers, nKVHeads, headDim int) (kOff []uint64, totalKFloats uint64) {
	kOff = make([]uint64, numLayers)
	per := REF_SLOTS * nKVHeads * headDim
	for j := 0; j < numLayers; j++ {
		kOff[j] = uint64(j * per)
	}
	return kOff, uint64(numLayers * per)
}

func refGemma4ABatchedKVLayout(batch, numLayers, nKVHeads, headDim int) (kOff []uint64, totalKFloats, perSeqFloats, totalFloats uint64) {
	if nKVHeads < 1 {
		nKVHeads = 1
	}
	if headDim < 1 {
		headDim = 256
	}
	kOff = make([]uint64, numLayers)
	per := REF_SLOTS * nKVHeads * headDim
	for j := 0; j < numLayers; j++ {
		kOff[j] = uint64(j * per)
	}
	totalKFloats = uint64(numLayers * per)
	perSeqFloats = 2 * totalKFloats
	if batch < 1 {
		batch = 1
	}
	totalFloats = perSeqFloats * uint64(batch)
	return kOff, totalKFloats, perSeqFloats, totalFloats
}

func refGemma4ELayerHeadDim(j, swaHeadDim int) int {
	if j%6 == 5 {
		return 512
	}
	return swaHeadDim
}

func refGemma4EKVLayout(numLayers, nKVHeads, swaHeadDim int) (kOff []uint64, totalKFloats uint64) {
	kOff = make([]uint64, numLayers)
	var acc int
	for j := 0; j < numLayers; j++ {
		kOff[j] = uint64(acc)
		acc += REF_SLOTS * nKVHeads * refGemma4ELayerHeadDim(j, swaHeadDim)
	}
	return kOff, uint64(acc)
}

func refQwen35FullAttnKVLayout(batch int, layerIsLinearAttn []bool, nKVHeads, headDim int) (kOff map[int]uint64, totalKFloats, perSeqFloats, totalFloats uint64) {
	per := uint64(REF_SLOTS * nKVHeads * headDim)
	kOff = make(map[int]uint64)
	compactIdx := uint64(0)
	for l, isLinear := range layerIsLinearAttn {
		if !isLinear {
			kOff[l] = compactIdx * per
			compactIdx++
		}
	}
	totalKFloats = compactIdx * per
	perSeqFloats = 2 * totalKFloats
	if batch < 1 {
		batch = 1
	}
	totalFloats = perSeqFloats * uint64(batch)
	return kOff, totalKFloats, perSeqFloats, totalFloats
}

func TestRingSlots(t *testing.T) {
	t.Run("full attention keeps every position", func(t *testing.T) {
		assert.Equal(t, 8192, RingSlots(8192, 0))
		assert.Equal(t, 8192, RingSlots(8192, -5))
	})

	t.Run("window plus slack", func(t *testing.T) {
		assert.Equal(t, 1536, RingSlots(8192, 512))
	})

	t.Run("ring not shorter than context is the context", func(t *testing.T) {
		assert.Equal(t, 1024, RingSlots(1024, 512))
		assert.Equal(t, 1536, RingSlots(1536, 512))
	})

	t.Run("ring is aligned and holds window plus slack", func(t *testing.T) {
		got := RingSlots(8192, 500)
		assert.Equal(t, 0, got%RING_ALIGN_SLOTS)
		assert.GreaterOrEqual(t, got, 500+RING_SLACK_SLOTS)
		assert.Equal(t, 1536, got)
	})

	t.Run("zero slots", func(t *testing.T) {
		assert.Equal(t, 0, RingSlots(0, 0))
		assert.Equal(t, 0, RingSlots(0, 128))
	})
}

func TestBuild(t *testing.T) {
	t.Run("matches legacy llama layout", func(t *testing.T) {
		for _, tc := range []struct{ layers, kvHeads, headDim, batch int }{
			{32, 8, 128, 1}, {32, 8, 128, 4}, {42, 2, 256, 3}, {1, 1, 64, 1},
		} {
			refKOff, refTotalK := refLlamaKVLayout(tc.layers, tc.kvHeads, tc.headDim)
			got := Build(Spec{
				Slots: REF_SLOTS, NumLayers: tc.layers, Batch: tc.batch,
				NumKVHeads: tc.kvHeads, HeadDim: tc.headDim,
			})
			assert.Equal(t, refKOff, got.KOffsets, "K offsets for %+v", tc)
			assert.Equal(t, refTotalK, got.TotalKFloats, "total K floats for %+v", tc)
			assert.Equal(t, 2*refTotalK, got.PerSeqFloats)
			assert.Equal(t, 2*refTotalK*uint64(tc.batch), got.TotalFloats)
		}
	})

	t.Run("matches legacy gemma4-a batched layout", func(t *testing.T) {
		for _, tc := range []struct{ batch, layers, kvHeads, headDim int }{
			{1, 48, 8, 256}, {4, 48, 8, 256}, {2, 12, 4, 128},
		} {
			refKOff, refTotalK, refPerSeq, refTotal := refGemma4ABatchedKVLayout(tc.batch, tc.layers, tc.kvHeads, tc.headDim)
			got := Build(Spec{
				Slots: REF_SLOTS, NumLayers: tc.layers, Batch: tc.batch,
				NumKVHeads: tc.kvHeads, HeadDim: tc.headDim,
			})
			assert.Equal(t, refKOff, got.KOffsets, "K offsets for %+v", tc)
			assert.Equal(t, refTotalK, got.TotalKFloats)
			assert.Equal(t, refPerSeq, got.PerSeqFloats)
			assert.Equal(t, refTotal, got.TotalFloats)
		}
	})

	t.Run("matches legacy gemma4-e per-layer head dim", func(t *testing.T) {
		for _, tc := range []struct{ layers, kvHeads, swaHeadDim, batch int }{
			{42, 2, 256, 1}, {42, 2, 256, 4}, {30, 4, 128, 2}, {6, 1, 256, 1},
		} {
			refKOff, refTotalK := refGemma4EKVLayout(tc.layers, tc.kvHeads, tc.swaHeadDim)
			got := Build(Spec{
				Slots: REF_SLOTS, NumLayers: tc.layers, Batch: tc.batch,
				NumKVHeads: tc.kvHeads,
				HeadDimFor: func(j int) int { return refGemma4ELayerHeadDim(j, tc.swaHeadDim) },
			})
			assert.Equal(t, refKOff, got.KOffsets, "K offsets for %+v", tc)
			assert.Equal(t, refTotalK, got.TotalKFloats, "total K floats for %+v", tc)
			assert.Equal(t, 2*refTotalK*uint64(tc.batch), got.TotalFloats)
		}
	})

	t.Run("matches legacy qwen3.5 sparse layer set", func(t *testing.T) {
		mkHybrid := func(n int) []bool {
			out := make([]bool, n)
			for i := range out {
				out[i] = (i%4 != 3)
			}
			return out
		}
		for _, tc := range []struct {
			layers, kvHeads, headDim, batch int
		}{
			{48, 4, 256, 1}, {48, 4, 256, 4}, {8, 2, 64, 2},
		} {
			isLinear := mkHybrid(tc.layers)
			refKOff, refTotalK, refPerSeq, refTotal := refQwen35FullAttnKVLayout(tc.batch, isLinear, tc.kvHeads, tc.headDim)
			got := Build(Spec{
				Slots: REF_SLOTS, NumLayers: tc.layers, Batch: tc.batch,
				NumKVHeads: tc.kvHeads, HeadDim: tc.headDim,
				HasKV: func(j int) bool { return !isLinear[j] },
			})
			assert.Equal(t, refKOff, got.KOffsetMap, "K offset map for %+v", tc)
			assert.Equal(t, refTotalK, got.TotalKFloats)
			assert.Equal(t, refPerSeq, got.PerSeqFloats)
			assert.Equal(t, refTotal, got.TotalFloats)
			for l, lin := range isLinear {
				assert.Equal(t, !lin, got.Has(l), "layer %d Has()", l)
			}
		}
	})

	t.Run("small uniform spec has exact values", func(t *testing.T) {
		l := Build(Spec{Slots: 8, NumLayers: 3, Batch: 2, NumKVHeads: 2, HeadDim: 4})
		assert.Equal(t, []uint64{0, 64, 128}, l.KOffsets)
		assert.Equal(t, uint64(192), l.TotalKFloats)
		assert.Equal(t, uint64(384), l.PerSeqFloats)
		assert.Equal(t, uint64(768), l.TotalFloats)
		assert.Equal(t, 8, l.Slots)
		assert.Equal(t, []int{8, 8, 8}, l.SlotsOf)
	})

	t.Run("slots scale linearly", func(t *testing.T) {
		base := Build(Spec{Slots: 4096, NumLayers: 42, Batch: 2, NumKVHeads: 2, HeadDim: 256})
		wide := Build(Spec{Slots: 8192, NumLayers: 42, Batch: 2, NumKVHeads: 2, HeadDim: 256})
		require.Len(t, wide.KOffsets, len(base.KOffsets))
		for j := range base.KOffsets {
			assert.Equal(t, 2*base.KOffsets[j], wide.KOffsets[j], "layer %d", j)
		}
		assert.Equal(t, 2*base.TotalFloats, wide.TotalFloats)
		assert.Equal(t, 2*base.PerSeqBytesFP32(), wide.PerSeqBytesFP32())
	})

	t.Run("windowed layers get a ring", func(t *testing.T) {
		l := Build(Spec{Slots: 8192, Batch: 2, NumLayers: 6, NumKVHeads: 2, HeadDim: 16,
			WindowFor: func(j int) int {
				if j == 5 {
					return 0
				}
				return 512
			}})
		require.Len(t, l.SlotsOf, 6)
		for j := 0; j < 5; j++ {
			assert.Equal(t, 1536, l.SlotsOf[j], "layer %d slots", j)
			assert.Equal(t, 1536, l.RingOf(j), "layer %d ring", j)
			assert.Equal(t, uint64(j)*1536*2*16, l.KOffsets[j], "layer %d offset", j)
		}
		assert.Equal(t, 8192, l.SlotsOf[5])
		assert.Equal(t, 0, l.RingOf(5))
		assert.Equal(t, uint64(5*1536+8192)*2*16, l.TotalKFloats)
	})

	t.Run("per-layer kv heads callback", func(t *testing.T) {
		l := Build(Spec{Slots: 4, NumLayers: 3, NumKVHeads: 99, HeadDim: 2,
			KVHeadsFor: func(j int) int { return j + 1 }})
		assert.Equal(t, []uint64{0, 8, 24}, l.KOffsets)
		assert.Equal(t, uint64(48), l.TotalKFloats)
	})

	t.Run("batch below one is treated as one", func(t *testing.T) {
		a := Build(Spec{Slots: 4, NumLayers: 2, Batch: 0, NumKVHeads: 1, HeadDim: 2})
		b := Build(Spec{Slots: 4, NumLayers: 2, Batch: 1, NumKVHeads: 1, HeadDim: 2})
		assert.Equal(t, b.TotalFloats, a.TotalFloats)
		assert.NotZero(t, a.TotalFloats)
	})

	t.Run("negative inputs produce an empty layout", func(t *testing.T) {
		l := Build(Spec{Slots: -1, NumLayers: -3, Batch: -2, NumKVHeads: -1, HeadDim: -1})
		assert.Empty(t, l.KOffsets)
		assert.Equal(t, uint64(0), l.TotalFloats)
		assert.Equal(t, 0, l.Slots)
	})

	t.Run("negative heads clamp to zero size", func(t *testing.T) {
		l := Build(Spec{Slots: 4, NumLayers: 2, NumKVHeads: -2, HeadDim: 8})
		assert.Equal(t, uint64(0), l.TotalKFloats)
		assert.True(t, l.Has(1))
	})

	t.Run("no layer has KV", func(t *testing.T) {
		l := Build(Spec{Slots: 16, NumLayers: 4, Batch: 1, NumKVHeads: 2, HeadDim: 8,
			HasKV: func(int) bool { return false }})
		assert.Equal(t, uint64(0), l.TotalFloats)
		assert.Empty(t, l.KOffsetMap)
		for j := 0; j < 4; j++ {
			assert.False(t, l.Has(j))
		}
	})
}

func TestLayout_Has(t *testing.T) {
	l := Build(Spec{Slots: 8, NumLayers: 4, NumKVHeads: 1, HeadDim: 1,
		HasKV: func(j int) bool { return j%2 == 1 }})

	t.Run("layers with and without KV", func(t *testing.T) {
		assert.False(t, l.Has(0))
		assert.True(t, l.Has(1))
		assert.False(t, l.Has(2))
		assert.True(t, l.Has(3))
	})

	t.Run("out of range is false", func(t *testing.T) {
		assert.False(t, l.Has(-1))
		assert.False(t, l.Has(4))
		assert.False(t, l.Has(99))
	})

	t.Run("zero value layout", func(t *testing.T) {
		var z Layout
		assert.False(t, z.Has(0))
	})
}

func TestLayout_RingOf(t *testing.T) {
	l := Build(Spec{Slots: 8192, NumLayers: 4, NumKVHeads: 1, HeadDim: 1,
		HasKV: func(j int) bool { return j != 3 },
		WindowFor: func(j int) int {
			if j == 0 {
				return 0
			}
			return 512
		}})

	t.Run("windowed layer returns ring length", func(t *testing.T) {
		assert.Equal(t, 1536, l.RingOf(1))
		assert.Equal(t, 1536, l.RingOf(2))
	})

	t.Run("full attention layer is linear", func(t *testing.T) {
		assert.Equal(t, 0, l.RingOf(0))
	})

	t.Run("layer without KV is linear", func(t *testing.T) {
		assert.Equal(t, 0, l.RingOf(3))
	})

	t.Run("out of range is zero", func(t *testing.T) {
		assert.Equal(t, 0, l.RingOf(-1))
		assert.Equal(t, 0, l.RingOf(4))
	})
}

func TestLayout_KOffset(t *testing.T) {
	l := Build(Spec{Slots: 8, NumLayers: 3, NumKVHeads: 2, HeadDim: 4})

	t.Run("in range", func(t *testing.T) {
		assert.Equal(t, uint64(0), l.KOffset(0))
		assert.Equal(t, uint64(64), l.KOffset(1))
		assert.Equal(t, uint64(128), l.KOffset(2))
	})

	t.Run("out of range is zero", func(t *testing.T) {
		assert.Equal(t, uint64(0), l.KOffset(-1))
		assert.Equal(t, uint64(0), l.KOffset(3))
		assert.Equal(t, uint64(0), l.KOffset(99))
	})
}

func TestLayout_VOffset(t *testing.T) {
	l := Build(Spec{Slots: 8, NumLayers: 3, NumKVHeads: 2, HeadDim: 4})

	t.Run("V plane follows K plane", func(t *testing.T) {
		assert.Equal(t, uint64(192), l.VOffset(0))
		assert.Equal(t, uint64(192+64), l.VOffset(1))
		assert.Equal(t, uint64(192+128), l.VOffset(2))
	})

	t.Run("out of range falls back to V plane start", func(t *testing.T) {
		assert.Equal(t, l.TotalKFloats, l.VOffset(-1))
		assert.Equal(t, l.TotalKFloats, l.VOffset(99))
	})
}

func TestLayout_BytesFP32(t *testing.T) {
	t.Run("four bytes per float over the whole pool", func(t *testing.T) {
		l := Build(Spec{Slots: 8, NumLayers: 3, Batch: 2, NumKVHeads: 2, HeadDim: 4})
		assert.Equal(t, int64(768*4), l.BytesFP32())
	})

	t.Run("empty layout", func(t *testing.T) {
		var z Layout
		assert.Equal(t, int64(0), z.BytesFP32())
	})
}

func TestLayout_PerSeqBytesFP32(t *testing.T) {
	t.Run("four bytes per float for one sequence", func(t *testing.T) {
		l := Build(Spec{Slots: 8, NumLayers: 3, Batch: 2, NumKVHeads: 2, HeadDim: 4})
		assert.Equal(t, int64(384*4), l.PerSeqBytesFP32())
	})

	t.Run("independent of batch", func(t *testing.T) {
		a := Build(Spec{Slots: 8, NumLayers: 3, Batch: 1, NumKVHeads: 2, HeadDim: 4})
		b := Build(Spec{Slots: 8, NumLayers: 3, Batch: 5, NumKVHeads: 2, HeadDim: 4})
		assert.Equal(t, a.PerSeqBytesFP32(), b.PerSeqBytesFP32())
	})
}
