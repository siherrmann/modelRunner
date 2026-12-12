package graphs

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// gemma4EBuildLen builds b and returns the program length.
func gemma4EBuildLen(t *testing.T, b *gprogram.ProgramBuilder) int {
	t.Helper()
	require.NotNil(t, b)
	prog, err := b.Build()
	require.NoError(t, err)
	return prog.Len()
}

func TestGemma4ELayerHeadDim(t *testing.T) {
	for _, period := range []int{6, 5} {
		t.Run(fmt.Sprintf("global layers of a period-%d stack have head dim 512", period), func(t *testing.T) {
			f := Gemma4ELayerHeadDim(gemma4SWA(12, period), 256)
			for j := 0; j < 12; j++ {
				want := 256
				if (j+1)%period == 0 {
					want = 512
				}
				assert.Equal(t, want, f(j), "layer %d", j)
			}
		})
	}

	t.Run("the exported wrapper agrees with the internal one", func(t *testing.T) {
		swa := gemma4SWA(8, 5)
		for _, hd := range []int{128, 256, 384} {
			g := Gemma4ELayerHeadDim(swa, hd)
			for j := 0; j < 8; j++ {
				assert.Equal(t, gemma4ELayerHeadDim(swa, j, hd), g(j), "swa %d layer %d", hd, j)
			}
		}
	})

	t.Run("a layer beyond the flags is global", func(t *testing.T) {
		assert.Equal(t, 512, gemma4ELayerHeadDim(gemma4SWA(2, 6), 7, 64))
	})
}

func TestGemma4EWindowFor(t *testing.T) {
	for _, period := range []int{6, 5} {
		t.Run(fmt.Sprintf("global layers of a period-%d stack have no window", period), func(t *testing.T) {
			f := Gemma4EWindowFor(gemma4SWA(12, period), 256)
			for j := 0; j < 12; j++ {
				want := 256
				if (j+1)%period == 0 {
					want = 0
				}
				assert.Equal(t, want, f(j), "layer %d", j)
			}
		})
	}

	t.Run("a non-positive window defaults to 512", func(t *testing.T) {
		for _, s := range []int{0, -4} {
			f := Gemma4EWindowFor(gemma4SWA(6, 6), s)
			assert.Equal(t, 512, f(0))
			assert.Equal(t, 0, f(5))
		}
	})
}

func TestGemma4ESpec(t *testing.T) {
	spec := Gemma4ESpec(DEFAULT_KV_SLOTS, 3, 12, 2, 256, 128, gemma4SWA(12, 5))

	t.Run("scalar geometry is copied", func(t *testing.T) {
		assert.Equal(t, int(DEFAULT_KV_SLOTS), spec.Slots)
		assert.Equal(t, 3, spec.Batch)
		assert.Equal(t, 12, spec.NumLayers)
		assert.Equal(t, 2, spec.NumKVHeads)
		assert.Zero(t, spec.HeadDim, "head dim is per layer")
	})

	t.Run("per-layer hooks follow the stated pattern", func(t *testing.T) {
		require.NotNil(t, spec.HeadDimFor)
		require.NotNil(t, spec.WindowFor)
		assert.Equal(t, 256, spec.HeadDimFor(0))
		assert.Equal(t, 512, spec.HeadDimFor(4))
		assert.Equal(t, 256, spec.HeadDimFor(5))
		assert.Equal(t, 128, spec.WindowFor(0))
		assert.Equal(t, 0, spec.WindowFor(4))
		assert.Equal(t, 128, spec.WindowFor(5))
	})

	t.Run("a zero sliding window uses the 512 default", func(t *testing.T) {
		assert.Equal(t, 512, Gemma4ESpec(DEFAULT_KV_SLOTS, 1, 6, 2, 256, 0, gemma4SWA(6, 6)).WindowFor(0))
	})
}

func TestGemma4EKVLayout(t *testing.T) {
	const slots, layers, kvHeads, headDim = 1024, 12, 2, 128

	t.Run("uses the per-layer head dim", func(t *testing.T) {
		swa := gemma4SWA(layers, 6)
		kl := Gemma4EKVLayout(slots, layers, kvHeads, headDim, 256, swa)
		spec := kvlayout.Spec{Slots: slots, Batch: 1, NumLayers: layers, NumKVHeads: kvHeads}
		spec.HeadDimFor = Gemma4ELayerHeadDim(swa, headDim)
		spec.WindowFor = Gemma4EWindowFor(swa, 256)
		want := kvlayout.Build(spec)
		assert.Equal(t, want.KOffsets, kl.KOffsets)
		assert.Equal(t, want.TotalKFloats, kl.TotalKFloats)
		// At 1024 slots a 256 window plus the ring slack is not shorter than the
		// context, so every layer keeps every position and the layout is the
		// plain per-layer-head-dim prefix sum.
		uniform := uint64(6 * slots * kvHeads * headDim)
		assert.NotEqual(t, uniform, kl.KOffsets[6], "a uniform stride would ignore the 512-wide global layer")
		assert.Equal(t, uint64(slots*kvHeads*(5*headDim+512)), kl.KOffsets[6])
	})

	t.Run("a period-5 stack places its global layer fifth", func(t *testing.T) {
		kl := Gemma4EKVLayout(slots, layers, kvHeads, headDim, 256, gemma4SWA(layers, 5))
		assert.Equal(t, uint64(slots*kvHeads*(4*headDim+512)), kl.KOffsets[5])
	})

	t.Run("is the batch-one case of the batched layout", func(t *testing.T) {
		one := Gemma4EKVLayout(DEFAULT_KV_SLOTS, 6, 2, 256, 512, gemma4SWA(6, 6))
		batched := Gemma4EBatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 256, 512, gemma4SWA(6, 6))
		assert.Equal(t, batched.KOffsets, one.KOffsets)
		assert.Equal(t, batched.TotalFloats, one.TotalFloats)
	})
}

func TestGemma4EBatchedKVLayout(t *testing.T) {
	t.Run("batch multiplies the per-sequence size", func(t *testing.T) {
		one := Gemma4EBatchedKVLayout(DEFAULT_KV_SLOTS, 1, 6, 2, 256, 512, gemma4SWA(6, 6))
		four := Gemma4EBatchedKVLayout(DEFAULT_KV_SLOTS, 4, 6, 2, 256, 512, gemma4SWA(6, 6))
		assert.Equal(t, one.PerSeqFloats, four.PerSeqFloats)
		assert.Equal(t, 4*one.TotalFloats, four.TotalFloats)
	})

	t.Run("global layers keep every position, windowed layers a ring", func(t *testing.T) {
		kl := Gemma4EBatchedKVLayout(DEFAULT_KV_SLOTS, 1, 10, 2, 256, 512, gemma4SWA(10, 5))
		assert.Positive(t, kl.RingOf(0))
		assert.Less(t, kl.RingOf(0), int(DEFAULT_KV_SLOTS))
		assert.Zero(t, kl.RingOf(4))
		assert.Positive(t, kl.RingOf(5))
		assert.Zero(t, kl.RingOf(9))
	})
}

func Test_layoutsIsSWA(t *testing.T) {
	t.Run("it reads the flag of every layout", func(t *testing.T) {
		assert.Equal(t, gemma4SWA(6, 6), layoutsIsSWA(gemma4ELayouts(6)))
	})
	t.Run("no layouts give no flags", func(t *testing.T) {
		assert.Empty(t, layoutsIsSWA(nil))
	})
}

func TestBuildSingleGemma4ELayerKernel(t *testing.T) {
	mem := gemma4EMem()
	layouts := gemma4ELayouts(6)
	build := func(layerIdx int, ls int, pleDim int) *gprogram.ProgramBuilder {
		return BuildSingleGemma4ELayerKernel(
			gprogram.NewProgramBuilder(), mem, layerIdx, 6,
			64, 128, 4, 2, 16, pleDim,
			layouts[:ls], nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
	}

	t.Run("each layer builds a non-empty program", func(t *testing.T) {
		for l := 0; l < 6; l++ {
			assert.Greater(t, gemma4EBuildLen(t, build(l, 6, 16)), 0, "layer %d", l)
		}
	})

	t.Run("a layer index outside the layouts returns the builder untouched", func(t *testing.T) {
		assert.Equal(t, 0, gemma4EBuildLen(t, build(5, 3, 16)))
		assert.Equal(t, 0, gemma4EBuildLen(t, build(9, 6, 16)))
	})

	t.Run("the PLE dim adds work to a layer", func(t *testing.T) {
		assert.Greater(t, gemma4EBuildLen(t, build(0, 6, 16)), gemma4EBuildLen(t, build(0, 6, 0)))
	})

	t.Run("shared-KV and explicit rope settings build", func(t *testing.T) {
		ls := gemma4ELayouts(6)
		ls[3].RefKVLayer = 1
		ls[3].RotaryDim = 8
		ls[3].RoPETheta = 500000
		ls[3].LayerOutputScale = 0.5
		ls[3].QKScale = 0.5
		b := BuildSingleGemma4ELayerKernel(
			gprogram.NewProgramBuilder(), mem, 3, 6, 64, 128, 4, 2, 16, 16,
			ls, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		assert.Greater(t, gemma4EBuildLen(t, b), 0)
	})

	t.Run("a zero layout head dim falls back by layer kind", func(t *testing.T) {
		ls := gemma4ELayouts(6)
		for i := range ls {
			ls[i].HeadDim = 0
		}
		for _, l := range []int{0, 5} {
			b := BuildSingleGemma4ELayerKernel(
				gprogram.NewProgramBuilder(), mem, l, 6, 64, 128, 4, 2, 16, 0,
				ls, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
			)
			assert.NotNil(t, b, "layer %d", l)
		}
	})
}

func TestBuildGemma4ELayered(t *testing.T) {
	mem := gemma4EMem()
	layouts := gemma4ELayouts(6)
	build := func(pleDim, numLayers int) (layersLen int, pre bool, tail bool, err error) {
		layered, e := BuildGemma4ELayered(
			mem, numLayers,
			64, 128, 4, 2, 16, pleDim,
			nil, nil, nil, nil,
			layouts, nil, nil,
			gprogram.QUANT_FP_32, 1,
			gprogram.QUANT_FP_32, gprogram.QUANT_FP_32,
			0, 0, 0, 0,
			gprogram.QUANT_FP_32, 0, 0,
			nil, DEFAULT_KV_SLOTS,
		)
		return len(layered.Layers), layered.Pre != nil, layered.Tail != nil, e
	}

	t.Run("PLE dim produces a Pre program and one program per layer", func(t *testing.T) {
		layered, err := BuildGemma4ELayered(
			mem, 6,
			64, 128, 4, 2, 16, 16,
			nil, nil, nil, nil,
			layouts, nil, nil,
			gprogram.QUANT_FP_32, 1,
			gprogram.QUANT_FP_32, gprogram.QUANT_FP_32,
			0, 0, 0, 0,
			gprogram.QUANT_FP_32, 0, 0,
			nil, DEFAULT_KV_SLOTS,
		)
		require.NoError(t, err)
		require.NotNil(t, layered.Pre, "pleDim=16>0 must produce a Pre program")
		assert.Nil(t, layered.Tail, "headVocab=0 must produce no Tail")
		require.Len(t, layered.Layers, 6)
		for l, p := range layered.Layers {
			require.NotNil(t, p, "layer=%d", l)
			assert.Greater(t, p.Len(), 0, "layer=%d", l)
		}
	})

	t.Run("no PLE dim means no Pre program", func(t *testing.T) {
		n, pre, tail, err := build(0, 6)
		require.NoError(t, err)
		assert.Equal(t, 6, n)
		assert.False(t, pre)
		assert.False(t, tail)
	})

	t.Run("zero layers means no Pre program even with a PLE dim", func(t *testing.T) {
		n, pre, _, err := build(16, 0)
		require.NoError(t, err)
		assert.Equal(t, 0, n)
		assert.False(t, pre)
	})

	t.Run("layered programs together match the fused kernel length", func(t *testing.T) {
		fused := BuildGemma4EKernel(
			gprogram.NewProgramBuilder(), mem, 6, 64, 128, 4, 2, 16, 16,
			nil, nil, nil, nil, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		layered, err := BuildGemma4ELayered(
			mem, 6, 64, 128, 4, 2, 16, 16,
			nil, nil, nil, nil, layouts, nil, nil,
			gprogram.QUANT_FP_32, 1,
			gprogram.QUANT_FP_32, gprogram.QUANT_FP_32,
			0, 0, 0, 0, gprogram.QUANT_FP_32, 0, 0,
			nil, DEFAULT_KV_SLOTS,
		)
		require.NoError(t, err)
		total := layered.Pre.Len()
		for _, p := range layered.Layers {
			total += p.Len()
		}
		assert.Equal(t, gemma4EBuildLen(t, fused), total)
	})

	t.Run("pinned rows route only their layer's FFN through the pinned split", func(t *testing.T) {
		layered, err := BuildGemma4ELayered(
			mem, 3,
			64, 128, 4, 2, 16, 0,
			nil, nil, nil, nil,
			layouts, nil, nil,
			gprogram.QUANT_FP_32, 1,
			gprogram.QUANT_FP_32, gprogram.QUANT_FP_32,
			0, 0, 0, 0,
			gprogram.QUANT_FP_32, 0, 0,
			testPinned, DEFAULT_KV_SLOTS,
		)
		require.NoError(t, err)
		assert.Equal(t, []int{0, 3, 0}, pinnedSplitOps(layered))
	})
}

func TestBuildGemma4EKernel(t *testing.T) {
	mem := gemma4EMem()
	layouts := gemma4ELayouts(6)
	build := func(pleDim, numLayers int, opts ...any) *gprogram.ProgramBuilder {
		return BuildGemma4EKernel(
			gprogram.NewProgramBuilder(), mem, numLayers,
			64, 128, 4, 2, 16, pleDim,
			nil, nil, nil, nil,
			layouts, nil, nil,
			gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, opts...,
		)
	}

	t.Run("builds a non-empty program", func(t *testing.T) {
		assert.Greater(t, gemma4EBuildLen(t, build(16, 6)), 0)
	})

	t.Run("zero layers with PLE emit nothing", func(t *testing.T) {
		assert.Equal(t, 0, gemma4EBuildLen(t, build(16, 0)))
	})

	t.Run("PLE adds a prologue op", func(t *testing.T) {
		assert.Greater(t, gemma4EBuildLen(t, build(16, 6)), gemma4EBuildLen(t, build(0, 6)))
	})

	t.Run("PLE quant is accepted from the fifth or fourth option", func(t *testing.T) {
		for _, opts := range [][]any{
			{1, 2, 3, 4, gprogram.QUANT_FP_32},
			{1, 2, 3, gprogram.QUANT_FP_32},
			{1, 2, 3, 4, "not a quant"},
		} {
			assert.Greater(t, gemma4EBuildLen(t, build(16, 2, opts...)), 0)
		}
	})

	t.Run("per-layer overrides are honoured", func(t *testing.T) {
		b := BuildGemma4EKernel(
			gprogram.NewProgramBuilder(), mem, 6,
			64, 128, 4, 2, 16, 0,
			[]uint32{128}, []uint32{4}, []uint32{2}, []uint32{16},
			layouts, nil, nil,
			gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		assert.Greater(t, gemma4EBuildLen(t, b), 0)
	})

	t.Run("program length grows with layers", func(t *testing.T) {
		assert.Greater(t, gemma4EBuildLen(t, build(0, 4)), gemma4EBuildLen(t, build(0, 2)))
	})
}

func TestBuildGemma4EBlock(t *testing.T) {
	mem := gemma4EMem()
	block := func(layerIdx int, batch int) *gprogram.ProgramBuilder {
		ls := gemma4ELayouts(6)
		return BuildGemma4EBlock(
			gprogram.NewProgramBuilder(), mem, layerIdx, ls[layerIdx], 0,
			64, 128, 4, 2, 16, 16, gprogram.QUANT_FP_32, 6, batch, nil, 16, DEFAULT_KV_SLOTS, layoutsIsSWA(ls),
		)
	}

	t.Run("windowed and global layers both build", func(t *testing.T) {
		for _, l := range []int{0, 4, 5} {
			assert.Greater(t, gemma4EBuildLen(t, block(l, 1)), 0, "layer %d", l)
		}
	})

	t.Run("batched decode builds", func(t *testing.T) {
		assert.Greater(t, gemma4EBuildLen(t, block(0, 4)), 0)
	})

	t.Run("a non-positive swa head dim defaults to 256", func(t *testing.T) {
		ls := gemma4ELayouts(6)
		b := BuildGemma4EBlock(
			gprogram.NewProgramBuilder(), mem, 0, ls[0], 0,
			64, 128, 4, 2, 16, 16, gprogram.QUANT_FP_32, 6, 1, nil, 0, DEFAULT_KV_SLOTS, layoutsIsSWA(ls),
		)
		assert.Greater(t, gemma4EBuildLen(t, b), 0)
	})

	t.Run("shared KV with explicit rope, scale and softcap settings builds", func(t *testing.T) {
		ls := gemma4ELayouts(6)
		ls[4].RefKVLayer = 3
		ls[4].RotaryDim = 8
		ls[4].RoPETheta = 123456
		ls[4].LayerOutputScale = 0.7
		ls[4].QKScale = 0.5
		ls[4].AttnSoftcap = 30
		ls[4].SlidingWindow = 128
		b := BuildGemma4EBlock(
			gprogram.NewProgramBuilder(), mem, 4, ls[4], 0,
			64, 128, 4, 2, 16, 16, gprogram.QUANT_FP_32, 6, 1, nil, 16, DEFAULT_KV_SLOTS, layoutsIsSWA(ls),
		)
		assert.Greater(t, gemma4EBuildLen(t, b), 0)
	})
}
