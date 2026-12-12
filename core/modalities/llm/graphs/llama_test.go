package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

const (
	llamaLayers   = 4
	llamaHidden   = 256
	llamaInter    = 688
	llamaHeads    = 8
	llamaKVHeads  = 2
	llamaHeadDim  = 32
	llamaRopeBase = float32(10000.0)
)

func TestLlamaBatchedKVLayout(t *testing.T) {
	t.Run("regions are uniform and K/V/sequence totals are consistent", func(t *testing.T) {
		kl := LlamaBatchedKVLayout(DEFAULT_KV_SLOTS, 3, llamaLayers, llamaKVHeads, llamaHeadDim, nil)
		require.Len(t, kl.KOffsets, llamaLayers)
		assert.Equal(t, uint64(int(DEFAULT_KV_SLOTS)*llamaKVHeads*llamaHeadDim), kl.KOffsets[1])
		assert.Equal(t, uint64(llamaLayers*int(DEFAULT_KV_SLOTS)*llamaKVHeads*llamaHeadDim), kl.TotalKFloats)
		assert.Equal(t, 2*kl.TotalKFloats, kl.PerSeqFloats)
		assert.Equal(t, kl.PerSeqFloats*3, kl.TotalFloats)
	})

	t.Run("agrees with kvlayout.Build for the same spec", func(t *testing.T) {
		const slots, batch, layers, kvHeads, headDim = 1024, 2, 12, 2, 128
		kl := LlamaBatchedKVLayout(slots, batch, layers, kvHeads, headDim, nil)
		want := kvlayout.Build(kvlayout.Spec{
			Slots: slots, Batch: batch, NumLayers: layers, NumKVHeads: kvHeads, HeadDim: headDim,
		})
		assert.Equal(t, want.KOffsets, kl.KOffsets)
		assert.Equal(t, want.TotalKFloats, kl.TotalKFloats)
		assert.Equal(t, want.PerSeqFloats, kl.PerSeqFloats)
		assert.Equal(t, want.TotalFloats, kl.TotalFloats)
	})

	t.Run("slots scale the layout linearly", func(t *testing.T) {
		aTotal := LlamaBatchedKVLayout(1024, 1, 8, 2, 64, nil).TotalKFloats
		bTotal := LlamaBatchedKVLayout(2048, 1, 8, 2, 64, nil).TotalKFloats
		assert.Equal(t, 2*aTotal, bTotal)
	})

	t.Run("a windowed layer keeps a ring shorter than the context", func(t *testing.T) {
		kl := LlamaBatchedKVLayout(DEFAULT_KV_SLOTS, 1, 2, 2, 16, SlidingWindowFor([]bool{true, false}, 128))
		assert.Less(t, kl.RingOf(0), int(DEFAULT_KV_SLOTS))
		assert.Positive(t, kl.RingOf(0))
		assert.Zero(t, kl.RingOf(1), "a full-attention layer keeps every position")
	})
}

func TestBuildLlamaBatchedKernel(t *testing.T) {
	layouts := llamaTestLayouts(llamaLayers, llamaHeadDim)

	t.Run("builds a non-empty program for several batch sizes", func(t *testing.T) {
		for _, B := range []int{1, 2, 4} {
			mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, B)
			res := BuildLlamaBatchedKernel(
				gprogram.NewProgramBuilder(), mem, llamaLayers,
				llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
				llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS,
			)
			require.NotNil(t, res, "B=%d", B)
			prog, err := res.Build()
			require.NoError(t, err, "B=%d", B)
			assert.Greater(t, prog.Len(), 0, "B=%d", B)
		}
	})

	t.Run("zero layers append nothing", func(t *testing.T) {
		mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, 1)
		res := BuildLlamaBatchedKernel(
			gprogram.NewProgramBuilder(), mem, 0,
			llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
			llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
		)
		require.NotNil(t, res)
		prog, err := res.Build()
		require.NoError(t, err)
		assert.Equal(t, 0, prog.Len())
	})

	t.Run("program length grows linearly with the layer count", func(t *testing.T) {
		mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, 1)
		build := func(n int) int {
			res := BuildLlamaBatchedKernel(
				gprogram.NewProgramBuilder(), mem, n,
				llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
				llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS,
			)
			prog, err := res.Build()
			require.NoError(t, err)
			return prog.Len()
		}
		assert.Equal(t, 2*build(1), build(2))
	})
}

func TestBuildLlamaLayered(t *testing.T) {
	layouts := llamaTestLayouts(llamaLayers, llamaHeadDim)

	t.Run("layered split sums to the fused program for several batch sizes", func(t *testing.T) {
		for _, B := range []int{1, 2, 4} {
			mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, B)

			fused := BuildLlamaBatchedKernel(
				gprogram.NewProgramBuilder(), mem, llamaLayers,
				llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
				llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS,
			)
			fusedProg, ferr := fused.Build()
			require.NoError(t, ferr, "B=%d", B)

			layered, lerr := BuildLlamaLayered(
				mem, llamaLayers, llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
				llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, B, DEFAULT_KV_SLOTS, nil,
			)
			require.NoError(t, lerr, "B=%d", B)

			assert.Nil(t, layered.Pre, "B=%d: LLaMA-family has no PLE highway", B)
			assert.Nil(t, layered.Tail, "B=%d: the RMSNorm+LM-head tail stays on MathEngine", B)
			require.Len(t, layered.Layers, llamaLayers, "B=%d", B)

			total := 0
			for l, p := range layered.Layers {
				require.NotNil(t, p, "B=%d layer=%d", B, l)
				assert.Greater(t, p.Len(), 0, "B=%d layer=%d", B, l)
				total += p.Len()
			}
			assert.Equal(t, fusedProg.Len(), total, "B=%d", B)
		}
	})

	t.Run("zero layers yield an empty non-nil Layers slice", func(t *testing.T) {
		mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, 1)
		layered, err := BuildLlamaLayered(
			mem, 0, llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
			llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil,
		)
		require.NoError(t, err)
		assert.NotNil(t, layered.Layers)
		assert.Empty(t, layered.Layers)
	})

	t.Run("pinned rows route only their layer's FFN through the pinned split", func(t *testing.T) {
		mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, 1)
		layered, err := BuildLlamaLayered(
			mem, 3, llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
			llamaRopeBase, layouts, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, testPinned,
		)
		require.NoError(t, err)
		assert.Equal(t, []int{0, 3, 0}, pinnedSplitOps(layered))
	})
}

func Test_llamaLayerBuilder(t *testing.T) {
	mem := gengine.CreateActivationMemoryPlan(llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim, 4096, 1)
	layouts := llamaTestLayouts(llamaLayers, llamaHeadDim)
	buildLen := func(t *testing.T, fn func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder, l int) int {
		t.Helper()
		res := fn(gprogram.NewProgramBuilder(), l)
		require.NotNil(t, res)
		prog, err := res.Build()
		require.NoError(t, err)
		return prog.Len()
	}
	mk := func(ls []gkvcache.TransformerWeightsLayout) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
		return llamaLayerBuilder(mem, llamaLayers, llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
			llamaRopeBase, ls, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil)
	}

	t.Run("each layer index produces a non-empty program", func(t *testing.T) {
		fn := mk(layouts)
		for l := 0; l < llamaLayers; l++ {
			assert.Greater(t, buildLen(t, fn, l), 0, "layer %d", l)
		}
	})

	t.Run("zero rope theta, head dim and kv heads fall back to defaults", func(t *testing.T) {
		bare := llamaTestLayouts(llamaLayers, 0)
		for i := range bare {
			bare[i].RoPETheta = 0
		}
		fn := llamaLayerBuilder(mem, llamaLayers, llamaHidden, llamaInter, llamaHeads, 0, 0,
			0, bare, nil, nil, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil)
		assert.Greater(t, buildLen(t, fn, 0), 0)
	})

	t.Run("a layer index beyond the layouts uses the zero layout without panicking", func(t *testing.T) {
		fn := mk(layouts[:1])
		assert.NotPanics(t, func() { fn(gprogram.NewProgramBuilder(), 3) })
	})

	t.Run("QKV bias offsets add ops", func(t *testing.T) {
		biased := llamaTestLayouts(llamaLayers, llamaHeadDim)
		for i := range biased {
			biased[i].WqBiasOffset = 1000
			biased[i].WkBiasOffset = 1100
			biased[i].WvBiasOffset = 1200
		}
		plain := buildLen(t, mk(layouts), 0)
		withBias := buildLen(t, mk(biased), 0)
		assert.Greater(t, withBias, plain, "bias adds ops")

	})

	t.Run("Gemma-only layout fields are ignored on the LLaMA path", func(t *testing.T) {
		gem := llamaTestLayouts(llamaLayers, llamaHeadDim)
		for i := range gem {
			gem[i].PostAttnRMSNormOffset = 1600
			gem[i].AttnSoftcap = 50
			gem[i].LayerOutputScale = 0.5
		}
		assert.Equal(t, buildLen(t, mk(layouts), 0), buildLen(t, mk(gem), 0))
	})

	t.Run("Qwen3 q/k norm weights add the per-head QK norm without V", func(t *testing.T) {
		count := func(t *testing.T, ls []gkvcache.TransformerWeightsLayout) (n int, op gprogram.VMMicroOp) {
			t.Helper()
			prog, err := mk(ls)(gprogram.NewProgramBuilder(), 0).Build()
			require.NoError(t, err)
			for _, o := range prog.Ops() {
				if o.OpCode == uint32(gprogram.OP_QK_NORM) {
					n, op = n+1, o
				}
			}
			return n, op
		}
		n, _ := count(t, layouts)
		assert.Zero(t, n, "LLaMA has no QK norm")
		qwen := llamaTestLayouts(llamaLayers, llamaHeadDim)
		for i := range qwen {
			qwen[i].WqNormOffset = 1400
			qwen[i].WkNormOffset = 1500
		}
		n, op := count(t, qwen)
		require.Equal(t, 1, n)
		assert.Equal(t, uint64(1400), op.InBOffset, "q norm weight")
		assert.Equal(t, uint64(1500), op.AuxOffset, "k norm weight")
		assert.Zero(t, op.ScalarParam2, "V is not normalised")
	})

	t.Run("layer bases come from the logical offsets", func(t *testing.T) {
		offs := []uint64{0, 5000, 10000, 15000}
		fn := llamaLayerBuilder(mem, llamaLayers, llamaHidden, llamaInter, llamaHeads, llamaKVHeads, llamaHeadDim,
			llamaRopeBase, layouts, []backend.DevicePtr{}, offs, gprogram.QUANT_FP_32, 1, DEFAULT_KV_SLOTS, nil)
		assert.Greater(t, buildLen(t, fn, 2), 0)
	})

	t.Run("the ToVMQuant alias maps backend quants to VM quants", func(t *testing.T) {
		tests := []struct {
			name     string
			input    backend.QuantType
			fallback gprogram.VMQuantType
			expected gprogram.VMQuantType
		}{
			{"q6k", backend.QUANT_Q_6_K, gprogram.QUANT_FP_32, gprogram.QUANT_Q_6_K},
			{"q4k", backend.QUANT_Q_4_K, gprogram.QUANT_FP_32, gprogram.QUANT_Q_4_K},
			{"q80", backend.QUANT_Q_8_0, gprogram.QUANT_FP_32, gprogram.QUANT_Q_8_0},
			{"fp16", backend.QUANT_FP_16, gprogram.QUANT_FP_32, gprogram.QUANT_FP_16},
			{"fp32 ignores fallback", backend.QUANT_FP_32, gprogram.QUANT_FP_16, gprogram.QUANT_FP_32},
			{"unknown uses fallback", backend.QuantType(999), gprogram.QUANT_FP_32, gprogram.QUANT_FP_32},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				assert.Equal(t, tc.expected, ToVMQuant(tc.input, tc.fallback))
			})
		}
	})
}
