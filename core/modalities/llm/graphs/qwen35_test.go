package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

const (
	q35Hidden, q35Inter              = 64, 128
	q35AttnHeads, q35AttnKVHeads     = 4, 2
	q35AttnHeadDim                   = 16
	q35VHeads, q35KHeads, q35DeltaHD = 4, 2, 16
	q35ConvKernel                    = 4
	q35ConvDim                       = 2*q35KHeads*q35DeltaHD + q35VHeads*q35DeltaHD
)

// q35Layouts builds hybrid Qwen3.5 layouts for the given linear-attention flags.
func q35Layouts(isLinear []bool) []gkvcache.TransformerWeightsLayout {
	layouts := make([]gkvcache.TransformerWeightsLayout, len(isLinear))
	for l := range layouts {
		base := int64(l * 100000)
		layouts[l] = gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset:    base,
			PostAttnRMSNormOffset: base + 100,
			FFNRMSNormOffset:      -1,
			WgateOffset:           base + 200,
			WupOffset:             base + 300,
			WdownOffset:           base + 400,
			RefKVLayer:            -1,
			RMSNormEPS:            1e-5,
			IsLinearAttn:          isLinear[l],
		}
		if isLinear[l] {
			layouts[l].SSMQKVOffset = base + 500
			layouts[l].SSMGateOffset = base + 600
			layouts[l].SSMAlphaOffset = base + 700
			layouts[l].SSMBetaOffset = base + 800
			layouts[l].SSMConv1DOffset = base + 900
			layouts[l].SSMOutOffset = base + 1000
			layouts[l].SSMAOffset = base + 1100
		} else {
			layouts[l].WqOffset = base + 500
			layouts[l].WkOffset = base + 600
			layouts[l].WvOffset = base + 700
			layouts[l].WoOffset = base + 800
		}
	}
	return layouts
}

// q35Config builds a small Qwen35Config for batch B.
func q35Config(B int) Qwen35Config {
	return Qwen35Config{
		HiddenDim: q35Hidden, InterDim: q35Inter,
		FullAttnNHeads: q35AttnHeads, FullAttnNKVHeads: q35AttnKVHeads, FullAttnHeadDim: q35AttnHeadDim,
		NumVHeads: q35VHeads, NumKHeads: q35KHeads, DeltaHeadDim: q35DeltaHD, ConvKernel: q35ConvKernel,
		RopeTheta: 10000.0, FallbackQuant: gprogram.QUANT_FP_32,
		BatchB: B, RowsPerSeq: 1,
	}
}

func TestQwen35DeltaNetLayout(t *testing.T) {
	const (
		layers     = 12
		batch      = 2
		numVHeads  = 4
		headDim    = 32
		convDim    = 96
		convKernel = 4
	)
	isLinear := hybridLayers(layers)
	stateOff, histOff, totalState, totalHist := Qwen35DeltaNetLayout(batch, isLinear, numVHeads, headDim, convDim, convKernel)

	t.Run("only linear-attention layers get a region", func(t *testing.T) {
		for l, lin := range isLinear {
			_, hasState := stateOff[l]
			_, hasHist := histOff[l]
			assert.Equal(t, lin, hasState, "state, layer %d", l)
			assert.Equal(t, lin, hasHist, "history, layer %d", l)
		}
	})

	t.Run("offsets are compact and strictly increasing", func(t *testing.T) {
		perState := uint64(batch * numVHeads * headDim * headDim)
		perHist := uint64(batch * convDim * (convKernel - 1))
		idx := uint64(0)
		for l, lin := range isLinear {
			if !lin {
				continue
			}
			assert.Equal(t, idx*perState, stateOff[l], "state offset, layer %d", l)
			assert.Equal(t, idx*perHist, histOff[l], "history offset, layer %d", l)
			idx++
		}
		assert.Equal(t, idx*perState, totalState)
		assert.Equal(t, idx*perHist, totalHist)
	})

	t.Run("batch multiplies the pool", func(t *testing.T) {
		_, _, s1, h1 := Qwen35DeltaNetLayout(1, isLinear, numVHeads, headDim, convDim, convKernel)
		assert.Equal(t, 2*s1, totalState)
		assert.Equal(t, 2*h1, totalHist)
	})

	t.Run("a batch below one is treated as one", func(t *testing.T) {
		_, _, s0, h0 := Qwen35DeltaNetLayout(0, isLinear, numVHeads, headDim, convDim, convKernel)
		_, _, s1, h1 := Qwen35DeltaNetLayout(1, isLinear, numVHeads, headDim, convDim, convKernel)
		assert.Equal(t, s1, s0)
		assert.Equal(t, h1, h0)
	})

	t.Run("an all-attention stack needs no DeltaNet pool", func(t *testing.T) {
		none := make([]bool, layers)
		so, ho, ts, th := Qwen35DeltaNetLayout(batch, none, numVHeads, headDim, convDim, convKernel)
		assert.Empty(t, so)
		assert.Empty(t, ho)
		assert.Zero(t, ts)
		assert.Zero(t, th)
	})

	t.Run("an empty layer list yields empty maps and zero totals", func(t *testing.T) {
		so, ho, ts, th := Qwen35DeltaNetLayout(1, nil, numVHeads, headDim, convDim, convKernel)
		assert.NotNil(t, so)
		assert.NotNil(t, ho)
		assert.Zero(t, ts)
		assert.Zero(t, th)
	})
}

func TestQwen35FullAttnKVLayout(t *testing.T) {
	const slots, batch, layers, kvHeads, headDim = 1024, 2, 12, 2, 128
	isLinear := make([]bool, layers)
	for i := range isLinear {
		isLinear[i] = i%4 != 3
	}

	t.Run("skips the linear-attention layers", func(t *testing.T) {
		kOff, totalK, _, _ := Qwen35FullAttnKVLayout(slots, batch, isLinear, kvHeads, headDim)
		assert.Len(t, kOff, layers/4, "only the full-attention layers get a region")
		for l, lin := range isLinear {
			_, ok := kOff[l]
			assert.Equal(t, !lin, ok, "layer %d", l)
		}
		require.Contains(t, kOff, 3)
		assert.Equal(t, uint64(0), kOff[3])
		assert.Equal(t, uint64(layers/4)*uint64(slots*kvHeads*headDim), totalK)
	})

	t.Run("regions are consecutive and K/V/batch totals are consistent", func(t *testing.T) {
		kOff, totalK, perSeq, total := Qwen35FullAttnKVLayout(slots, batch, isLinear, kvHeads, headDim)
		region := uint64(slots * kvHeads * headDim)
		assert.Equal(t, region, kOff[7]-kOff[3])
		assert.Equal(t, 2*totalK, perSeq)
		assert.Equal(t, uint64(batch)*perSeq, total)
	})

	t.Run("an all-linear stack has no KV at all", func(t *testing.T) {
		all := []bool{true, true, true}
		kOff, totalK, perSeq, total := Qwen35FullAttnKVLayout(slots, 1, all, kvHeads, headDim)
		assert.Empty(t, kOff)
		assert.Zero(t, totalK)
		assert.Zero(t, perSeq)
		assert.Zero(t, total)
	})
}

func TestCreateQwen35Scratch(t *testing.T) {
	s := CreateQwen35Scratch(2560, 10240, 24, 4, 256, 8, 4, 128, 512, 1, 16)

	t.Run("every region has a distinct offset", func(t *testing.T) {
		offs := map[uint64]string{}
		for name, off := range map[string]uint64{
			"HiddenIn": s.HiddenIn, "NormIn": s.NormIn, "QGateRaw": s.QGateRaw,
			"ActQ": s.ActQ, "Gate": s.Gate, "ActK": s.ActK, "ActV": s.ActV,
			"AttnScores": s.AttnScores, "AttnOut": s.AttnOut,
			"MixedQKVRaw": s.MixedQKVRaw, "MixedQKVConv": s.MixedQKVConv,
			"QKVPlanar": s.QKVPlanar, "BetaRaw": s.BetaRaw, "AlphaRaw": s.AlphaRaw,
			"ZGate": s.ZGate, "DeltaOut": s.DeltaOut,
		} {
			prev, dup := offs[off]
			assert.False(t, dup, "%s and %s share offset %d -- one would overwrite the other", name, prev, off)
			offs[off] = name
		}
	})

	t.Run("BetaRaw immediately follows QKVPlanar", func(t *testing.T) {
		require.Greater(t, s.BetaRaw, s.QKVPlanar)
		assert.Equal(t, s.QKVPlanar+uint64(16*512), s.BetaRaw, "rows*convDim floats of planar Q/K/V, no gap")
	})

	t.Run("the MLP plan shares HiddenIn and fits within TotalFloats", func(t *testing.T) {
		assert.Equal(t, s.HiddenIn, s.MLP.HiddenIn)
		assert.Equal(t, s.MLP.FFNDownOut+uint64(2560*16), s.TotalFloats)
		assert.Greater(t, s.MLP.FFNIn, s.DeltaOut)
	})

	t.Run("the scratch grows with the row count", func(t *testing.T) {
		big := CreateQwen35Scratch(2560, 10240, 24, 4, 256, 8, 4, 128, 512, 1, 32)
		assert.Greater(t, big.TotalFloats, s.TotalFloats)
	})

	t.Run("zero rows still yield a valid scratch with attention score space", func(t *testing.T) {
		z := CreateQwen35Scratch(64, 128, 4, 2, 16, 4, 2, 16, 96, 1, 0)
		assert.Equal(t, uint64(1*4*16*(16+2)), z.AttnOut-z.AttnScores)
	})
}

func Test_buildQwen35FullAttentionBlock(t *testing.T) {
	s := CreateQwen35Scratch(q35Hidden, q35Inter, q35AttnHeads, q35AttnKVHeads, q35AttnHeadDim, q35VHeads, q35KHeads, q35DeltaHD, q35ConvDim, 1, 1)
	layout := q35Layouts([]bool{false})[0]
	build := func(l gkvcache.TransformerWeightsLayout, rows int) int {
		b := buildQwen35FullAttentionBlock(
			gprogram.NewProgramBuilder(), s, l, 0,
			q35AttnHeads, q35AttnKVHeads, q35AttnHeadDim, q35Hidden,
			q35AttnHeadDim, 10000, 0, 4096, 1e-5, 0, gprogram.QUANT_FP_32, 1, rows, nil,
		)
		prog, err := b.Build()
		require.NoError(t, err)
		return prog.Len()
	}

	t.Run("emits a non-empty program", func(t *testing.T) {
		assert.Greater(t, build(layout, 1), 0)
	})

	t.Run("negative offsets are treated as absent weights and still build", func(t *testing.T) {
		l := layout
		l.WqNormOffset = -1
		l.WkNormOffset = -1
		assert.Greater(t, build(l, 1), 0)
	})

	t.Run("zero rows is clamped for the attention step", func(t *testing.T) {
		assert.NotPanics(t, func() { build(layout, 0) })
	})

	t.Run("the op count does not depend on the row count", func(t *testing.T) {
		assert.Equal(t, build(layout, 1), build(layout, 3))
	})
}

func Test_buildQwen35DeltaNetBlock(t *testing.T) {
	s := CreateQwen35Scratch(q35Hidden, q35Inter, q35AttnHeads, q35AttnKVHeads, q35AttnHeadDim, q35VHeads, q35KHeads, q35DeltaHD, q35ConvDim, 1, 1)
	layout := q35Layouts([]bool{true})[0]
	build := func(l gkvcache.TransformerWeightsLayout, B, rowsPerSeq int) int {
		b := buildQwen35DeltaNetBlock(
			gprogram.NewProgramBuilder(), s, l, 0,
			q35VHeads, q35KHeads, q35DeltaHD, q35Hidden, q35ConvKernel,
			0, 0, 1e-5, 0, gprogram.QUANT_FP_32, B, rowsPerSeq, nil,
		)
		prog, err := b.Build()
		require.NoError(t, err)
		return prog.Len()
	}

	t.Run("emits a non-empty program", func(t *testing.T) {
		assert.Greater(t, build(layout, 1, 1), 0)
	})

	t.Run("batch and rows per sequence do not change the op count", func(t *testing.T) {
		assert.Equal(t, build(layout, 1, 1), build(layout, 2, 1))
		assert.Equal(t, build(layout, 1, 1), build(layout, 1, 4))
	})

	t.Run("negative offsets are treated as absent weights", func(t *testing.T) {
		l := layout
		l.SSMAOffset = -1
		l.SSMConv1DOffset = -1
		assert.Greater(t, build(l, 1, 1), 0)
	})
}

func TestBuildQwen35BatchedKernel(t *testing.T) {
	isLinear := hybridLayers(8)
	layouts := q35Layouts(isLinear)
	kvOff, totalK, _, _ := Qwen35FullAttnKVLayout(DEFAULT_KV_SLOTS, 1, isLinear, q35AttnKVHeads, q35AttnHeadDim)
	stOff, hiOff, _, _ := Qwen35DeltaNetLayout(1, isLinear, q35VHeads, q35DeltaHD, q35ConvDim, q35ConvKernel)
	build := func(cfg Qwen35Config, n int) int {
		b := BuildQwen35BatchedKernel(gprogram.NewProgramBuilder(), cfg, n, layouts, nil, nil, kvOff, totalK, stOff, hiOff)
		require.NotNil(t, b)
		prog, err := b.Build()
		require.NoError(t, err)
		return prog.Len()
	}

	t.Run("builds a non-empty program for several batch sizes", func(t *testing.T) {
		for _, B := range []int{1, 2} {
			assert.Greater(t, build(q35Config(B), 8), 0, "B=%d", B)
		}
	})

	t.Run("zero layers append nothing", func(t *testing.T) {
		assert.Equal(t, 0, build(q35Config(1), 0))
	})

	t.Run("length grows with the layer count", func(t *testing.T) {
		assert.Greater(t, build(q35Config(1), 4), build(q35Config(1), 1))
	})

}

func TestBuildQwen35Layered(t *testing.T) {
	const numLayers = 8
	isLinear := hybridLayers(numLayers)
	layouts := q35Layouts(isLinear)
	fullAttnKVOff, fullAttnTotalK, _, _ := Qwen35FullAttnKVLayout(DEFAULT_KV_SLOTS, 1, isLinear, q35AttnKVHeads, q35AttnHeadDim)
	deltaStateOff, deltaHistOff, _, _ := Qwen35DeltaNetLayout(1, isLinear, q35VHeads, q35DeltaHD, q35ConvDim, q35ConvKernel)

	t.Run("layered split sums to the fused program", func(t *testing.T) {
		for _, B := range []int{1, 2} {
			cfg := q35Config(B)

			fused := BuildQwen35BatchedKernel(
				gprogram.NewProgramBuilder(), cfg, numLayers, layouts, nil, nil,
				fullAttnKVOff, fullAttnTotalK, deltaStateOff, deltaHistOff,
			)
			fusedProg, ferr := fused.Build()
			require.NoError(t, ferr, "B=%d", B)

			layered, lerr := BuildQwen35Layered(
				cfg, numLayers, layouts, nil, nil,
				fullAttnKVOff, fullAttnTotalK, deltaStateOff, deltaHistOff,
			)
			require.NoError(t, lerr, "B=%d", B)

			assert.Nil(t, layered.Pre, "B=%d", B)
			assert.Nil(t, layered.Tail, "B=%d", B)
			require.Len(t, layered.Layers, numLayers, "B=%d", B)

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
		layered, err := BuildQwen35Layered(q35Config(1), 0, layouts, nil, nil,
			fullAttnKVOff, fullAttnTotalK, deltaStateOff, deltaHistOff)
		require.NoError(t, err)
		assert.NotNil(t, layered.Layers)
		assert.Empty(t, layered.Layers)
	})
}

func Test_qwen35LayerBuilder(t *testing.T) {
	isLinear := hybridLayers(8)
	layouts := q35Layouts(isLinear)
	kvOff, totalK, _, _ := Qwen35FullAttnKVLayout(DEFAULT_KV_SLOTS, 1, isLinear, q35AttnKVHeads, q35AttnHeadDim)
	stOff, hiOff, _, _ := Qwen35DeltaNetLayout(1, isLinear, q35VHeads, q35DeltaHD, q35ConvDim, q35ConvKernel)
	mk := func(cfg Qwen35Config, ls []gkvcache.TransformerWeightsLayout) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
		return qwen35LayerBuilder(cfg, ls, nil, nil, kvOff, totalK, stOff, hiOff)
	}
	buildLen := func(t *testing.T, fn func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder, l int) int {
		t.Helper()
		b := fn(gprogram.NewProgramBuilder(), l)
		require.NotNil(t, b)
		prog, err := b.Build()
		require.NoError(t, err)
		return prog.Len()
	}

	t.Run("linear and full-attention layers both build", func(t *testing.T) {
		fn := mk(q35Config(1), layouts)
		assert.Greater(t, buildLen(t, fn, 0), 0, "linear layer")
		assert.Greater(t, buildLen(t, fn, 3), 0, "full-attention layer")
	})

	t.Run("a missing FFN norm offset falls back to the post-attention norm", func(t *testing.T) {
		withFallback := layouts
		explicit := q35Layouts(isLinear)
		for i := range explicit {
			explicit[i].FFNRMSNormOffset = explicit[i].PostAttnRMSNormOffset
		}
		fnA := mk(q35Config(1), withFallback)
		fnB := mk(q35Config(1), explicit)
		assert.Equal(t, buildLen(t, fnB, 0), buildLen(t, fnA, 0))
	})

	t.Run("a layer beyond the layouts is a full-attention zero layout", func(t *testing.T) {
		fn := mk(q35Config(1), layouts[:1])
		assert.NotPanics(t, func() { fn(gprogram.NewProgramBuilder(), 5) })
	})

	t.Run("a zero batch is clamped to one row", func(t *testing.T) {
		cfg := q35Config(0)
		cfg.RowsPerSeq = 0
		fn := mk(cfg, layouts)
		assert.NotPanics(t, func() { fn(gprogram.NewProgramBuilder(), 3) })
	})

	t.Run("layout rope overrides apply on full-attention layers", func(t *testing.T) {
		ls := q35Layouts(isLinear)
		ls[3].RotaryDim = 8
		ls[3].RoPETheta = 500000
		assert.Greater(t, buildLen(t, mk(q35Config(1), ls), 3), 0)
	})
}
