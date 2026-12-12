package graphs

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// FlintConfig carries the architecture facts of the Recursive Flint graph that the per-layer weight layouts do
// not: the routed-expert geometry. Every behaviour that differs from the LLaMA-family graph is a named field or
// a per-layer layout flag (NoRoPE, sinks, IsSWA, IsMoE); nothing is assumed.
type FlintConfig struct {
	HiddenDim     int
	NHeads        int
	NKVHeads      int
	HeadDim       int
	RopeTheta     float32
	FallbackQuant gprogram.VMQuantType
	BatchSize     int
	KVSlots       KVSlots

	// Routed experts (layers whose layout has IsMoE).
	NumExperts     int
	TopK           int
	ExpertInter    int
	Sigmoid        bool
	Renorm         bool
	RouterScale    float32
	ExpertMatBytes uint32
	ExpertQuant    gprogram.VMQuantType
}

// BuildFlintBatchedKernel emits all layers of the Flint stack into b: per layer, attention (per-head Q/K RMSNorm,
// RoPE on the sliding-window layers only, learned attention sink, sliding-window ring or full KV) followed by
// either a dense SwiGLU MLP (leading dense layers) or the routed-expert block with its shared expert.
func BuildFlintBatchedKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	cfg FlintConfig,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) *gprogram.ProgramBuilder {
	layerFn := flintLayerBuilder(mem, numLayers, cfg, layouts, residentLayers, layerLogicalOffsets)
	for l := 0; l < layersToBuild(numLayers); l++ {
		b = layerFn(b, l)
	}
	return b
}

func flintLayerBuilder(
	mem gengine.ActivationMemoryPlan,
	numLayers int,
	cfg FlintConfig,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder {
	if cfg.RopeTheta <= 0 {
		cfg.RopeTheta = 10000.0
	}
	windowFor := layoutsWindowFor(layouts)
	kvl := LlamaBatchedKVLayout(cfg.KVSlots, 1, numLayers, cfg.NKVHeads, cfg.HeadDim, windowFor)

	return func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		var layout gkvcache.TransformerWeightsLayout
		if l < len(layouts) {
			layout = layouts[l]
		}
		// Flint has no post-attention / post-FFN sandwich norm, PLE or layer scale: only the input norms.
		layout.PostAttnRMSNormOffset = -1
		layout.PostRMSNormOffset = -1
		layout.PostFFWRMSNormOffset = -1
		layout.PostLayerNormOffset = -1
		layout.PostNormOffset = -1
		layout.InpGateOffset = -1
		layout.ProjOffset = -1
		layout.AttnSoftcap = 0
		layout.LayerOutputScale = 0

		hd := cfg.HeadDim
		if layout.HeadDim > 0 {
			hd = layout.HeadDim
		}
		theta := cfg.RopeTheta
		if layout.RoPETheta > 0 {
			theta = layout.RoPETheta
		}
		rotaryDim := hd
		if layout.RotaryDim > 0 {
			rotaryDim = layout.RotaryDim
		}
		qkScale := float32(1.0 / math.Sqrt(float64(hd)))
		eps := layout.RMSNormEPS
		if eps <= 0 {
			eps = 1e-6
		}
		layerBase := LayerBase(residentLayers, layerLogicalOffsets, l)

		lc := blocks.LayerConfig{
			HiddenDim:       cfg.HiddenDim,
			InterDim:        layout.IntermediateDim,
			NHeads:          cfg.NHeads,
			NKVHeads:        cfg.NKVHeads,
			HeadDim:         hd,
			RotaryDim:       rotaryDim,
			ThetaBase:       theta,
			QKScale:         qkScale,
			WindowSize:      windowFor(l),
			RingSlots:       kvl.RingOf(l),
			IsSwiGLU:        true,
			NoPostAttnNorm:  true,
			NoVNorm:         true,
			NoRoPE:          layout.NoRoPE,
			RoPEInterleaved: !layout.RoPEHalfSplit,
			HasSink:         layout.HasSinks,
			RMSNormEPS:      eps,
			NormType:        uint32(layout.NormType),
			FallbackQuant:   cfg.FallbackQuant,
			ScaleVal:        1.0,
			KCacheOffset:    kvl.KOffset(l),
			VCacheOffset:    kvl.VOffset(l),
			BatchSize:       cfg.BatchSize,
		}
		if layout.HasSinks {
			lc.SinkWeightOffset = layout.SinksOffset
		}
		b = blocks.BuildTransformerAttention(b, mem, layout, layerBase, lc)

		rows := cfg.BatchSize
		if rows < 1 {
			rows = 1
		}
		if layout.IsMoE {
			return blocks.BuildMoEBlock(b, mem, layout, layerBase, l, blocks.MoEConfig{
				HiddenDim: cfg.HiddenDim, NumExperts: cfg.NumExperts, TopK: cfg.TopK, ExpertInter: cfg.ExpertInter,
				SharedInter: layout.IntermediateDim, Sigmoid: cfg.Sigmoid, Renorm: cfg.Renorm, Scale: cfg.RouterScale,
				ExpertMatBytes: cfg.ExpertMatBytes, ExpertQuant: cfg.ExpertQuant,
				RMSNormEPS: eps, NormType: uint32(layout.NormType), FallbackQuant: cfg.FallbackQuant, BatchSize: cfg.BatchSize,
			})
		}
		b = blocks.BuildMLPBlock(b, mem, layout, layerBase, cfg.HiddenDim, layout.IntermediateDim, eps, uint32(layout.NormType),
			cfg.FallbackQuant, true, cfg.BatchSize, nil, false)
		return b.ResidualAdd(mem.HiddenIn, mem.FFNDownOut, mem.HiddenIn, rows*cfg.HiddenDim, 1.0)
	}
}
