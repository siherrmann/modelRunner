package blocks

import (
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// MoEConfig describes the routed-expert feed-forward of one layer (Recursive Flint, and the shape of any
// sigmoid/softmax top-k mixture of experts with SwiGLU experts and an optional always-on shared expert).
// Every behaviour is an explicit flag: nothing here is assumed by the dense path.
type MoEConfig struct {
	HiddenDim     int
	NumExperts    int
	TopK          int
	ExpertInter   int  // intermediate width of one routed expert
	SharedInter   int  // intermediate width of the shared expert, 0 = none
	Sigmoid       bool // router scores are sigmoid(logit) (else softmax over experts)
	Renorm        bool // renormalise the selected scores to sum to 1 (norm_topk_prob)
	Scale         float32
	Experts       ExpertFormat
	RMSNormEPS    float32
	NormType      uint32
	FallbackQuant gprogram.VMQuantType
	BatchSize     int
}

// ExpertFormat describes the weights of one layer's routed experts. An expert unit is gate|up|down back to back; gate and up share
// format and size, down may have its own.
type ExpertFormat struct {
	MatBytes     uint32 // bytes of the gate or the up matrix of one expert
	GateUp, Down gprogram.VMQuantType
}

// BuildMoEBlock emits the feed-forward half of a routed-expert layer:
//
//	ffn_norm -> router GEMV -> top-k routing -> routed experts (gate/up/SwiGLU, down) -> shared expert ->
//	hidden += shared + sum_k w_k * expert_k(x)
//
// The activation plan must carry the MoE regions (ActivationMemoryPlan.WithMoE) sized for BatchSize rows.
// layout.RouterOffset/RouterQuant locate the router weight; layout.W{gate,up,down}* the shared expert.
func BuildMoEBlock(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	layerIdx int,
	cfg MoEConfig,
) *gprogram.ProgramBuilder {
	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}
	rows := cfg.BatchSize
	if rows < 1 {
		rows = 1
	}
	H := cfg.HiddenDim

	b = b.RMSNormBatched(mem.HiddenIn, getOff(layout.FFNRMSNormOffset), mem.FFNIn, H, cfg.RMSNormEPS, cfg.NormType, cfg.BatchSize)

	flags := uint32(0)
	if cfg.Sigmoid {
		flags |= gprogram.MOE_ROUTE_SIGMOID
	}
	if cfg.Renorm {
		flags |= gprogram.MOE_ROUTE_RENORM
	}
	scale := cfg.Scale
	if scale == 0 {
		scale = 1
	}
	b = b.MoERouteFromHidden(mem.FFNIn, getOff(layout.RouterOffset), mem.MoELogits, mem.MoEScratch, rows, cfg.NumExperts, H, cfg.TopK, flags, scale, layerIdx)
	b = b.MoEGateUp(mem.FFNIn, mem.MoEAct, mem.MoEScratch, rows, H, cfg.ExpertInter, cfg.TopK, cfg.Experts.MatBytes, layerIdx, cfg.NumExperts, cfg.Experts.GateUp)
	b = b.MoEDown(mem.MoEAct, mem.MoEY, mem.MoEScratch, rows, cfg.ExpertInter, H, cfg.TopK, cfg.Experts.MatBytes, layerIdx, cfg.NumExperts, cfg.Experts.Down)

	hasShared := cfg.SharedInter > 0
	if hasShared {
		qg := ToVMQuant(layout.WgateQuant, cfg.FallbackQuant)
		qu := ToVMQuant(layout.WupQuant, cfg.FallbackQuant)
		qd := ToVMQuant(layout.WdownQuant, cfg.FallbackQuant)
		if rows > 1 {
			b = b.
				QuantizedGEMM(mem.FFNIn, getOff(layout.WgateOffset), mem.FFNGate, rows, H, cfg.SharedInter, qg).
				QuantizedGEMM(mem.FFNIn, getOff(layout.WupOffset), mem.FFNUp, rows, H, cfg.SharedInter, qu)
		} else {
			b = b.
				QuantizedGEMV(mem.FFNIn, getOff(layout.WgateOffset), mem.FFNGate, H, cfg.SharedInter, qg).
				QuantizedGEMV(mem.FFNIn, getOff(layout.WupOffset), mem.FFNUp, H, cfg.SharedInter, qu)
		}
		b = AddLoRA(b, mem, layout, "ffn_gate_shexp", mem.FFNIn, mem.FFNGate, rows)
		b = AddLoRA(b, mem, layout, "ffn_up_shexp", mem.FFNIn, mem.FFNUp, rows)
		b = b.SwiGLU(mem.FFNGate, mem.FFNUp, mem.FFNActOut, rows*cfg.SharedInter)
		if rows > 1 {
			b = b.QuantizedGEMM(mem.FFNActOut, getOff(layout.WdownOffset), mem.FFNDownOut, rows, cfg.SharedInter, H, qd)
		} else {
			b = b.QuantizedGEMV(mem.FFNActOut, getOff(layout.WdownOffset), mem.FFNDownOut, cfg.SharedInter, H, qd)
		}
		b = AddLoRA(b, mem, layout, "ffn_down_shexp", mem.FFNActOut, mem.FFNDownOut, rows)
	}
	return b.MoECombine(mem.MoEY, mem.FFNDownOut, mem.HiddenIn, mem.HiddenIn, mem.MoEScratch, rows, H, cfg.TopK, hasShared)
}
