package graphs

import (
	"testing"

	"github.com/stretchr/testify/require"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// llamaTestLayouts builds n LLaMA-style layer layouts (no QK-norm, no PLE).
func llamaTestLayouts(n, headDim int) []gkvcache.TransformerWeightsLayout {
	layouts := make([]gkvcache.TransformerWeightsLayout, n)
	for l := range layouts {
		base := int64(l * 100000)
		layouts[l] = gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset: base,
			WqOffset:           base + 100,
			WkOffset:           base + 200,
			WvOffset:           base + 300,
			WoOffset:           base + 400,
			FFNRMSNormOffset:   base + 500,
			WgateOffset:        base + 600,
			WupOffset:          base + 700,
			WdownOffset:        base + 800,
			InpGateOffset:      -1,
			ProjOffset:         -1,
			RefKVLayer:         -1,
			WqBiasOffset:       -1,
			WkBiasOffset:       -1,
			WvBiasOffset:       -1,
			WqNormOffset:       -1,
			WkNormOffset:       -1,
			RMSNormEPS:         1e-5,
			RoPETheta:          10000.0,
			HeadDim:            headDim,
		}
	}
	return layouts
}

// gemma4SWA is the sliding-window flag of n Gemma-4 layers where every
// period-th layer attends globally: period 6 on E4B and the MoE, 5 on E2B.
func gemma4SWA(n, period int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = (i+1)%period != 0
	}
	return out
}

// gemma4ALayouts builds six Gemma-4-A style layer layouts, the last global.
func gemma4ALayouts() []gkvcache.TransformerWeightsLayout {
	out := make([]gkvcache.TransformerWeightsLayout, 6)
	swa := gemma4SWA(6, 6)
	for i := range out {
		out[i] = gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset:    0,
			WqOffset:              100,
			WkOffset:              200,
			WvOffset:              300,
			WoOffset:              400,
			PostAttnRMSNormOffset: 500,
			FFNRMSNormOffset:      600,
			WgateOffset:           700,
			WupOffset:             800,
			WdownOffset:           900,
			PostFFWRMSNormOffset:  1000,
			WqNormOffset:          1400,
			WkNormOffset:          1500,
			InpGateOffset:         -1,
			ProjOffset:            -1,
			RefKVLayer:            -1,
			HeadDim:               16,
			NumHeads:              4,
			NumKVHeads:            2,
			IntermediateDim:       128,
			RMSNormEPS:            1e-6,
			IsSWA:                 swa[i],
		}
	}
	return out
}

// gemma4ELayouts builds n Gemma-4-E style layer layouts with PLE weights,
// every sixth layer global as on E4B.
func gemma4ELayouts(n int) []gkvcache.TransformerWeightsLayout {
	layouts := make([]gkvcache.TransformerWeightsLayout, n)
	swa := gemma4SWA(n, 6)
	for i := range layouts {
		layouts[i] = gkvcache.TransformerWeightsLayout{
			InputRMSNormOffset:    0,
			WqOffset:              100,
			WkOffset:              200,
			WvOffset:              300,
			WoOffset:              400,
			PostAttnRMSNormOffset: 500,
			FFNRMSNormOffset:      600,
			WgateOffset:           700,
			WupOffset:             800,
			WdownOffset:           900,
			PostFFWRMSNormOffset:  1000,
			PostLayerNormOffset:   1100,
			InpGateOffset:         1200,
			ProjOffset:            1300,
			WqNormOffset:          1400,
			WkNormOffset:          1500,
			RefKVLayer:            -1,
			HeadDim:               16,
			NumHeads:              4,
			NumKVHeads:            2,
			IntermediateDim:       128,
			IsSWA:                 swa[i],
		}
	}
	return layouts
}

// gemma4EMem is a fixed activation plan with distinct offsets for Gemma-4-E tests.
func gemma4EMem() gengine.ActivationMemoryPlan {
	return gengine.ActivationMemoryPlan{
		HiddenIn:     0,
		NormIn:       1024,
		ActQ:         2048,
		ActK:         3072,
		ActV:         4096,
		AttnOut:      5120,
		FFNIn:        6144,
		FFNGate:      7168,
		FFNUp:        8192,
		FFNActOut:    9216,
		FFNDownOut:   10240,
		PostAttnNorm: 11264,
		HiddenOut:    12288,
		AttnScores:   13312,
	}
}

// hybridLayers marks every fourth layer as full attention, the rest linear.
func hybridLayers(n int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = i%4 != 3
	}
	return out
}

// testPinned pins the leading rows of layer 1's FFN matrices.
var testPinned = map[int]blocks.FFNPinnedSplit{1: {GateOff: 0, GateRows: 8, UpOff: 64, UpRows: 8, DownOff: 128, DownRows: 8}}

// pinnedSplitOps counts the pinned-split GEMVs of each layer program; other ops
// use the same flag bit for their own purposes.
func pinnedSplitOps(layered gengine.LayeredPrograms) []int {
	n := make([]int, len(layered.Layers))
	for i, p := range layered.Layers {
		for _, op := range p.Ops() {
			gemv := op.OpCode == uint32(gprogram.OP_DENSE_GEMV) || op.OpCode == uint32(gprogram.OP_Q_4_KGEMV) || op.OpCode == uint32(gprogram.OP_Q_6_KGEMV)
			if gemv && op.Flags&gprogram.GEMV_PINNED_SPLIT_BIT != 0 {
				n[i]++
			}
		}
	}
	return n
}

// emitStack appends the whole pass of s to a new program.
func emitStack(t *testing.T, s Stack) *gprogram.ProgramBuilder {
	t.Helper()
	b, err := s.Emit(gprogram.NewProgramBuilder())
	require.NoError(t, err)
	return b
}

// emitter appends ops to a program, as the builders of this package do.
type emitter = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder

// emittedOps are the ops that emit appends to an empty program.
func emittedOps(t *testing.T, emit emitter) []gprogram.VMMicroOp {
	t.Helper()
	prog, err := emit(gprogram.NewProgramBuilder()).Build()
	require.NoError(t, err)
	return prog.Ops()
}
