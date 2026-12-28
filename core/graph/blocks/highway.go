package blocks

import (
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func BuildHighwayPLE(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	hiddenDim, pleDim int,
	layerIdx int,
	rmsNormEPS float32,
	normType uint32,
	fallbackQuant gprogram.VMQuantType,
	batchSize int,
) *gprogram.ProgramBuilder {
	if layout.InpGateOffset < 0 || layout.ProjOffset < 0 {
		return b
	}
	if pleDim <= 0 {
		return b
	}

	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}

	wInpGate := getOff(layout.InpGateOffset)
	quantInpGate := ToVMQuant(layout.InpGateQuant, fallbackQuant)
	wProj := getOff(layout.ProjOffset)
	quantProj := ToVMQuant(layout.ProjQuant, fallbackQuant)

	if batchSize > 1 {
		b = b.
			QuantizedGEMM(mem.HiddenIn, wInpGate, mem.PLEGate, batchSize, hiddenDim, pleDim, quantInpGate).
			GELU(mem.PLEGate, mem.PLEGate, batchSize*pleDim)
	} else {
		b = b.
			QuantizedGEMV(mem.HiddenIn, wInpGate, mem.PLEGate, hiddenDim, pleDim, quantInpGate).
			GELU(mem.PLEGate, mem.PLEGate, pleDim)
	}

	if pleDim > 0 {
		pleOffset := mem.PLEScratch + intconv.To[uint64](layerIdx*batchSize*pleDim)
		b = b.ElementwiseMul(mem.PLEGate, pleOffset, mem.PLEGate, batchSize*pleDim)
	}

	if batchSize > 1 {
		b = b.QuantizedGEMM(mem.PLEGate, wProj, mem.FFNIn, batchSize, pleDim, hiddenDim, quantProj)
	} else {
		b = b.QuantizedGEMV(mem.PLEGate, wProj, mem.FFNIn, pleDim, hiddenDim, quantProj)
	}

	if layout.PostNormOffset >= 0 {
		postNorm := getOff(layout.PostNormOffset)
		b = b.RMSNormBatched(mem.FFNIn, postNorm, mem.FFNIn, hiddenDim, rmsNormEPS, normType, batchSize)
	}

	b = b.ResidualAdd(mem.HiddenIn, mem.FFNIn, mem.HiddenIn, batchSize*hiddenDim, 1.0)

	return b
}
