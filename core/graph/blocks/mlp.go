package blocks

import (
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// TODO: add comment
func CanFuseMLPDownResidual(layout gkvcache.TransformerWeightsLayout, pinned *FFNPinnedSplit, batchSize int, fallbackQuant gprogram.VMQuantType) bool {
	quantDown := ToVMQuant(layout.WdownQuant, fallbackQuant)
	return batchSize <= 1 && !layout.HasLoRA("ffn_down") &&
		layout.PostFFWRMSNormOffset < 0 &&
		(pinned == nil || pinned.DownRows <= 0) &&
		quantDown == gprogram.QUANT_Q_4_K
}

// TODO: add comment
func BuildMLPBlock(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	hiddenDim, interDim int,
	rmsNormEPS float32,
	normType uint32,
	fallbackQuant gprogram.VMQuantType,
	isSwiGLU bool,
	batchSize int,
	pinned *FFNPinnedSplit,
	fuseDownResidual bool,
	rotation ...*ActivationRotation,
) *gprogram.ProgramBuilder {
	var rot *ActivationRotation
	if len(rotation) > 0 {
		rot = rotation[0]
	}
	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}

	wGate := getOff(layout.WgateOffset)
	wUp := getOff(layout.WupOffset)
	wDown := getOff(layout.WdownOffset)

	quantGate := ToVMQuant(layout.WgateQuant, fallbackQuant)
	quantUp := ToVMQuant(layout.WupQuant, fallbackQuant)
	quantDown := ToVMQuant(layout.WdownQuant, fallbackQuant)

	ffnIn := mem.FFNIn
	if layout.FFNRMSNormOffset >= 0 {
		b = b.RMSNormBatched(mem.HiddenIn, getOff(layout.FFNRMSNormOffset), mem.FFNIn, hiddenDim, rmsNormEPS, normType, batchSize)
	} else {
		ffnIn = mem.HiddenIn
	}
	if rot != nil && ffnIn == mem.FFNIn {
		b = rot.Forward(b, mem.FFNIn, batchSize, hiddenDim)
	}

	if batchSize > 1 {
		b = b.
			QuantizedGEMM(ffnIn, wGate, mem.FFNGate, batchSize, hiddenDim, interDim, quantGate).
			QuantizedGEMM(ffnIn, wUp, mem.FFNUp, batchSize, hiddenDim, interDim, quantUp)
	} else if pinned != nil && (pinned.GateRows > 0 || pinned.UpRows > 0) {
		b = b.
			QuantizedGEMVPinnedSplit(ffnIn, wGate, mem.FFNGate, pinned.GateOff, hiddenDim, interDim, pinned.GateRows, quantGate).
			QuantizedGEMVPinnedSplit(ffnIn, wUp, mem.FFNUp, pinned.UpOff, hiddenDim, interDim, pinned.UpRows, quantUp)
	} else {
		b = b.
			QuantizedGEMV(ffnIn, wGate, mem.FFNGate, hiddenDim, interDim, quantGate).
			QuantizedGEMV(ffnIn, wUp, mem.FFNUp, hiddenDim, interDim, quantUp)
	}

	b = AddLoRA(b, mem, layout, "ffn_gate", ffnIn, mem.FFNGate, batchSize)
	b = AddLoRA(b, mem, layout, "ffn_up", ffnIn, mem.FFNUp, batchSize)

	effectiveBatch := batchSize
	if effectiveBatch <= 0 {
		effectiveBatch = 1
	}

	if isSwiGLU {
		b = b.SwiGLU(mem.FFNGate, mem.FFNUp, mem.FFNActOut, effectiveBatch*interDim)
	} else {
		b = b.GeGLU(mem.FFNGate, mem.FFNUp, mem.FFNActOut, effectiveBatch*interDim)
	}

	if rot != nil {
		b = rot.Forward(b, mem.FFNActOut, effectiveBatch, interDim)
	}

	if rot == nil && fuseDownResidual && CanFuseMLPDownResidual(layout, pinned, batchSize, fallbackQuant) {
		b = b.Q4KGEMVWithResidualAdd(mem.FFNActOut, wDown, mem.HiddenIn, mem.HiddenIn, interDim, hiddenDim)
		return b
	}

	if batchSize > 1 {
		b = b.QuantizedGEMM(mem.FFNActOut, wDown, mem.FFNDownOut, batchSize, interDim, hiddenDim, quantDown)
	} else if pinned != nil && pinned.DownRows > 0 {
		b = b.QuantizedGEMVPinnedSplit(mem.FFNActOut, wDown, mem.FFNDownOut, pinned.DownOff, interDim, hiddenDim, pinned.DownRows, quantDown)
	} else {
		b = b.QuantizedGEMV(mem.FFNActOut, wDown, mem.FFNDownOut, interDim, hiddenDim, quantDown)
	}
	b = AddLoRA(b, mem, layout, "ffn_down", mem.FFNActOut, mem.FFNDownOut, batchSize)

	if layout.PostFFWRMSNormOffset >= 0 {
		postFFWNorm := getOff(layout.PostFFWRMSNormOffset)
		b = b.RMSNormBatched(mem.FFNDownOut, postFFWNorm, mem.FFNDownOut, hiddenDim, rmsNormEPS, normType, batchSize)
	}

	return b
}
