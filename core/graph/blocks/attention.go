package blocks

import (
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// TODO: add comment
func ToVMQuant(q backend.QuantType, fallback gprogram.VMQuantType) gprogram.VMQuantType {
	switch q {
	case backend.QUANT_BF_16:
		return gprogram.QUANT_BF_16
	case backend.QUANT_Q_6_K:
		return gprogram.QUANT_Q_6_K
	case backend.QUANT_Q_4_K:
		return gprogram.QUANT_Q_4_K
	case backend.QUANT_Q_8_0:
		return gprogram.QUANT_Q_8_0
	case backend.QUANT_FP_16:
		return gprogram.QUANT_FP_16
	case backend.QUANT_FP_32:
		return gprogram.QUANT_FP_32
	case backend.QUANT_Q_5_K:
		return gprogram.QUANT_Q_5_K
	case backend.QUANT_Q_4_0:
		return gprogram.QUANT_Q_4_0
	case backend.QUANT_Q_4_1:
		return gprogram.QUANT_Q_4_1
	case backend.QUANT_PQ_2_0:
		return gprogram.QUANT_PQ_2_0
	default:
		return fallback
	}
}

// TODO: add comment
// vNormOffset is the V activation the QKVNorm op normalises, or 0 (leave V untouched) when the architecture has
// per-head Q/K norm only.
func vNormOffset(mem gengine.ActivationMemoryPlan) uint64 {
	if noVNorm {
		return 0
	}
	return mem.ActV
}

// TODO: add comment
func ropeMode() gprogram.RoPEMode {
	if ropeInterleaved {
		return gprogram.RO_PE_INTERLEAVED
	}
	return gprogram.RO_PE_NEO_X
}

func BuildAttentionBlock(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	layout gkvcache.TransformerWeightsLayout,
	layerBase uint64,
	nHeads, nKVHeads, headDim, hiddenDim int,
	rotaryDim int,
	thetaBase float32,
	qkScale, attnSoftcap float32,
	kCacheOffset, vCacheOffset uint64,
	windowSize int,
	ringSlots int, // positions per head of this layer's KV region when it is a ring (0 = linear); see kvlayout.Layout.RingOf
	rmsNormEPS float32,
	normType uint32,
	fallbackQuant gprogram.VMQuantType,
	isSharedKV bool,
	batchSize int,
	scaleVal float32,
) *gprogram.ProgramBuilder {
	getOff := func(off int64) uint64 {
		if off < 0 {
			return 0
		}
		return layerBase + uint64(off)
	}

	wInputNorm := getOff(layout.InputRMSNormOffset)
	wQ := getOff(layout.WqOffset)
	wK := getOff(layout.WkOffset)
	wV := getOff(layout.WvOffset)
	wWo := getOff(layout.WoOffset)
	wQNorm := getOff(layout.WqNormOffset)
	wKNorm := getOff(layout.WkNormOffset)
	postNorm := getOff(layout.PostAttnRMSNormOffset)

	quantQ := ToVMQuant(layout.WqQuant, fallbackQuant)
	quantK := ToVMQuant(layout.WkQuant, fallbackQuant)
	quantV := ToVMQuant(layout.WvQuant, fallbackQuant)
	quantWo := ToVMQuant(layout.WoQuant, fallbackQuant)

	b = b.RMSNormBatched(mem.HiddenIn, wInputNorm, mem.NormIn, hiddenDim, rmsNormEPS, normType, batchSize)

	biasRows := 1
	if batchSize > 1 {
		biasRows = batchSize
	}
	addBias := func(k *gprogram.ProgramBuilder, biasOffset int64, act uint64, cols int) *gprogram.ProgramBuilder {
		if !hasQKVBias || biasOffset < 0 {
			return k
		}
		return k.AddBias(act, layerBase+uint64(biasOffset), act, biasRows, cols)
	}

	if batchSize > 1 {
		b = b.QuantizedGEMM(mem.NormIn, wQ, mem.ActQ, batchSize, hiddenDim, nHeads*headDim, quantQ)
	} else {
		b = b.QuantizedGEMV(mem.NormIn, wQ, mem.ActQ, hiddenDim, nHeads*headDim, quantQ)
	}
	b = addBias(b, layout.WqBiasOffset, mem.ActQ, nHeads*headDim)
	b = AddLoRA(b, mem, layout, "attn_q", mem.NormIn, mem.ActQ, batchSize)

	if !isSharedKV {
		if batchSize > 1 {
			b = b.
				QuantizedGEMM(mem.NormIn, wK, mem.ActK, batchSize, hiddenDim, nKVHeads*headDim, quantK).
				QuantizedGEMM(mem.NormIn, wV, mem.ActV, batchSize, hiddenDim, nKVHeads*headDim, quantV)
		} else {
			b = b.
				QuantizedGEMV(mem.NormIn, wK, mem.ActK, hiddenDim, nKVHeads*headDim, quantK).
				QuantizedGEMV(mem.NormIn, wV, mem.ActV, hiddenDim, nKVHeads*headDim, quantV)
		}
		b = addBias(b, layout.WkBiasOffset, mem.ActK, nKVHeads*headDim)
		b = addBias(b, layout.WvBiasOffset, mem.ActV, nKVHeads*headDim)
		b = AddLoRA(b, mem, layout, "attn_k", mem.NormIn, mem.ActK, batchSize)
		b = AddLoRA(b, mem, layout, "attn_v", mem.NormIn, mem.ActV, batchSize)

		effectiveBatch := batchSize
		if effectiveBatch <= 0 {
			effectiveBatch = 1
		}

		fuseKV := batchSize <= 1 && !forceNonFusedKVWrite && !noQKNorm && !useMRoPE && !noRoPE && !noVNorm
		// The store ops take the ring length where they take a window: they only
		// need it to place a position, the attention span is the read side's.
		circular := ringSlots > 0
		storeWindow := windowSize
		if circular {
			storeWindow = ringSlots
		}
		if fuseKV {
			b = b.
				QKVNormWithVCacheFusion(mem.ActQ, mem.ActK, mem.ActV, wQNorm, wKNorm, effectiveBatch*nHeads, effectiveBatch*nKVHeads, headDim, rmsNormEPS, 0x100|1, vCacheOffset, storeWindow, circular).
				RoPEAdvanced(mem.ActQ, mem.ActK, nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
					Mode: gprogram.RO_PE_NEO_X, RotaryDim: rotaryDim, ThetaBase: thetaBase,
					FuseKCache: true, KCacheOffset: kCacheOffset, WindowSize: storeWindow, Circular: circular,
				})
		} else {
			if !noQKNorm {
				b = b.QKVNorm(mem.ActQ, mem.ActK, vNormOffset(mem), wQNorm, wKNorm, effectiveBatch*nHeads, effectiveBatch*nKVHeads, headDim, rmsNormEPS, 0x100|1)
			}
			if noRoPE {
				// no positional encoding on this layer: Q/K go to the cache and attention as projected (+ norm)
			} else if useMRoPE {
				b = b.MRoPE(mem.ActQ, mem.ActK, nHeads, nKVHeads, headDim, effectiveBatch, mropeSections, thetaBase, ropeMode())
			} else {
				b = b.RoPEAdvanced(mem.ActQ, mem.ActK, nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
					Mode: ropeMode(), RotaryDim: rotaryDim, ThetaBase: thetaBase, BatchedDecode: true,
				})
			}
			if !hasSink && attnSoftcap <= 0 {
				b = centerKeysForQuantizedKV(b, mem.ActK, layerBase, layout.WkBiasOffset, effectiveBatch, nKVHeads*headDim)
			}
			b = RotateForQuantizedKV(b, mem.ActQ, effectiveBatch, nHeads, headDim)
			b = RotateForQuantizedKV(b, mem.ActK, effectiveBatch, nKVHeads, headDim)
			b = RotateForQuantizedKV(b, mem.ActV, effectiveBatch, nKVHeads, headDim)
			b = b.KVStoreBatchedDecode(mem.ActK, mem.ActV, kCacheOffset, vCacheOffset, nKVHeads, headDim, storeWindow, circular)
		}
	} else {
		effectiveBatch := batchSize
		if effectiveBatch <= 0 {
			effectiveBatch = 1
		}
		if !noQKNorm {
			b = b.QKNorm(mem.ActQ, 0, wQNorm, 0, effectiveBatch*nHeads, 0, headDim, rmsNormEPS, 0x100|1)
		}
		// A shared-KV layer still rotates its queries, and in a batch each row has its own
		// position: without the batched flag the kernel gives row r the position state[0]+r,
		// state[0] being the largest in the batch, so every shorter row was rotated wrongly.
		b = b.RoPEAdvanced(mem.ActQ, 0, nHeads, 0, headDim, gprogram.RoPEConfig{Mode: ropeMode(), RotaryDim: rotaryDim, ThetaBase: thetaBase, BatchedDecode: true})
		b = RotateForQuantizedKV(b, mem.ActQ, effectiveBatch, nHeads, headDim)
	}

	bN := batchSize
	if bN < 1 {
		bN = 1
	}
	if hasSink {
		b = b.FlashAttentionBatchedDecodeSplitRingSink(mem.ActQ, kCacheOffset, vCacheOffset, mem.AttnOut, mem.AttnScores, bN, nHeads, nKVHeads, headDim, qkScale, attnSoftcap, windowSize, ringSlots, sinkWeightOffset)
	} else {
		b = b.FlashAttentionBatchedDecodeSplitRing(mem.ActQ, kCacheOffset, vCacheOffset, mem.AttnOut, mem.AttnScores, bN, nHeads, nKVHeads, headDim, qkScale, attnSoftcap, windowSize, ringSlots)
	}

	b = AttnMassTap(b, mem.ActQ, kCacheOffset, bN, nHeads, nKVHeads, headDim, qkScale, attnSoftcap, windowSize, ringSlots, isSharedKV, hasSink, sinkWeightOffset)
	b = RotateForQuantizedKV(b, mem.AttnOut, bN, nHeads, headDim)

	if batchSize > 1 {
		b = b.QuantizedGEMM(mem.AttnOut, wWo, mem.FFNDownOut, batchSize, nHeads*headDim, hiddenDim, quantWo)
	} else {
		b = b.QuantizedGEMV(mem.AttnOut, wWo, mem.FFNDownOut, nHeads*headDim, hiddenDim, quantWo)
	}
	b = AddLoRA(b, mem, layout, "attn_output", mem.AttnOut, mem.FFNDownOut, batchSize)

	if noPostAttnNorm {
		eb := batchSize
		if eb <= 0 {
			eb = 1
		}
		b = b.ResidualAdd(mem.HiddenIn, mem.FFNDownOut, mem.HiddenIn, eb*hiddenDim, 1.0)
	} else {
		b = b.RMSNormBatchedWithResidualAdd(mem.FFNDownOut, postNorm, mem.HiddenIn, mem.HiddenIn, hiddenDim, rmsNormEPS, normType, batchSize)
	}

	return b
}
