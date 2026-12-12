package blocks

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBuildMLPBlock(t *testing.T) {
	b := gprogram.NewProgramBuilder()
	mem := gengine.ActivationMemoryPlan{
		HiddenIn:   100,
		FFNIn:      200,
		FFNGate:    300,
		FFNUp:      400,
		FFNActOut:  500,
		FFNDownOut: 600,
	}
	layout := gkvcache.TransformerWeightsLayout{
		FFNRMSNormOffset:     10,
		WgateOffset:          20,
		WupOffset:            30,
		WdownOffset:          40,
		PostFFWRMSNormOffset: 50,
		WgateQuant:           backend.QUANT_Q_4_K,
		WupQuant:             backend.QUANT_Q_4_K,
		WdownQuant:           backend.QUANT_Q_4_K,
	}

	b = BuildMLPBlock(
		b, mem, layout, 0,
		2048, 8192,
		1e-6, 0,
		gprogram.QUANT_Q_4_K,
		false,
		1,
		nil,
		false,
	)

	ops := b.Bytecode()
	require.NotEmpty(t, ops)

	expectedOpcodes := []gprogram.VMOpCode{
		gprogram.OP_RMS_NORM,
		gprogram.OP_Q_4_KGEMV,
		gprogram.OP_Q_4_KGEMV,
		gprogram.OP_GE_GLU,
		gprogram.OP_Q_4_KGEMV,
		gprogram.OP_RMS_NORM,
	}

	require.Equal(t, len(expectedOpcodes), len(ops))
	for i, exp := range expectedOpcodes {
		assert.Equal(t, uint32(exp), ops[i].OpCode, "Opcode mismatch at index %d", i)
	}

	t.Run("batched GEMM path", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		b = BuildMLPBlock(b, mem, layout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, false, 4, nil, false)
		ops := b.Bytecode()
		expected := []gprogram.VMOpCode{
			gprogram.OP_RMS_NORM,
			gprogram.OP_Q_4_KGEMM, gprogram.OP_Q_4_KGEMM,
			gprogram.OP_GE_GLU,
			gprogram.OP_Q_4_KGEMM,
			gprogram.OP_RMS_NORM,
		}
		require.Equal(t, len(expected), len(ops))
		for i, exp := range expected {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "opcode %d", i)
		}
	})

	t.Run("SwiGLU instead of GeGLU", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		b = BuildMLPBlock(b, mem, layout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, true, 1, nil, false)
		ops := b.Bytecode()
		require.Len(t, ops, 6)
		assert.Equal(t, uint32(gprogram.OP_SWI_GLU), ops[3].OpCode)
	})

	t.Run("pinned-split FFN GEMVs route through the pinned-row store", func(t *testing.T) {
		b := gprogram.NewProgramBuilder()
		pinned := &FFNPinnedSplit{GateOff: 1, GateRows: 8, UpOff: 2, UpRows: 8, DownOff: 3, DownRows: 8}
		b = BuildMLPBlock(b, mem, layout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, false, 1, pinned, false)
		ops := b.Bytecode()
		expected := []gprogram.VMOpCode{
			gprogram.OP_RMS_NORM,
			gprogram.OP_Q_4_KGEMV, gprogram.OP_Q_4_KGEMV,
			gprogram.OP_GE_GLU,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_RMS_NORM,
		}
		require.Equal(t, len(expected), len(ops))
		for i, exp := range expected {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "opcode %d", i)
		}
		assert.Equal(t, uint64(pinned.GateOff), ops[1].AuxOffset, "gate hot weight offset")
		assert.Equal(t, int32(pinned.GateRows), ops[1].DimK, "gate pinned row count")
		assert.Equal(t, uint64(pinned.UpOff), ops[2].AuxOffset, "up hot weight offset")
		assert.Equal(t, uint64(pinned.DownOff), ops[4].AuxOffset, "down hot weight offset")
	})

	t.Run("no FFN pre-norm when the architecture has none (qwen35-shaped)", func(t *testing.T) {
		noNormLayout := layout
		noNormLayout.FFNRMSNormOffset = -1
		b := gprogram.NewProgramBuilder()
		b = BuildMLPBlock(b, mem, noNormLayout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, false, 1, nil, false)
		ops := b.Bytecode()
		expected := []gprogram.VMOpCode{
			gprogram.OP_Q_4_KGEMV, gprogram.OP_Q_4_KGEMV,
			gprogram.OP_GE_GLU,
			gprogram.OP_Q_4_KGEMV,
			gprogram.OP_RMS_NORM,
		}
		require.Equal(t, len(expected), len(ops))
		for i, exp := range expected {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "opcode %d", i)
		}
	})

	t.Run("down-projection/residual fusion when CanFuseMLPDownResidual agrees", func(t *testing.T) {
		fusableLayout := layout
		fusableLayout.PostFFWRMSNormOffset = -1
		require.True(t, CanFuseMLPDownResidual(fusableLayout, nil, 1, gprogram.QUANT_Q_4_K))

		b := gprogram.NewProgramBuilder()
		b = BuildMLPBlock(b, mem, fusableLayout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, false, 1, nil, true)
		ops := b.Bytecode()
		expected := []gprogram.VMOpCode{
			gprogram.OP_RMS_NORM,
			gprogram.OP_Q_4_KGEMV, gprogram.OP_Q_4_KGEMV,
			gprogram.OP_GE_GLU,
			gprogram.OP_Q_4_KGEMV,
		}
		require.Equal(t, len(expected), len(ops))
		for i, exp := range expected {
			assert.Equal(t, uint32(exp), ops[i].OpCode, "opcode %d", i)
		}
		fused := ops[len(ops)-1]
		assert.Equal(t, mem.HiddenIn, fused.OutOffset, "fused down-projection writes straight to HiddenIn")
		assert.Equal(t, mem.HiddenIn, fused.IndexOffset, "fused residual read is HiddenIn (in-place accumulate)")
	})

	t.Run("fusion requested but CanFuseMLPDownResidual disagrees falls back", func(t *testing.T) {
		require.False(t, CanFuseMLPDownResidual(layout, nil, 1, gprogram.QUANT_Q_4_K))
		b := gprogram.NewProgramBuilder()
		b = BuildMLPBlock(b, mem, layout, 0, 2048, 8192, 1e-6, 0,
			gprogram.QUANT_Q_4_K, false, 1, nil, true)
		ops := b.Bytecode()
		require.Len(t, ops, 6)
		assert.Equal(t, uint32(gprogram.OP_Q_4_KGEMV), ops[4].OpCode, "down projection stays a plain GEMV")
		assert.Equal(t, uint32(gprogram.OP_RMS_NORM), ops[5].OpCode, "post-FFW norm still runs separately")
	})
}

func TestCanFuseMLPDownResidual(t *testing.T) {
	base := gkvcache.TransformerWeightsLayout{WdownQuant: backend.QUANT_Q_4_K, PostFFWRMSNormOffset: -1}

	t.Run("fusable: batch 1, no post norm, no pinned down rows, Q4_K", func(t *testing.T) {
		assert.True(t, CanFuseMLPDownResidual(base, nil, 1, gprogram.QUANT_Q_4_K))
		assert.True(t, CanFuseMLPDownResidual(base, &FFNPinnedSplit{DownRows: 0}, 1, gprogram.QUANT_Q_4_K))
	})

	t.Run("batch size above one disables fusion", func(t *testing.T) {
		assert.False(t, CanFuseMLPDownResidual(base, nil, 2, gprogram.QUANT_Q_4_K))
	})

	t.Run("batch size zero counts as non-batched", func(t *testing.T) {
		assert.True(t, CanFuseMLPDownResidual(base, nil, 0, gprogram.QUANT_Q_4_K))
	})

	t.Run("post-FFW norm disables fusion", func(t *testing.T) {
		l := base
		l.PostFFWRMSNormOffset = 0
		assert.False(t, CanFuseMLPDownResidual(l, nil, 1, gprogram.QUANT_Q_4_K))
	})

	t.Run("pinned-split down rows disable fusion", func(t *testing.T) {
		assert.False(t, CanFuseMLPDownResidual(base, &FFNPinnedSplit{DownRows: 4}, 1, gprogram.QUANT_Q_4_K))
	})

	t.Run("non Q4_K down quant disables fusion", func(t *testing.T) {
		l := base
		l.WdownQuant = backend.QUANT_Q_8_0
		assert.False(t, CanFuseMLPDownResidual(l, nil, 1, gprogram.QUANT_Q_4_K))
	})
}
