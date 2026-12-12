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

func TestBuildHighwayPLE(t *testing.T) {
	mem := gengine.ActivationMemoryPlan{
		HiddenIn:   100,
		PLEGate:    200,
		FFNIn:      300,
		FFNDownOut: 400,
		PLEScratch: 5000,
	}
	newLayout := func() gkvcache.TransformerWeightsLayout {
		return gkvcache.TransformerWeightsLayout{
			InpGateOffset:  10,
			ProjOffset:     20,
			PostNormOffset: 30,
			InpGateQuant:   backend.QUANT_Q_4_K,
			ProjQuant:      backend.QUANT_Q_4_K,
		}
	}
	opcodes := func(ops []gprogram.VMMicroOp) []uint32 {
		out := make([]uint32, len(ops))
		for i, op := range ops {
			out[i] = op.OpCode
		}
		return out
	}

	t.Run("batch 1 emits GEMV path with offsets and dims", func(t *testing.T) {
		ops := BuildHighwayPLE(gprogram.NewProgramBuilder(), mem, newLayout(), 1000,
			2048, 256, 3, 1e-6, 0, gprogram.QUANT_Q_4_K, 1).Bytecode()
		require.Len(t, ops, 6)
		assert.Equal(t, []uint32{
			uint32(gprogram.OP_Q_4_KGEMV), uint32(gprogram.OP_GELU), uint32(gprogram.OP_ELEMENTWISE_MUL),
			uint32(gprogram.OP_Q_4_KGEMV), uint32(gprogram.OP_RMS_NORM), uint32(gprogram.OP_ADD_RESIDUAL),
		}, opcodes(ops))

		assert.Equal(t, mem.HiddenIn, ops[0].InAOffset)
		assert.Equal(t, uint64(1010), ops[0].InBOffset)
		assert.Equal(t, mem.PLEGate, ops[0].OutOffset)
		assert.Equal(t, int32(2048), ops[0].DimM)
		assert.Equal(t, int32(256), ops[0].DimN)

		assert.Equal(t, mem.PLEGate, ops[1].InAOffset)
		assert.Equal(t, mem.PLEGate, ops[1].OutOffset)
		assert.Equal(t, int32(256), ops[1].DimM)

		assert.Equal(t, mem.PLEGate, ops[2].InAOffset)
		assert.Equal(t, mem.PLEScratch+uint64(3*256), ops[2].InBOffset)
		assert.Equal(t, mem.PLEGate, ops[2].OutOffset)
		assert.Equal(t, int32(256), ops[2].DimM)

		assert.Equal(t, mem.PLEGate, ops[3].InAOffset)
		assert.Equal(t, uint64(1020), ops[3].InBOffset)
		assert.Equal(t, mem.FFNIn, ops[3].OutOffset)
		assert.Equal(t, int32(256), ops[3].DimM)
		assert.Equal(t, int32(2048), ops[3].DimN)

		assert.Equal(t, mem.FFNIn, ops[4].InAOffset)
		assert.Equal(t, uint64(1030), ops[4].InBOffset)
		assert.Equal(t, mem.FFNIn, ops[4].OutOffset)
		assert.Equal(t, int32(2048), ops[4].DimM)
		assert.Equal(t, int32(1), ops[4].DimK)

		assert.Equal(t, mem.HiddenIn, ops[5].InAOffset)
		assert.Equal(t, mem.FFNIn, ops[5].InBOffset)
		assert.Equal(t, mem.HiddenIn, ops[5].OutOffset)
		assert.Equal(t, int32(2048), ops[5].DimM)
	})

	t.Run("negative InpGateOffset returns builder unchanged", func(t *testing.T) {
		l := newLayout()
		l.InpGateOffset = -1
		b := gprogram.NewProgramBuilder()
		got := BuildHighwayPLE(b, mem, l, 0, 2048, 256, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, 1)
		assert.Same(t, b, got)
		assert.Empty(t, got.Bytecode())
	})

	t.Run("negative ProjOffset returns builder unchanged", func(t *testing.T) {
		l := newLayout()
		l.ProjOffset = -1
		got := BuildHighwayPLE(gprogram.NewProgramBuilder(), mem, l, 0, 2048, 256, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, 1)
		assert.Empty(t, got.Bytecode())
	})

	t.Run("zero pleDim returns builder unchanged", func(t *testing.T) {
		got := BuildHighwayPLE(gprogram.NewProgramBuilder(), mem, newLayout(), 0, 2048, 0, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, 1)
		assert.Empty(t, got.Bytecode())
	})

	t.Run("batch above 1 uses GEMM and scales dims by batch", func(t *testing.T) {
		ops := BuildHighwayPLE(gprogram.NewProgramBuilder(), mem, newLayout(), 1000,
			2048, 256, 2, 1e-6, 0, gprogram.QUANT_Q_4_K, 4).Bytecode()
		require.Len(t, ops, 6)
		assert.Equal(t, []uint32{
			uint32(gprogram.OP_Q_4_KGEMM), uint32(gprogram.OP_GELU), uint32(gprogram.OP_ELEMENTWISE_MUL),
			uint32(gprogram.OP_Q_4_KGEMM), uint32(gprogram.OP_RMS_NORM), uint32(gprogram.OP_ADD_RESIDUAL),
		}, opcodes(ops))

		assert.Equal(t, int32(4), ops[0].DimK)
		assert.Equal(t, int32(2048), ops[0].DimM)
		assert.Equal(t, int32(256), ops[0].DimN)
		assert.Equal(t, int32(4*256), ops[1].DimM)
		assert.Equal(t, int32(4*256), ops[2].DimM)
		assert.Equal(t, mem.PLEScratch+uint64(2*4*256), ops[2].InBOffset)
		assert.Equal(t, int32(4), ops[3].DimK)
		assert.Equal(t, int32(256), ops[3].DimM)
		assert.Equal(t, int32(2048), ops[3].DimN)
		assert.Equal(t, int32(4), ops[4].DimK)
		assert.Equal(t, int32(4*2048), ops[5].DimM)
	})

	t.Run("negative PostNormOffset omits RMS norm", func(t *testing.T) {
		l := newLayout()
		l.PostNormOffset = -1
		ops := BuildHighwayPLE(gprogram.NewProgramBuilder(), mem, l, 0, 2048, 256, 0, 1e-6, 0, gprogram.QUANT_Q_4_K, 1).Bytecode()
		require.Len(t, ops, 5)
		for _, op := range ops {
			assert.NotEqual(t, uint32(gprogram.OP_RMS_NORM), op.OpCode)
		}
		assert.Equal(t, uint32(gprogram.OP_ADD_RESIDUAL), ops[4].OpCode)
	})
}
