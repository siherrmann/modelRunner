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

func TestBuildMoEBlock(t *testing.T) {
	layout := gkvcache.TransformerWeightsLayout{WgateQuant: backend.QUANT_Q_4_K, WupQuant: backend.QUANT_Q_4_K, WdownQuant: backend.QUANT_Q_4_K}
	build := func(rows int, change func(c *MoEConfig)) []gprogram.VMMicroOp {
		cfg := MoEConfig{HiddenDim: 512, NumExperts: 16, TopK: 4, ExpertInter: 256, SharedInter: 128, BatchSize: rows, FallbackQuant: gprogram.QUANT_Q_4_K,
			Experts: ExpertFormat{MatBytes: 73728, GateUp: gprogram.QUANT_Q_4_K, Down: gprogram.QUANT_Q_6_K}}
		change(&cfg)
		return BuildMoEBlock(gprogram.NewProgramBuilder(), gengine.ActivationMemoryPlan{}, layout, 0, 3, cfg).Bytecode()
	}
	find := func(t *testing.T, ops []gprogram.VMMicroOp, code gprogram.VMOpCode) gprogram.VMMicroOp {
		t.Helper()
		for _, op := range ops {
			if op.OpCode == uint32(code) {
				return op
			}
		}
		require.Failf(t, "missing op", "%d", code)
		return gprogram.VMMicroOp{}
	}
	t.Run("gate and up have one format, down another", func(t *testing.T) {
		ops := build(1, func(*MoEConfig) {})
		up, down := find(t, ops, gprogram.OP_MOE_GATE_UP), find(t, ops, gprogram.OP_MOE_DOWN)
		assert.Equal(t, uint32(gprogram.QUANT_Q_4_K), up.Flags)
		assert.Equal(t, uint32(gprogram.QUANT_Q_6_K), down.Flags)
		for _, op := range []gprogram.VMMicroOp{up, down} {
			assert.Equal(t, []uint32{4, 73728, 3, 16}, op.Pad[:4], "experts per row, matrix size, layer, experts")
		}
	})
	t.Run("the router's scores", func(t *testing.T) {
		op := find(t, build(1, func(c *MoEConfig) { c.Sigmoid, c.Renorm = true, true }), gprogram.OP_MOE_ROUTE)
		assert.Equal(t, uint32(gprogram.MOE_ROUTE_SIGMOID|gprogram.MOE_ROUTE_RENORM|gprogram.MOE_ROUTE_FUSED_LOGITS), op.Flags)
		assert.InDelta(t, 1, op.ScalarParam1, 0, "no scale is a scale of one")
		op = find(t, build(1, func(c *MoEConfig) { c.Scale = 2.5 }), gprogram.OP_MOE_ROUTE)
		assert.Equal(t, uint32(gprogram.MOE_ROUTE_FUSED_LOGITS), op.Flags)
		assert.InDelta(t, 2.5, op.ScalarParam1, 0)
	})
	t.Run("the shared expert, for one row and for many", func(t *testing.T) {
		for rows, code := range map[int]gprogram.VMOpCode{1: gprogram.OP_Q_4_KGEMV, 4: gprogram.OP_Q_4_KGEMM} {
			ops := build(rows, func(*MoEConfig) {})
			n := 0
			for _, op := range ops {
				if op.OpCode == uint32(code) {
					n++
				}
			}
			assert.Equal(t, 3, n)
			assert.Equal(t, uint32(gprogram.MOE_COMBINE_SHARED), find(t, ops, gprogram.OP_MOE_COMBINE).Flags)
		}
	})
	t.Run("no shared expert", func(t *testing.T) {
		ops := build(4, func(c *MoEConfig) { c.SharedInter = 0 })
		assert.Len(t, ops, 5)
		assert.Zero(t, find(t, ops, gprogram.OP_MOE_COMBINE).Flags)
	})
}
