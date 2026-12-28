package graphs

import (
	"slices"
	"testing"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
)

func TestCreateNemoChonkDraftScratch(t *testing.T) {
	cfg := nemoChonkTestConfig()
	const rows, H = 16, 64
	t.Run("inputs do not overlap what is computed from them", func(t *testing.T) {
		s := CreateNemoChonkDraftScratch(cfg, false)
		at := []uint64{s.HiddenIn, s.Next, s.normed, s.joined, s.in, s.residual, s.shortcut, s.out, s.q}
		for i := range at[1:] {
			assert.GreaterOrEqual(t, at[i+1], at[i]+rows*H)
		}
		assert.GreaterOrEqual(t, s.in, s.joined+rows*2*H)
	})
	t.Run("K/V alone take less than the trunk", func(t *testing.T) {
		assert.Less(t, CreateNemoChonkDraftScratch(cfg, true).TotalFloats, CreateNemoChonkScratch(cfg).TotalFloats)
	})
}

func TestNemoChonkDraft(t *testing.T) {
	cfg := nemoChonkTestConfig()
	emit := func(remember bool) (ops []gprogram.VMMicroOp, s NemoChonkDraftScratch) {
		s = CreateNemoChonkDraftScratch(cfg, remember)
		return emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return NemoChonkDraft(b, cfg, s, nemoChonkTestLayouts()[1], 1<<20, 1, remember)
		}), s
	}
	has := func(ops []gprogram.VMMicroOp, code gprogram.VMOpCode) bool {
		return slices.ContainsFunc(ops, func(op gprogram.VMMicroOp) bool { return op.OpCode == uint32(code) })
	}
	t.Run("the head ends in what it started from", func(t *testing.T) {
		ops, s := emit(false)
		assert.True(t, has(ops, gprogram.OP_MOE_ROUTE))
		assert.Equal(t, s.HiddenIn, ops[len(ops)-1].OutOffset)
	})
	t.Run("filling the K/V needs neither attention nor experts and keeps the trunk's output", func(t *testing.T) {
		ops, s := emit(true)
		assert.True(t, has(ops, gprogram.OP_KV_STORE))
		assert.False(t, has(ops, gprogram.OP_MOE_ROUTE))
		for _, op := range ops[:4] {
			assert.NotEqual(t, s.HiddenIn, op.OutOffset)
		}
	})
}

func TestNemoChonkRewind(t *testing.T) {
	t.Run("only the recurrent layers, from what the stack kept", func(t *testing.T) {
		cfg := nemoChonkTestConfig()
		cfg.Keep = true
		s := CreateNemoChonkScratch(cfg)
		ops := emittedOps(t, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return NemoChonkRewind(b, cfg, s, nemoChonkTestLayouts(), nil, []uint64{1 << 20, 2 << 20, 3 << 20})
		})
		assert.Len(t, ops, 4)
		assert.Equal(t, s.kept, ops[0].InAOffset)
		assert.Equal(t, s.kept+2*cfg.keptFloats(), ops[2].InAOffset)
		assert.Equal(t, s.TotalFloats, s.kept+3*cfg.keptFloats())
	})
}
