package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

func TestBuilder_AttendHeads(t *testing.T) {
	const heads, hd = 3, 8

	build := func(t *testing.T, seqQ, seqKV int, o AttendOptions, withBias bool) (*gprogram.KernelProgram, *Builder, [3]ggraph.TensorID) {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			q := bg.P.Pinned("q", heads*seqQ*hd)
			k := bg.P.Pinned("k", heads*seqKV*hd)
			v := bg.P.Pinned("v", heads*hd*seqKV)
			opts := o
			if withBias {
				opts.Bias = bg.P.Pinned("bias", heads*seqQ*seqKV)
			}
			return [3]ggraph.TensorID{q, k, bg.AttendHeads("at", q, k, v, seqQ, seqKV, heads, hd, opts)}
		})
		return prog, g, ids
	}

	t.Run("one score GEMM, softmax and value GEMM per head", func(t *testing.T) {
		prog, g, ids := build(t, 6, 6, AttendOptions{Scale: 0.25, Bias: ggraph.INVALID_TENSOR}, false)
		var want []gprogram.VMOpCode
		for h := 0; h < heads; h++ {
			want = append(want, gprogram.OP_DENSE_GEMM, gprogram.OP_SOFTMAX_ROWS, gprogram.OP_DENSE_GEMM)
		}
		assert.Equal(t, want, opCodes(prog.Ops()))
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.Equal(t, float32(0.25), op.ScalarParam1, "the softmax scale is the option, not 1/sqrt(hd)")
				assert.Zero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
			}
		}
		first := prog.Ops()[0]
		assert.Equal(t, g.P.Offset(ids[0]), first.InAOffset, "head 0 scores read the start of q")
		assert.Equal(t, int32(hd), first.DimM)
		assert.Equal(t, int32(6), first.DimN, "scores against every key")
		assert.NotEqual(t, g.P.Offset(ids[2]), uint64(0), "the output tensor is placed")
	})

	t.Run("a bias adds a score-sized tensor before every softmax", func(t *testing.T) {
		prog, g, _ := build(t, 6, 6, AttendOptions{Scale: 1, Bias: ggraph.INVALID_TENSOR}, true)
		var want []gprogram.VMOpCode
		for h := 0; h < heads; h++ {
			want = append(want, gprogram.OP_DENSE_GEMM, gprogram.OP_ELEMENTWISE_ADD, gprogram.OP_SOFTMAX_ROWS, gprogram.OP_DENSE_GEMM)
		}
		assert.Equal(t, want, opCodes(prog.Ops()))
		adds := 0
		var biasStarts []uint64
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_ELEMENTWISE_ADD {
				assert.Equal(t, op.InAOffset, op.OutOffset, "the bias is added to the scores in place")
				assert.Equal(t, int32(36), op.DimM)
				biasStarts = append(biasStarts, op.InBOffset)
				adds++
			}
		}
		require.Equal(t, heads, adds)
		assert.Equal(t, biasStarts[0]+36, biasStarts[1], "head h reads its own [seqQ, seqKV] slab of the bias")
		assert.Equal(t, biasStarts[1]+36, biasStarts[2])
		_ = g
	})

	t.Run("causal masking selects the causal softmax", func(t *testing.T) {
		prog, _, _ := build(t, 6, 6, AttendOptions{Scale: 1, Causal: true, Bias: ggraph.INVALID_TENSOR}, false)
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.NotZero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
			}
		}
	})

	t.Run("long queries run in chunks of attnChunkRows with their own bias slab", func(t *testing.T) {
		const seqQ, seqKV = attnChunkRows + 100, 12
		prog, _, _ := build(t, seqQ, seqKV, AttendOptions{Scale: 1, Bias: ggraph.INVALID_TENSOR}, true)
		var rows []int32
		var biasStarts []uint64
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_ELEMENTWISE_ADD {
				rows = append(rows, op.DimM/seqKV)
				biasStarts = append(biasStarts, op.InBOffset)
			}
		}
		require.Len(t, rows, 2*heads)
		assert.Equal(t, []int32{attnChunkRows, 100}, rows[:2])
		assert.Equal(t, biasStarts[0]+uint64(attnChunkRows*seqKV), biasStarts[1], "the second chunk continues after the first chunk rows")
	})

	t.Run("cross attention takes its key count from seqLenKV", func(t *testing.T) {
		prog, _, _ := build(t, 5, 3, AttendOptions{Scale: 1, Bias: ggraph.INVALID_TENSOR}, false)
		assert.Equal(t, int32(3), prog.Ops()[0].DimN)
		assert.Equal(t, int32(3), prog.Ops()[1].DimN, "softmax columns")
	})
}

func TestBuilder_elementwiseAddInto(t *testing.T) {
	t.Run("emits an add into the named tensor", func(t *testing.T) {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			a, b, out := bg.P.Pinned("a", 12), bg.P.Pinned("b", 12), bg.P.Pinned("out", 12)
			bg.elementwiseAddInto("add", a, b, out, 12)
			return [3]ggraph.TensorID{a, b, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_ELEMENTWISE_ADD, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
		assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
		assert.Equal(t, int32(12), op.DimM)
	})

	t.Run("the output may alias the first input", func(t *testing.T) {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			a, b := bg.P.Pinned("a", 12), bg.P.Pinned("b", 12)
			bg.elementwiseAddInto("add", a, b, a, 12)
			return a
		})
		assert.Equal(t, prog.Ops()[0].InAOffset, prog.Ops()[0].OutOffset)
	})
}
