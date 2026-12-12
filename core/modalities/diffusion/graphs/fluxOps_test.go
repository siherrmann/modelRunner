package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

func TestBuilder_sliceInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 4*12)
		out := bg.P.Pinned("out", 4*3)
		bg.sliceInto("s", in, out, 4, 12, 6, 3)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SLICE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, [4]int32{4, 12, 6, 3}, [4]int32{op.DimM, op.DimN, op.DimK, int32(op.Pad[0])}, "outer, inner, start, length")
}

func TestBuilder_mulInto(t *testing.T) {
	t.Run("emits an elementwise product into the named tensor", func(t *testing.T) {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			a, b, out := bg.P.Pinned("a", 10), bg.P.Pinned("b", 10), bg.P.Pinned("out", 10)
			bg.mulInto("m", a, b, out, 10)
			return [3]ggraph.TensorID{a, b, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_ELEMENTWISE_MUL, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
		assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
		assert.Equal(t, int32(10), op.DimM)
	})

	t.Run("the output may alias an input", func(t *testing.T) {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			a, b := bg.P.Pinned("a", 10), bg.P.Pinned("b", 10)
			bg.mulInto("m", a, b, a, 10)
			return a
		})
		assert.Equal(t, prog.Ops()[0].InAOffset, prog.Ops()[0].OutOffset)
	})
}

func TestBuilder_resAddInto(t *testing.T) {
	for _, scale := range []float32{1, -1, 0.5} {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			a, b, out := bg.P.Pinned("a", 6), bg.P.Pinned("b", 6), bg.P.Pinned("out", 6)
			bg.resAddInto("r", a, b, out, 6, scale)
			return [3]ggraph.TensorID{a, b, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_ADD_RESIDUAL, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, scale, op.ScalarParam1, "the scale applies to the second operand")
		assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
		assert.Equal(t, int32(6), op.DimM)
	}
}

func TestBuilder_transposeInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in, out := bg.P.Pinned("in", 24), bg.P.Pinned("out", 24)
		bg.transposeInto("t", in, out, []int{2, 3, 4}, []int{2, 0, 1})
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, [4]int32{1, 2, 3, 4}, [4]int32{op.DimM, op.DimN, op.DimK, int32(op.Pad[0])}, "shapes are left-padded to four dimensions")
}

func TestBuilder_rmsNormInto(t *testing.T) {
	t.Run("emits a batched plain RMS norm with the epsilon", func(t *testing.T) {
		w := fakeWeight(t, 16)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in, out := bg.P.Pinned("in", 6*16), bg.P.Pinned("out", 6*16)
			bg.rmsNormInto("n", in, w, out, 6, 16, 1e-6)
			return [2]ggraph.TensorID{in, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_RMS_NORM, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, int32(16), op.DimM, "feature width")
		assert.Equal(t, int32(6), op.DimK, "number of rows")
		assert.Equal(t, float32(1e-6), op.ScalarParam1)
		assert.Equal(t, uint32(rmsNormPlain), op.Flags&0xFF, "the plain x*w form, not the 1+w form of Gemma")
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	})

	t.Run("a missing scale fails the build", func(t *testing.T) {
		g := NewBuilder()
		g.rmsNormInto("n", g.P.Pinned("in", 32), nil, g.P.Pinned("out", 32), 2, 16, 1e-6)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "n.scale: weight is missing")
	})
}

func TestBuilder_siluInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in, out := bg.P.Pinned("in", 9), bg.P.Pinned("out", 9)
		bg.siluInto("s", in, out, 9)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SI_LU, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(9), op.DimM)
}

func TestBuilder_geluTanh(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		in, ones := bg.P.Pinned("in", 20), bg.P.Pinned("ones", 64)
		return [3]ggraph.TensorID{in, ones, bg.geluTanh("g", in, ones, 20)}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_GE_GLU, gprogram.VMOpCode(op.OpCode), "the tanh GELU is the gate of GeGLU with an all-ones up branch")
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset, "gate")
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset, "up is the start of the ones tensor")
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(20), op.DimM)
}

func TestBuilder_adaLN(t *testing.T) {
	const rows, dim = 6, 8
	prog, g, ids := runBuild(t, func(bg *Builder) [5]ggraph.TensorID {
		x := bg.P.Pinned("x", rows*dim)
		shift, scale, ones := bg.P.Pinned("shift", dim), bg.P.Pinned("scale", dim), bg.P.Pinned("ones", 4*dim)
		return [5]ggraph.TensorID{x, shift, scale, ones, bg.adaLN("n", x, shift, scale, ones, rows, dim, 1e-6)}
	})
	ops := prog.Ops()
	require.Len(t, ops, 2)

	gamma := ops[0]
	assert.Equal(t, gprogram.OP_ADD_RESIDUAL, gprogram.VMOpCode(gamma.OpCode), "gamma = scale + 1")
	assert.Equal(t, g.P.Offset(ids[2]), gamma.InAOffset)
	assert.Equal(t, g.P.Offset(ids[3]), gamma.InBOffset, "the ones vector")
	assert.Equal(t, float32(1), gamma.ScalarParam1)
	assert.Equal(t, int32(dim), gamma.DimM)

	norm := ops[1]
	assert.Equal(t, gprogram.OP_GROUP_NORM, gprogram.VMOpCode(norm.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), norm.InAOffset)
	assert.Equal(t, g.P.Offset(ids[4]), norm.OutOffset)
	assert.Equal(t, gamma.OutOffset, norm.InBOffset, "the affine scale is the formed gamma")
	assert.Equal(t, g.P.Offset(ids[1]), norm.AuxOffset, "the affine shift is the modulation shift")
	assert.Equal(t, [3]int32{dim, 1, 1}, [3]int32{norm.DimM, norm.DimN, norm.DimK}, "channels, height, width: one 1x1 map of dim channels per row")
	assert.Equal(t, uint32(rows), norm.Pad[0], "every row is one batch element")
	assert.Equal(t, float32(1e-6), norm.ScalarParam1)
	assert.Equal(t, uint32(1), norm.Flags>>gprogram.GROUP_NORM_NUM_GROUPS_SHIFT, "one group: the statistics span all features of the row")
	assert.NotZero(t, norm.Flags&gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, "gamma and beta come from the activation pool")
	assert.NotZero(t, norm.Flags&gprogram.GROUP_NORM_HAS_GAMMA_BIT)
	assert.NotZero(t, norm.Flags&gprogram.GROUP_NORM_HAS_BETA_BIT)
}

func TestBuilder_tileRows(t *testing.T) {
	const rows, dim = 5, 8
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		vec, zeros := bg.P.Pinned("vec", dim), bg.P.Pinned("zeros", 100)
		return [3]ggraph.TensorID{vec, zeros, bg.tileRows("t", vec, zeros, rows, dim)}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_BIAS_ADD_NCHW, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[1]), op.InAOffset, "the zeros are the input")
	assert.Equal(t, g.P.Offset(ids[0]), op.InBOffset, "the vector is the per-channel bias")
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, [3]int32{rows, dim, 1}, [3]int32{op.DimM, op.DimN, op.DimK}, "rows are the batch, features the channels, no spatial extent")
	assert.NotZero(t, op.Flags&gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT)
}

func TestBuilder_gatedAdd(t *testing.T) {
	const rows, dim = 4, 8
	prog, g, ids := runBuild(t, func(bg *Builder) [5]ggraph.TensorID {
		x, y := bg.P.Pinned("x", rows*dim), bg.P.Pinned("y", rows*dim)
		gate, zeros, out := bg.P.Pinned("gate", dim), bg.P.Pinned("zeros", rows*dim), bg.P.Pinned("out", rows*dim)
		bg.gatedAdd("ga", x, y, gate, zeros, out, rows, dim)
		return [5]ggraph.TensorID{x, y, gate, zeros, out}
	})
	ops := prog.Ops()
	require.Equal(t, []gprogram.VMOpCode{gprogram.OP_BIAS_ADD_NCHW, gprogram.OP_ELEMENTWISE_MUL, gprogram.OP_ADD_RESIDUAL}, opCodes(ops),
		"broadcast the gate, scale y by it, add to x")
	tile := ops[0].OutOffset
	assert.Equal(t, g.P.Offset(ids[1]), ops[1].InAOffset, "y")
	assert.Equal(t, tile, ops[1].InBOffset, "the tiled gate")
	assert.Equal(t, g.P.Offset(ids[0]), ops[2].InAOffset, "x")
	assert.Equal(t, ops[1].OutOffset, ops[2].InBOffset, "the gated y")
	assert.Equal(t, g.P.Offset(ids[4]), ops[2].OutOffset)
	assert.Equal(t, float32(1), ops[2].ScalarParam1)
}
