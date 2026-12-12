package graphs

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

func TestQuantRowBytes(t *testing.T) {
	for _, tc := range []struct {
		name  string
		quant gprogram.VMQuantType
		k     int
		want  int
	}{
		{"float32", gprogram.QUANT_FP_32, 10, 40},
		{"float16", gprogram.QUANT_FP_16, 10, 20},
		{"bfloat16", gprogram.QUANT_BF_16, 10, 20},
		{"Q4_0 is 18 bytes per 32 values", gprogram.QUANT_Q_4_0, 64, 36},
		{"Q8_0 is 34 bytes per 32 values", gprogram.QUANT_Q_8_0, 64, 68},
		{"Q4_K is 144 bytes per 256 values", gprogram.QUANT_Q_4_K, 512, 288},
		{"Q5_K is 176 bytes per 256 values", gprogram.QUANT_Q_5_K, 512, 352},
		{"Q6_K is 210 bytes per 256 values", gprogram.QUANT_Q_6_K, 512, 420},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := QuantRowBytes(tc.quant, tc.k)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}

	t.Run("a row that is not a whole number of blocks is an error", func(t *testing.T) {
		_, err := QuantRowBytes(gprogram.QUANT_Q_4_0, 40)
		assert.ErrorContains(t, err, "not a multiple of the 32-value block")
		_, err = QuantRowBytes(gprogram.QUANT_Q_6_K, 300)
		assert.ErrorContains(t, err, "256-value block")
	})

	t.Run("an empty row is an error", func(t *testing.T) {
		_, err := QuantRowBytes(gprogram.QUANT_Q_4_0, 0)
		assert.Error(t, err)
	})

	t.Run("an encoding without a GEMM kernel is an error", func(t *testing.T) {
		_, err := QuantRowBytes(gprogram.QUANT_PQ_2_0, 128)
		assert.ErrorContains(t, err, "no compiled GEMM kernel")
	})
}

func TestBuilder_reqWeight(t *testing.T) {
	t.Run("a missing weight fails the build instead of reading zeros", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		assert.Equal(t, uint64(0), g.reqWeight("blk.0.w", nil))
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "blk.0.w: weight is missing")
	})

	t.Run("a present weight is packed once", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		w := fakeWeight(t, 8)
		a := g.reqWeight("w", w)
		require.NoError(t, g.Err())
		assert.NotZero(t, a)
		assert.Equal(t, a, g.reqWeight("again", w))
	})
}

func TestBuilder_Linear(t *testing.T) {
	const rows, k, n = 5, 64, 32

	t.Run("each encoding selects its GEMM opcode and quant flag", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			quant  gprogram.VMQuantType
			opcode gprogram.VMOpCode
			flags  uint32
		}{
			{"float32", gprogram.QUANT_FP_32, gprogram.OP_DENSE_GEMM, 0},
			{"float16", gprogram.QUANT_FP_16, gprogram.OP_DENSE_GEMM, uint32(gprogram.QUANT_FP_16)},
			{"Q4_0", gprogram.QUANT_Q_4_0, gprogram.OP_DENSE_GEMM, uint32(gprogram.QUANT_Q_4_0)},
			{"Q8_0", gprogram.QUANT_Q_8_0, gprogram.OP_DENSE_GEMM, uint32(gprogram.QUANT_Q_8_0)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				l := fakeLinear(t, tc.quant, k, n, false)
				prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
					in := bg.P.Pinned("in", rows*k)
					return [2]ggraph.TensorID{in, bg.Linear("lin", in, l, rows, k, n)}
				})
				require.Len(t, prog.Ops(), 1)
				op := prog.Ops()[0]
				assert.Equal(t, tc.opcode, gprogram.VMOpCode(op.OpCode))
				assert.Equal(t, tc.flags, op.Flags)
				assert.Equal(t, int32(k), op.DimM)
				assert.Equal(t, int32(n), op.DimN)
				assert.Equal(t, int32(rows), op.DimK)
				assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
				assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
			})
		}
	})

	t.Run("K-quants use the dedicated GEMM opcodes", func(t *testing.T) {
		for _, tc := range []struct {
			quant  gprogram.VMQuantType
			opcode gprogram.VMOpCode
		}{
			{gprogram.QUANT_Q_4_K, gprogram.OP_Q_4_KGEMM},
			{gprogram.QUANT_Q_6_K, gprogram.OP_Q_6_KGEMM},
		} {
			l := fakeLinear(t, tc.quant, 256, n, false)
			prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
				return bg.Linear("lin", bg.P.Pinned("in", rows*256), l, rows, 256, n)
			})
			require.Len(t, prog.Ops(), 1)
			assert.Equal(t, tc.opcode, gprogram.VMOpCode(prog.Ops()[0].OpCode))
		}
	})

	t.Run("a bias is added in place to the output", func(t *testing.T) {
		l := fakeLinear(t, gprogram.QUANT_Q_4_0, k, n, true)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", rows*k)
			return [2]ggraph.TensorID{in, bg.Linear("lin", in, l, rows, k, n)}
		})
		require.Len(t, prog.Ops(), 2)
		bias := prog.Ops()[1]
		assert.Equal(t, gprogram.OP_ADD_BIAS, gprogram.VMOpCode(bias.OpCode))
		assert.Equal(t, g.P.Offset(ids[1]), bias.InAOffset)
		assert.Equal(t, bias.InAOffset, bias.OutOffset, "in place")
		assert.Equal(t, int32(rows), bias.DimM)
		assert.Equal(t, int32(n), bias.DimN)
	})

	t.Run("no bias field means no bias op", func(t *testing.T) {
		l := fakeLinear(t, gprogram.QUANT_FP_32, k, n, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			return bg.Linear("lin", bg.P.Pinned("in", rows*k), l, rows, k, n)
		})
		assert.Equal(t, 0, countOp(prog.Ops(), gprogram.OP_ADD_BIAS))
	})

	t.Run("a weight of the wrong size is reported", func(t *testing.T) {
		l := fakeLinear(t, gprogram.QUANT_Q_4_0, k, n, false)
		g := NewBuilder()
		g.Linear("lin", g.P.Pinned("in", rows*k), l, rows, k*2, n)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "lin: weight holds")
	})

	t.Run("a quantised row length that is no whole block is reported", func(t *testing.T) {
		l := Linear{W: QWeight{W: fakeBytesWeight(t, 1000), Quant: gprogram.QUANT_Q_4_0}}
		g := NewBuilder()
		g.Linear("lin", g.P.Pinned("in", rows*40), l, rows, 40, 4)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "not a multiple")
	})

	t.Run("an encoding without a kernel is reported", func(t *testing.T) {
		l := Linear{W: QWeight{W: fakeBytesWeight(t, 1000), Quant: gprogram.QUANT_PQ_2_0}}
		g := NewBuilder()
		g.Linear("lin", g.P.Pinned("in", rows*128), l, rows, 128, 4)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "no compiled GEMM kernel")
	})

	t.Run("a missing weight is reported by name", func(t *testing.T) {
		g := NewBuilder()
		g.Linear("blk.3.proj", g.P.Pinned("in", rows*k), Linear{}, rows, k, n)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "blk.3.proj.w: weight is missing")
	})
}

func TestBuilder_addBiasInPlace(t *testing.T) {
	t.Run("emits one in-place AddBias", func(t *testing.T) {
		bias := fakeWeight(t, 6)
		prog, g, id := runBuild(t, func(bg *Builder) ggraph.TensorID {
			x := bg.P.Pinned("x", 24)
			bg.addBiasInPlace("b", x, bias, 4, 6)
			return x
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_ADD_BIAS, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(id), op.InAOffset)
		assert.Equal(t, op.InAOffset, op.OutOffset)
		assert.Equal(t, int32(4), op.DimM)
		assert.Equal(t, int32(6), op.DimN)
	})

	t.Run("a missing bias fails the build", func(t *testing.T) {
		g := NewBuilder()
		g.addBiasInPlace("b", g.P.Pinned("x", 24), nil, 4, 6)
		assert.Error(t, g.Err())
	})
}
