package graphs

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	bmocks "github.com/siherrmann/gpuer/backend/mocks"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/model"
)

// ==============================================================================
// TEST STRATEGY
//
// Builder emits ops into a gprogram.ProgramBuilder against a ggraph.TensorPlanner
// -- both are real, pure-Go, host-side bookkeeping with NO device driver
// involved until WeightPacker.Materialize/TensorPlanner-backed pool allocation,
// neither of which any test below calls. That means every one of Builder's 51
// functions can be exercised for real (real offsets, real emitted opcodes, real
// measure/emit-pass symmetry enforced by TensorPlanner itself) with NO GPU and
// NO gpuer/platform/cpu driver at all -- so that is what these tests do.
//
// What this deliberately does NOT do: execute the emitted program and check
// computed numbers. gpuer's ggraph.Graph has exactly one Executor implementation
// (PlannedExecutor, Metal ICB only -- see graphExecutorPlanned.go's own doc
// comment) and gpuer/platform/cpu's driver explicitly returns
// backend.ErrBatchUnsupported for every planned-execution entry point
// (platform/cpu/driver.go), so there is currently no way to run a
// gprogram.KernelProgram to a numeric result without real Metal hardware.
// modalities/diffusion's OWN test suite (unetGraphBuild_test.go and friends,
// //go:build darwin, skips without a real GPU) already covers end-to-end
// numeric agreement against the eager reference for the composite builders
// this file also exercises structurally. This file's job is the other half:
// prove each Builder method emits the RIGHT op, with the RIGHT shape/offsets/
// flags, for every structural branch -- INCLUDING ones the darwin-only tests
// don't reach, like BuildUNet's skip-stack error paths and BuildResNet2DBlock's
// "channel change with no skip conv" edge case.
//
// Weight pointers are gpuer's own generated mock (bmocks.MockDevicePtr,
// github.com/siherrmann/gpuer/backend/mocks) rather than a hand-written fake:
// ggraph.WeightPacker.Add needs only Uintptr() (identity, for dedup) and
// Size() (byte accounting) from each one, never dereferences it, and a mock is
// the documented tool for a test double this cheap to misuse by hand (modelrunner's
// TESTING.md section 4). Op-emission correctness is then checked against the
// REAL ggraph.TensorPlanner's resolved offsets and the REAL gprogram.ProgramBuilder's
// encoded VMMicroOp fields -- nothing about the op vocabulary itself is mocked.
// ==============================================================================

// --- weight fixtures ---------------------------------------------------------

var fakeAddrCounter uintptr = 0x10000

// TODO: add comment
func nextFakeAddr() uintptr {
	fakeAddrCounter += 256
	return fakeAddrCounter
}

// TODO: add comment
func fakeWeight(t *testing.T, floats int) backend.DevicePtr {
	t.Helper()
	if floats <= 0 {
		floats = 1
	}
	m := bmocks.NewMockDevicePtr(t)
	addr := nextFakeAddr()
	m.EXPECT().Uintptr().Return(addr).Maybe()
	m.EXPECT().Size().Return(int64(floats) * 4).Maybe()
	return m
}

func fakeSelfAttnWeights(t *testing.T, embDim, contextDim int, withBias bool) model.SelfAttentionWeights {
	t.Helper()
	w := model.SelfAttentionWeights{
		QueryWeight: fakeWeight(t, embDim*embDim),
		KeyWeight:   fakeWeight(t, embDim*contextDim),
		ValueWeight: fakeWeight(t, embDim*contextDim),
		OutWeight:   fakeWeight(t, embDim*embDim),
	}
	if withBias {
		w.QueryBias = fakeWeight(t, embDim)
		w.KeyBias = fakeWeight(t, embDim)
		w.ValueBias = fakeWeight(t, embDim)
		w.OutBias = fakeWeight(t, embDim)
	}
	return w
}

func fakeCrossAttnWeights(t *testing.T, embDim, contextDim int, withBias bool) model.CrossAttentionWeights {
	t.Helper()
	sa := fakeSelfAttnWeights(t, embDim, contextDim, withBias)
	return model.CrossAttentionWeights(sa)
}

func fakeAttnWeights(t *testing.T, embDim, contextDim int, withBias bool) AttnWeights {
	t.Helper()
	w := AttnWeights{
		QueryWeight: fakeWeight(t, embDim*embDim),
		KeyWeight:   fakeWeight(t, embDim*contextDim),
		ValueWeight: fakeWeight(t, embDim*contextDim),
		OutWeight:   fakeWeight(t, embDim*embDim),
	}
	if withBias {
		w.QueryBias = fakeWeight(t, embDim)
		w.KeyBias = fakeWeight(t, embDim)
		w.ValueBias = fakeWeight(t, embDim)
		w.OutBias = fakeWeight(t, embDim)
	}
	return w
}

func fakeResNet(t *testing.T, inC, outC, embDim int, withTemb, withEmbBias, withSkip bool) *ResNet2DBlock {
	t.Helper()
	w := model.ResNet2DWeights{
		InNormWeight: fakeWeight(t, inC), InNormBias: fakeWeight(t, inC),
		InConvWeight: fakeWeight(t, outC*inC*9), InConvBias: fakeWeight(t, outC),
		OutNormWeight: fakeWeight(t, outC), OutNormBias: fakeWeight(t, outC),
		OutConvWeight: fakeWeight(t, outC*outC*9), OutConvBias: fakeWeight(t, outC),
	}
	if withTemb {
		w.EmbProjWeight = fakeWeight(t, outC*embDim)
		if withEmbBias {
			w.EmbProjBias = fakeWeight(t, outC)
		}
	}
	if withSkip {
		w.SkipConvWeight = fakeWeight(t, outC*inC)
		w.SkipConvBias = fakeWeight(t, outC)
	}
	return &ResNet2DBlock{InChannels: inC, OutChannels: outC, EmbDim: embDim, Weights: w}
}

func fakeSpatialTransformer(t *testing.T, channels, innerDim, heads, ctxDim int, withContext bool) *SpatialTransformerBlock {
	t.Helper()
	w := model.SpatialTransformerWeights{
		InnerDim:   innerDim,
		NormWeight: fakeWeight(t, channels), NormBias: fakeWeight(t, channels),
		ProjInWeight: fakeWeight(t, innerDim*channels), ProjInBias: fakeWeight(t, innerDim),
		Norm1Weight: fakeWeight(t, innerDim), Norm1Bias: fakeWeight(t, innerDim),
		Attn1:       fakeSelfAttnWeights(t, innerDim, innerDim, true),
		Norm3Weight: fakeWeight(t, innerDim), Norm3Bias: fakeWeight(t, innerDim),
		FFProjWeight: fakeWeight(t, innerDim*4*2*innerDim), FFProjBias: fakeWeight(t, innerDim*4*2),
		FFOutWeight: fakeWeight(t, innerDim*innerDim*4), FFOutBias: fakeWeight(t, innerDim),
		ProjOutWeight: fakeWeight(t, channels*innerDim), ProjOutBias: fakeWeight(t, channels),
	}
	if withContext {
		w.Norm2Weight = fakeWeight(t, innerDim)
		w.Norm2Bias = fakeWeight(t, innerDim)
		w.Attn2 = fakeCrossAttnWeights(t, innerDim, ctxDim, true)
	}
	return &SpatialTransformerBlock{Channels: channels, NumHeads: heads, ContextDim: ctxDim, Weights: w}
}

// --- op-inspection helpers ---------------------------------------------------

// TODO: add comment
func runBuild[R any](t *testing.T, body func(g *Builder) R) (*gprogram.KernelProgram, *Builder, R) {
	t.Helper()
	g := NewBuilder()
	body(g)
	require.NoError(t, g.Err(), "measure pass")
	require.NoError(t, g.P.Plan())

	g.KB = gprogram.NewProgramBuilder()
	g.P.BeginEmit()
	r := body(g)
	require.NoError(t, g.Err(), "emit pass")

	prog, err := g.KB.Build()
	require.NoError(t, err)
	return prog, g, r
}

func opCodes(ops []gprogram.VMMicroOp) []gprogram.VMOpCode {
	out := make([]gprogram.VMOpCode, len(ops))
	for i, o := range ops {
		out[i] = gprogram.VMOpCode(o.OpCode)
	}
	return out
}

func lastIndexOfOp(ops []gprogram.VMMicroOp, code gprogram.VMOpCode) int {
	for i := len(ops) - 1; i >= 0; i-- {
		if gprogram.VMOpCode(ops[i].OpCode) == code {
			return i
		}
	}
	return -1
}

func countOp(ops []gprogram.VMMicroOp, code gprogram.VMOpCode) int {
	n := 0
	for _, o := range ops {
		if gprogram.VMOpCode(o.OpCode) == code {
			n++
		}
	}
	return n
}

// ==============================================================================
// Builder lifecycle: NewBuilder, fail, Err, Emitting, Off
// ==============================================================================

func TestNewBuilder(t *testing.T) {
	g := NewBuilder()
	assert.NotNil(t, g.P)
	assert.NotNil(t, g.W)
	assert.Nil(t, g.KB)
	assert.Equal(t, 1, g.batch)
	assert.NoError(t, g.Err())
	assert.False(t, g.Emitting())
}

func TestBuilder_Err(t *testing.T) {
	t.Run("no error by default", func(t *testing.T) {
		g := &Builder{}
		assert.NoError(t, g.Err())
	})
	t.Run("a recorded failure is returned", func(t *testing.T) {
		g := &Builder{}
		g.fail("boom %d", 7)
		assert.EqualError(t, g.Err(), "boom 7")
	})
}

func TestBuilder_fail(t *testing.T) {
	t.Run("the FIRST error wins", func(t *testing.T) {
		g := &Builder{}
		g.fail("first %d", 1)
		g.fail("second %d", 2)
		err := g.Err()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "first 1")
		assert.NotContains(t, err.Error(), "second 2")
	})
	t.Run("format arguments are applied", func(t *testing.T) {
		g := &Builder{}
		g.fail("%s=%d", "k", 3)
		assert.Contains(t, g.Err().Error(), "k=3")
	})
}

func TestBuilder_Emitting(t *testing.T) {
	g := &Builder{}
	assert.False(t, g.Emitting())
	g.KB = gprogram.NewProgramBuilder()
	assert.True(t, g.Emitting())
}

func TestBuilder_Off(t *testing.T) {
	t.Run("not emitting returns 0 unconditionally", func(t *testing.T) {
		g := &Builder{P: ggraph.NewTensorPlanner()}
		assert.Equal(t, uint64(0), g.Off(0))
	})
	t.Run("emitting returns the planner's resolved offset", func(t *testing.T) {
		g := &Builder{P: ggraph.NewTensorPlanner()}
		id := g.P.Tensor("t", 8)
		g.P.Touch(id)
		require.NoError(t, g.P.Plan())
		g.KB = gprogram.NewProgramBuilder()
		assert.Equal(t, g.P.Offset(id), g.Off(id))
	})
}

// ==============================================================================
// Weight-resolution helpers: wOff, wOrZeros, wOptOff, wBiasOff
// ==============================================================================

func TestBuilder_WOff(t *testing.T) {
	t.Run("nil weight is an error, not a silent zero", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		off := g.wOff("missing", nil)
		assert.Equal(t, uint64(0), off)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "missing")
	})
	t.Run("packs a real weight and dedupes by pointer identity", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		ptr := fakeWeight(t, 16)
		off1 := g.wOff("w", ptr)
		require.NoError(t, g.Err())
		assert.Equal(t, uint64(ggraph.WEIGHT_ALIGN_BYTES), off1, "first packed weight lands right after the reserved zero offset")
		off2 := g.wOff("w_again", ptr)
		assert.Equal(t, off1, off2, "the same pointer must dedupe to the same offset regardless of name")
	})
}

func TestBuilder_WOrZeros(t *testing.T) {
	t.Run("nil resolves to the shared zero block, not an error", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		off := g.wOrZeros("bias", nil, 8)
		require.NoError(t, g.Err())
		assert.NotEqual(t, uint64(0), off, "offset 0 is reserved to mean absent -- the zero block itself must not be there")
	})
	t.Run("non-nil delegates to wOff", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		ptr := fakeWeight(t, 8)
		off1 := g.wOff("probe", ptr)
		off2 := g.wOrZeros("w", ptr, 8)
		assert.Equal(t, off1, off2)
	})
}

func TestBuilder_WOptOff(t *testing.T) {
	t.Run("nil means genuinely absent: offset 0", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		assert.Equal(t, uint64(0), g.wOptOff("gamma", nil))
		assert.NoError(t, g.Err())
	})
	t.Run("non-nil delegates to wOff", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		ptr := fakeWeight(t, 8)
		off1 := g.wOff("probe", ptr)
		off2 := g.wOptOff("gamma", ptr)
		assert.Equal(t, off1, off2)
	})
}

func TestBuilder_WBiasOff(t *testing.T) {
	t.Run("nil resolves to the shared zero block", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		off := g.wBiasOff("bias", nil, 4)
		require.NoError(t, g.Err())
		assert.NotEqual(t, uint64(0), off)
	})
	t.Run("non-nil delegates to wOff", func(t *testing.T) {
		g := &Builder{W: ggraph.NewWeightPacker()}
		ptr := fakeWeight(t, 4)
		off1 := g.wOff("probe", ptr)
		off2 := g.wBiasOff("bias", ptr, 4)
		assert.Equal(t, off1, off2)
	})
}

// ==============================================================================
// Thin single-op emitters
// ==============================================================================

func TestBuilder_GroupNorm32(t *testing.T) {
	t.Run("channels >= 32 uses 32 groups, gamma+beta present", func(t *testing.T) {
		gamma, beta := fakeWeight(t, 64), fakeWeight(t, 64)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", 64*4*4)
			out := bg.GroupNorm32("gn", in, gamma, beta, 64, 4, 4)
			return [2]ggraph.TensorID{in, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_GROUP_NORM, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
		assert.Equal(t, int32(64), op.DimM)
		assert.Equal(t, int32(4), op.DimN)
		assert.Equal(t, int32(4), op.DimK)
		assert.Equal(t, float32(1e-5), op.ScalarParam1)
		assert.Equal(t, uint32(1), op.Pad[0], "batch")
		groups := op.Flags >> gprogram.GROUP_NORM_NUM_GROUPS_SHIFT
		assert.Equal(t, uint32(32), groups)
		assert.NotZero(t, op.Flags&gprogram.GROUP_NORM_HAS_GAMMA_BIT)
		assert.NotZero(t, op.Flags&gprogram.GROUP_NORM_HAS_BETA_BIT)
	})

	t.Run("channels < 32 uses channels groups", func(t *testing.T) {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 16*4*4)
			return bg.GroupNorm32("gn", in, nil, nil, 16, 4, 4)
		})
		op := prog.Ops()[0]
		groups := op.Flags >> gprogram.GROUP_NORM_NUM_GROUPS_SHIFT
		assert.Equal(t, uint32(16), groups)
	})

	t.Run("nil gamma/beta clear the has-bits and use offset 0", func(t *testing.T) {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 16*4*4)
			return bg.GroupNorm32("gn", in, nil, nil, 16, 4, 4)
		})
		op := prog.Ops()[0]
		assert.Zero(t, op.Flags&gprogram.GROUP_NORM_HAS_GAMMA_BIT)
		assert.Zero(t, op.Flags&gprogram.GROUP_NORM_HAS_BETA_BIT)
		assert.Equal(t, uint64(0), op.InBOffset)
		assert.Equal(t, uint64(0), op.AuxOffset)
	})
}

func TestBuilder_SiLU(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 16)
		out := bg.SiLU("act", in, 16)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SI_LU, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(16), op.DimM)
}

func TestBuilder_Conv2D(t *testing.T) {
	t.Run("emits a correctly-packed conv op", func(t *testing.T) {
		w, b := fakeWeight(t, 8*4*9), fakeWeight(t, 8)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", 4*6*6)
			out := bg.Conv2D("c", in, w, b, 4, 8, 6, 6, 3, 3, 1, 1, 1, 1)
			return [2]ggraph.TensorID{in, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_CONV_2_D, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
		assert.Equal(t, int32(4), op.DimM, "inChan")
		assert.Equal(t, int32(6), op.DimN, "inH")
		assert.Equal(t, int32(6), op.DimK, "inW")
		assert.Equal(t, float32(8), op.ScalarParam2, "outChan")
		kH, kW, sH, sW, pH, pW := gprogram.Conv2DUnpack(op.Flags)
		assert.Equal(t, [6]int32{3, 3, 1, 1, 1, 1}, [6]int32{kH, kW, sH, sW, pH, pW})
	})

	t.Run("an empty output geometry fails without touching the planner", func(t *testing.T) {
		g := NewBuilder()
		in := g.P.Pinned("in", 4*2*2)
		out := g.Conv2D("bad", in, nil, nil, 4, 8, 2, 2, 3, 3, 1, 1, 0, 0)
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "empty output")
		assert.Equal(t, in, out, "on failure the input tensor is handed back unchanged")
	})
}

func TestBuilder_DenseGEMV(t *testing.T) {
	w := fakeWeight(t, 8*4)
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 4)
		out := bg.denseGEMV("g", in, w, 4, 8)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_DENSE_GEMM, gprogram.VMOpCode(op.OpCode), "QuantFP32 GEMM lowers to the dense path")
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(4), op.DimM, "inDim (k)")
	assert.Equal(t, int32(8), op.DimN, "outDim (n)")
	assert.Equal(t, int32(1), op.DimK, "batch (m=1)")
}

func TestBuilder_ElementwiseAdd(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		a := bg.P.Pinned("a", 12)
		b := bg.P.Pinned("b", 12)
		out := bg.elementwiseAdd("add", a, b, 12)
		return [3]ggraph.TensorID{a, b, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_ELEMENTWISE_ADD, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(12), op.DimM)
}

func TestBuilder_BiasAddNCHW(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		in := bg.P.Pinned("in", 3*4)
		bias := bg.P.Pinned("bias", 3)
		out := bg.biasAddNCHW("b", in, bias, 3, 4)
		return [3]ggraph.TensorID{in, bias, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_BIAS_ADD_NCHW, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(1), op.DimM, "batch")
	assert.Equal(t, int32(3), op.DimN, "channels")
	assert.Equal(t, int32(4), op.DimK, "spatial")
	assert.NotZero(t, op.Flags, "the per-channel vector lives in the activation pool")
}

func TestBuilder_AddBias(t *testing.T) {
	bias := fakeWeight(t, 5)
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 3*5)
		out := bg.AddBias("b", in, bias, 3, 5)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_ADD_BIAS, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(3), op.DimM)
	assert.Equal(t, int32(5), op.DimN)
}

// ==============================================================================
// Sampler blocks
// ==============================================================================

func TestBuilder_Upsample2D(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 4*3*3)
		out := bg.upsample2D("up", in, 4, 3, 3)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_UPSAMPLE_2_D, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(4), op.DimM)
	assert.Equal(t, int32(3), op.DimN)
	assert.Equal(t, int32(3), op.DimK)
	assert.Equal(t, uint32(2), op.Flags, "scale factor")
}

func TestBuilder_BuildDownsample2DBlock(t *testing.T) {
	blk := &Downsample2DBlock{Channels: 8, ConvW: fakeWeight(t, 8*8*9), ConvB: fakeWeight(t, 8)}
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 8*8*8)
		out := bg.BuildDownsample2DBlock("down", blk, in, 8, 8)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_CONV_2_D, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	kH, kW, sH, sW, pH, pW := gprogram.Conv2DUnpack(op.Flags)
	assert.Equal(t, [6]int32{3, 3, 2, 2, 1, 1}, [6]int32{kH, kW, sH, sW, pH, pW})
}

func TestBuilder_BuildUpsample2DBlock(t *testing.T) {
	blk := &Upsample2DBlock{Channels: 8, ConvW: fakeWeight(t, 8*8*9), ConvB: fakeWeight(t, 8)}
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		in := bg.P.Pinned("in", 8*4*4)
		return bg.BuildUpsample2DBlock("up", blk, in, 4, 4)
	})
	require.Len(t, prog.Ops(), 2)
	assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_UPSAMPLE_2_D, gprogram.OP_CONV_2_D}, opCodes(prog.Ops()))
	kH, kW, sH, sW, pH, pW := gprogram.Conv2DUnpack(prog.Ops()[1].Flags)
	assert.Equal(t, [6]int32{3, 3, 1, 1, 1, 1}, [6]int32{kH, kW, sH, sW, pH, pW})
}

// ==============================================================================
// BuildResNet2DBlock
// ==============================================================================

func TestBuilder_BuildResNet2DBlock(t *testing.T) {
	const h, w, embDim = 4, 4, 16

	t.Run("same channels, no temb: residual add over identity skip", func(t *testing.T) {
		blk := fakeResNet(t, 8, 8, embDim, false, false, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 8*h*w)
			return bg.BuildResNet2DBlock("res", blk, in, ggraph.INVALID_TENSOR, h, w)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_ELEMENTWISE_ADD,
		}, opCodes(prog.Ops()))
	})

	t.Run("with temb, no emb bias: BiasAddNCHW injects the conditioning", func(t *testing.T) {
		blk := fakeResNet(t, 8, 8, embDim, true, false, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 8*h*w)
			temb := bg.P.Pinned("temb", embDim)
			return bg.BuildResNet2DBlock("res", blk, in, temb, h, w)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_BIAS_ADD_NCHW,
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_ELEMENTWISE_ADD,
		}, opCodes(prog.Ops()))
	})

	t.Run("with temb AND emb bias: an extra AddBias precedes the injection", func(t *testing.T) {
		blk := fakeResNet(t, 8, 8, embDim, true, true, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 8*h*w)
			temb := bg.P.Pinned("temb", embDim)
			return bg.BuildResNet2DBlock("res", blk, in, temb, h, w)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS, gprogram.OP_BIAS_ADD_NCHW,
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_ELEMENTWISE_ADD,
		}, opCodes(prog.Ops()))
	})

	t.Run("channel change with a skip conv: an extra 1x1 conv feeds the residual", func(t *testing.T) {
		blk := fakeResNet(t, 8, 16, embDim, true, false, true)
		prog, g, out := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 8*h*w)
			temb := bg.P.Pinned("temb", embDim)
			return bg.BuildResNet2DBlock("res", blk, in, temb, h, w)
		})
		ops := prog.Ops()
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_BIAS_ADD_NCHW,
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_CONV_2_D,
			gprogram.OP_ELEMENTWISE_ADD,
		}, opCodes(ops))
		lastConv := ops[len(ops)-2]
		kH, kW, sH, sW, pH, pW := gprogram.Conv2DUnpack(lastConv.Flags)
		assert.Equal(t, [6]int32{1, 1, 1, 1, 0, 0}, [6]int32{kH, kW, sH, sW, pH, pW}, "skip conv is a plain 1x1 projection")
		assert.Equal(t, g.P.Offset(out), ops[len(ops)-1].OutOffset)
	})

	t.Run("channel change with NO skip conv: the residual add is silently omitted", func(t *testing.T) {
		blk := fakeResNet(t, 8, 16, embDim, false, false, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 8*h*w)
			return bg.BuildResNet2DBlock("res", blk, in, ggraph.INVALID_TENSOR, h, w)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
			gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
		}, opCodes(prog.Ops()), "no residual add: the shapes would not even match")
	})
}

// ==============================================================================
// layerNorm, Matmul, GeGLU, slice, BuildFeedForward
// ==============================================================================

func TestBuilder_LayerNorm(t *testing.T) {
	t.Run("gamma and beta present", func(t *testing.T) {
		gamma, beta := fakeWeight(t, 8), fakeWeight(t, 8)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", 3*8)
			out := bg.layerNorm("ln", in, gamma, beta, 3, 8)
			return [2]ggraph.TensorID{in, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_LAYER_NORM, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
		assert.Equal(t, int32(8), op.DimM, "dim")
		assert.Equal(t, int32(3), op.DimK, "rows")
		assert.NotZero(t, op.InBOffset)
		assert.NotZero(t, op.AuxOffset)
	})

	t.Run("nil gamma/beta resolve to the shared zero block, not offset 0", func(t *testing.T) {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 3*8)
			return bg.layerNorm("ln", in, nil, nil, 3, 8)
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.NotZero(t, op.InBOffset)
		assert.NotZero(t, op.AuxOffset)
	})
}

func TestBuilder_Matmul(t *testing.T) {
	w := fakeWeight(t, 8*4)
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 3*4)
		out := bg.Matmul("m", in, w, 3, 4, 8)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_DENSE_GEMM, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(4), op.DimM, "k")
	assert.Equal(t, int32(8), op.DimN, "n")
	assert.Equal(t, int32(3), op.DimK, "m (batch)")
}

func TestBuilder_GeGLU(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		gate := bg.P.Pinned("gate", 6)
		up := bg.P.Pinned("up", 6)
		out := bg.GeGLU("glu", gate, up, 6)
		return [3]ggraph.TensorID{gate, up, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_GE_GLU, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset, "gate operand travels in InA")
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset, "up operand travels in InB")
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(6), op.DimM)
}

func TestBuilder_Slice(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 3*10)
		out := bg.slice("sl", in, 3, 10, 2, 4)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SLICE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(3), op.DimM, "outerDim")
	assert.Equal(t, int32(10), op.DimN, "innerDim")
	assert.Equal(t, int32(2), op.DimK, "start")
	assert.Equal(t, uint32(4), op.Pad[0], "length")

	t.Run("out-of-range geometry is caught by ProgramBuilder at Build(), not by Builder.Err", func(t *testing.T) {
		g := NewBuilder()
		body := func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", 3*10)
			return bg.slice("bad", in, 3, 10, 8, 5)
		}
		body(g)
		require.NoError(t, g.Err(), "measure pass never touches KB")
		require.NoError(t, g.P.Plan())
		g.KB = gprogram.NewProgramBuilder()
		g.P.BeginEmit()
		body(g)
		require.NoError(t, g.Err(), "slice() does not surface the ProgramBuilder's own validation error")
		_, err := g.KB.Build()
		assert.Error(t, err, "the failure only appears when the emitted program is built")
	})
}

func TestBuilder_BuildFeedForward(t *testing.T) {
	const tokens, dim, inner = 4, 8, 16

	t.Run("plain SiLU path", func(t *testing.T) {
		ff := &FeedForward{Dim: dim, InnerDim: inner, IsGeGLU: false,
			GateWeight: fakeWeight(t, inner*dim), GateBias: fakeWeight(t, inner),
			OutWeight: fakeWeight(t, dim*inner), OutBias: fakeWeight(t, dim),
		}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", tokens*dim)
			return bg.BuildFeedForward("ff", ff, in, tokens)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
		}, opCodes(prog.Ops()))
	})

	t.Run("GeGLU path: up is sliced first, gate second, but GeGLU is called (gate, up)", func(t *testing.T) {
		gateW := fakeWeight(t, inner*2*dim)
		downW := fakeWeight(t, dim*inner)
		ff := &FeedForward{Dim: dim, InnerDim: inner, IsGeGLU: true,
			GateWeight: gateW, OutWeight: downW,
		}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", tokens*dim)
			return bg.BuildFeedForward("ff", ff, in, tokens)
		})
		ops := prog.Ops()
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_DENSE_GEMM, gprogram.OP_SLICE, gprogram.OP_SLICE, gprogram.OP_GE_GLU, gprogram.OP_DENSE_GEMM,
		}, opCodes(ops), "no bias on either projection here")

		sliceUp, sliceGate, geglu := ops[1], ops[2], ops[3]
		assert.Equal(t, int32(0), sliceUp.DimK, "up is the FIRST half")
		assert.Equal(t, int32(inner), sliceGate.DimK, "gate is the SECOND half")
		assert.Equal(t, geglu.InAOffset, sliceGate.OutOffset, "GeGLU's gate operand is the gate slice")
		assert.Equal(t, geglu.InBOffset, sliceUp.OutOffset, "GeGLU's up operand is the up slice")
	})
}

// ==============================================================================
// matmulActBInto, TransposePermute, softmax helpers
// ==============================================================================

func TestBuilder_MatmulActBInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		a := bg.P.Pinned("a", 3*4)
		b := bg.P.Pinned("b", 5*4)
		out := bg.P.Pinned("out", 3*5)
		bg.matmulActBInto("mm", a, b, out, 3, 4, 5)
		return [3]ggraph.TensorID{a, b, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_DENSE_GEMM, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset, "B is a computed tensor, not a packed weight")
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(4), op.DimM, "k")
	assert.Equal(t, int32(5), op.DimN, "n")
	assert.Equal(t, int32(3), op.DimK, "m")
	assert.Equal(t, uint32(gprogram.QUANT_FP_32)|gprogram.GEMM_B_IN_ACT_POOL_BIT, op.Flags)
}

func TestBuilder_TransposePermute(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 2*3*4)
		out := bg.TransposePermute("tp", in, []int{2, 3, 4}, []int{0, 2, 1})
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
}

func TestBuilder_SoftmaxRowsInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 4*8)
		out := bg.P.Pinned("out", 4*8)
		bg.softmaxRowsInto("sm", in, out, 4, 8, 0.5)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SOFTMAX_ROWS, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(4), op.DimM)
	assert.Equal(t, int32(8), op.DimN)
	assert.Equal(t, float32(0.5), op.ScalarParam1)
	assert.Zero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
}

func TestBuilder_SoftmaxRowsCausalInto(t *testing.T) {
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		in := bg.P.Pinned("in", 4*8)
		out := bg.P.Pinned("out", 4*8)
		bg.softmaxRowsCausalInto("sm", in, out, 4, 8, 3, 0.5)
		return out
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SOFTMAX_ROWS, gprogram.VMOpCode(op.OpCode))
	assert.NotZero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
	assert.Equal(t, uint32(3), op.Pad[0], "rowOffset")
}

// ==============================================================================
// BuildAttention / BuildAttentionMasked
// ==============================================================================

func TestBuilder_BuildAttention(t *testing.T) {
	const seqLen, embDim, heads = 6, 8, 2
	headDim := embDim / heads
	w := fakeAttnWeights(t, embDim, embDim, true)
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		in := bg.P.Pinned("in", seqLen*embDim)
		return bg.BuildAttention("sa", w, in, in, seqLen, seqLen, embDim, embDim, heads, headDim)
	})
	for _, op := range prog.Ops() {
		if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
			assert.Zero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
		}
	}
	assert.Equal(t, heads, countOp(prog.Ops(), gprogram.OP_SOFTMAX_ROWS))
}

func TestBuilder_BuildAttentionMasked(t *testing.T) {
	t.Run("self-attention, single chunk, causal off", func(t *testing.T) {
		const seqLen, embDim, heads = 6, 8, 2
		headDim := embDim / heads
		w := fakeAttnWeights(t, embDim, embDim, true)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", seqLen*embDim)
			out := bg.BuildAttentionMasked("sa", w, in, in, seqLen, seqLen, embDim, embDim, heads, headDim, false)
			return [2]ggraph.TensorID{in, out}
		})
		ops := prog.Ops()
		want := []gprogram.VMOpCode{
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
			gprogram.OP_TRANSPOSE_PERMUTE, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.OP_TRANSPOSE_PERMUTE,
		}
		for h := 0; h < heads; h++ {
			want = append(want, gprogram.OP_DENSE_GEMM, gprogram.OP_SOFTMAX_ROWS, gprogram.OP_DENSE_GEMM)
		}
		want = append(want, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS)
		assert.Equal(t, want, opCodes(ops))
		assert.Equal(t, g.P.Offset(ids[1]), ops[len(ops)-1].OutOffset)

		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				wantScale := float32(1.0 / math.Sqrt(float64(headDim)))
				assert.InDelta(t, wantScale, op.ScalarParam1, 1e-6)
			}
		}
	})

	t.Run("no biases: the AddBias ops for Q/K/V/out disappear", func(t *testing.T) {
		const seqLen, embDim, heads = 6, 8, 2
		headDim := embDim / heads
		w := fakeAttnWeights(t, embDim, embDim, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", seqLen*embDim)
			return bg.BuildAttentionMasked("sa", w, in, in, seqLen, seqLen, embDim, embDim, heads, headDim, false)
		})
		assert.Zero(t, countOp(prog.Ops(), gprogram.OP_ADD_BIAS))
	})

	t.Run("cross-attention: different seqLenKV/contextDim", func(t *testing.T) {
		const seqLenQ, seqLenKV, embDim, contextDim, heads = 5, 3, 8, 6, 2
		headDim := embDim / heads
		w := fakeAttnWeights(t, embDim, contextDim, true)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			q := bg.P.Pinned("q", seqLenQ*embDim)
			kv := bg.P.Pinned("kv", seqLenKV*contextDim)
			out := bg.BuildAttentionMasked("ca", w, q, kv, seqLenQ, seqLenKV, embDim, contextDim, heads, headDim, false)
			return [2]ggraph.TensorID{q, out}
		})
		require.NotEmpty(t, prog.Ops())
		kProj := prog.Ops()[2]
		assert.Equal(t, g.P.Offset(ids[0]), prog.Ops()[0].InAOffset, "Q projection reads from q")
		assert.NotEqual(t, g.P.Offset(ids[0]), kProj.InAOffset, "K projection reads from kv, not q")
		last := prog.Ops()[len(prog.Ops())-1]
		assert.Equal(t, g.P.Offset(ids[1]), last.OutOffset)
	})

	t.Run("headDim <= 0 derives embDim/numHeads", func(t *testing.T) {
		const seqLen, embDim, heads = 6, 8, 2
		w := fakeAttnWeights(t, embDim, embDim, false)
		progExplicit, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", seqLen*embDim)
			return bg.BuildAttentionMasked("sa", w, in, in, seqLen, seqLen, embDim, embDim, heads, embDim/heads, false)
		})
		w2 := fakeAttnWeights(t, embDim, embDim, false)
		progDefault, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", seqLen*embDim)
			return bg.BuildAttentionMasked("sa", w2, in, in, seqLen, seqLen, embDim, embDim, heads, 0, false)
		})
		assert.Equal(t, opCodes(progExplicit.Ops()), opCodes(progDefault.Ops()))
	})

	t.Run("causal masking selects SoftmaxRowsCausal with the right rowOffset per chunk", func(t *testing.T) {
		const seqLen, embDim, heads = 6, 8, 1
		headDim := embDim / heads
		w := fakeAttnWeights(t, embDim, embDim, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", seqLen*embDim)
			return bg.BuildAttentionMasked("clip", w, in, in, seqLen, seqLen, embDim, embDim, heads, headDim, true)
		})
		softmaxOps := 0
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.NotZero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
				assert.Equal(t, uint32(0), op.Pad[0], "single chunk starts at row 0")
				softmaxOps++
			}
		}
		assert.Equal(t, 1, softmaxOps)
	})

	t.Run("large seqLenQ is chunked at attnChunkRows, and each chunk's row count is exact", func(t *testing.T) {
		const seqLenQ, embDim, heads = 1500, 8, 1
		headDim := embDim / heads
		w := fakeAttnWeights(t, embDim, embDim, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", seqLenQ*embDim)
			return bg.BuildAttentionMasked("chunked", w, in, in, seqLenQ, seqLenQ, embDim, embDim, heads, headDim, true)
		})
		var qkRows, softmaxOffsets []int32
		for _, op := range prog.Ops() {
			switch gprogram.VMOpCode(op.OpCode) {
			case gprogram.OP_DENSE_GEMM:
				if op.Flags&gprogram.GEMM_B_IN_ACT_POOL_BIT != 0 && op.DimM == int32(headDim) && op.DimN == int32(seqLenQ) {
					qkRows = append(qkRows, op.DimK)
				}
			case gprogram.OP_SOFTMAX_ROWS:
				softmaxOffsets = append(softmaxOffsets, int32(op.Pad[0]))
			}
		}
		require.Len(t, qkRows, 2, "1500 rows at a 1024 chunk size needs exactly two chunks")
		assert.Equal(t, []int32{1024, 476}, qkRows)
		assert.Equal(t, []int32{0, 1024}, softmaxOffsets)
	})
}

func TestAttnWeightsFrom(t *testing.T) {
	newID := func() backend.DevicePtr { return bmocks.NewMockDevicePtr(t) }
	src := model.CrossAttentionWeights{
		QueryWeight: newID(), QueryBias: newID(),
		KeyWeight: newID(), KeyBias: newID(),
		ValueWeight: newID(), ValueBias: newID(),
		OutWeight: newID(), OutBias: newID(),
	}
	got := attnWeightsFrom(src)
	assert.Same(t, src.QueryWeight, got.QueryWeight)
	assert.Same(t, src.QueryBias, got.QueryBias)
	assert.Same(t, src.KeyWeight, got.KeyWeight)
	assert.Same(t, src.KeyBias, got.KeyBias)
	assert.Same(t, src.ValueWeight, got.ValueWeight)
	assert.Same(t, src.ValueBias, got.ValueBias)
	assert.Same(t, src.OutWeight, got.OutWeight)
	assert.Same(t, src.OutBias, got.OutBias)
}

// ==============================================================================
// BuildTransformerBlock / BuildSpatialTransformerBlock
// ==============================================================================

func TestBuilder_BuildTransformerBlock(t *testing.T) {
	const embDim, heads, headDim, ctxDim, innerDim, tokens, ctxLen = 8, 2, 4, 6, 16, 5, 3

	newTB := func(withContext bool, gate, down backend.DevicePtr) *TransformerBlock {
		tb := &TransformerBlock{Dim: embDim, NumHeads: heads, HeadDim: headDim, ContextDim: ctxDim, InnerDim: innerDim,
			Weights: model.TransformerBlockWeights{
				Norm1Weight: fakeWeight(t, embDim), Norm1Bias: fakeWeight(t, embDim),
				Attn1:       fakeCrossAttnWeights(t, embDim, embDim, false),
				Norm3Weight: fakeWeight(t, embDim), Norm3Bias: fakeWeight(t, embDim),
				FFN: model.FeedForwardWeights{GateWeight: gate, DownWeight: down},
			}}
		if withContext {
			tb.Weights.Norm2Weight = fakeWeight(t, embDim)
			tb.Weights.Norm2Bias = fakeWeight(t, embDim)
			tb.Weights.Attn2 = fakeCrossAttnWeights(t, embDim, ctxDim, false)
		}
		return tb
	}

	t.Run("no context: only self-attention and FFN residuals", func(t *testing.T) {
		gate, down := fakeWeight(t, 100), fakeWeight(t, 100)
		tb := newTB(false, gate, down)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", tokens*embDim)
			return bg.BuildTransformerBlock("tb", tb, in, ggraph.INVALID_TENSOR, tokens, ctxLen)
		})
		assert.Equal(t, 2, countOp(prog.Ops(), gprogram.OP_LAYER_NORM), "norm1 and norm3 only")
		assert.Equal(t, 2, countOp(prog.Ops(), gprogram.OP_ELEMENTWISE_ADD), "res1 and res3 only, no res2")
	})

	t.Run("with context: cross-attention adds a second LayerNorm+residual", func(t *testing.T) {
		gate, down := fakeWeight(t, 100), fakeWeight(t, 100)
		tb := newTB(true, gate, down)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", tokens*embDim)
			ctx := bg.P.Pinned("ctx", ctxLen*ctxDim)
			return bg.BuildTransformerBlock("tb", tb, in, ctx, tokens, ctxLen)
		})
		assert.Equal(t, 3, countOp(prog.Ops(), gprogram.OP_LAYER_NORM), "norm1, norm2, norm3")
		assert.Equal(t, 3, countOp(prog.Ops(), gprogram.OP_ELEMENTWISE_ADD), "res1, res2, res3")
	})

	t.Run("the feed-forward's OUT projection uses FFN.DownWeight, not FFN.UpWeight", func(t *testing.T) {
		gate, down := fakeWeight(t, 100), fakeWeight(t, 100)
		tb := newTB(false, gate, down)
		prog, g, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", tokens*embDim)
			return bg.BuildTransformerBlock("tb", tb, in, ggraph.INVALID_TENSOR, tokens, ctxLen)
		})
		ops := prog.Ops()
		lastLN := lastIndexOfOp(ops, gprogram.OP_LAYER_NORM)
		require.GreaterOrEqual(t, lastLN, 0)
		gateMatmul := ops[lastLN+1]
		gegluIdx := lastIndexOfOp(ops, gprogram.OP_GE_GLU)
		require.GreaterOrEqual(t, gegluIdx, 0)
		outMatmul := ops[gegluIdx+1]

		gateOff, err := g.W.Add("probe_gate", gate)
		require.NoError(t, err)
		downOff, err := g.W.Add("probe_down", down)
		require.NoError(t, err)

		assert.Equal(t, uint64(gateOff), gateMatmul.InBOffset)
		assert.Equal(t, uint64(downOff), outMatmul.InBOffset)
	})
}

func TestBuilder_BuildSpatialTransformerBlock(t *testing.T) {
	const channels, innerDim, heads, ctxDim, h, w, ctxLen = 8, 8, 2, 6, 3, 3, 77

	t.Run("wraps GroupNorm/proj/transformer/proj/residual around the flattened feature map", func(t *testing.T) {
		st := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, true)
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("in", channels*h*w)
			ctx := bg.P.Pinned("ctx", ctxLen*ctxDim)
			out := bg.BuildSpatialTransformerBlock("st", st, in, ctx, channels, h, w, ctxLen)
			return [2]ggraph.TensorID{in, out}
		})
		ops := prog.Ops()
		require.GreaterOrEqual(t, len(ops), 6)
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_GROUP_NORM, gprogram.OP_CONV_2_D, gprogram.OP_TRANSPOSE_PERMUTE},
			opCodes(ops[:3]))
		last3 := opCodes(ops[len(ops)-3:])
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_TRANSPOSE_PERMUTE, gprogram.OP_CONV_2_D, gprogram.OP_ELEMENTWISE_ADD}, last3)
		finalAdd := ops[len(ops)-1]
		assert.Equal(t, g.P.Offset(ids[0]), finalAdd.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), finalAdd.OutOffset)
	})

	t.Run("FFProjWeight/FFOutWeight feed the nested transformer's gate/down projections", func(t *testing.T) {
		st := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, false)
		prog, g, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", channels*h*w)
			return bg.BuildSpatialTransformerBlock("st", st, in, ggraph.INVALID_TENSOR, channels, h, w, ctxLen)
		})
		ops := prog.Ops()
		lastLN := lastIndexOfOp(ops, gprogram.OP_LAYER_NORM)
		require.GreaterOrEqual(t, lastLN, 0)
		gateMatmul := ops[lastLN+1]
		gegluIdx := lastIndexOfOp(ops, gprogram.OP_GE_GLU)
		require.GreaterOrEqual(t, gegluIdx, 0)
		outMatmul := ops[gegluIdx+1]

		gateOff, err := g.W.Add("probe_ffproj", st.Weights.FFProjWeight)
		require.NoError(t, err)
		downOff, err := g.W.Add("probe_ffout", st.Weights.FFOutWeight)
		require.NoError(t, err)
		assert.Equal(t, uint64(gateOff), gateMatmul.InBOffset)
		assert.Equal(t, uint64(downOff), outMatmul.InBOffset)
	})

	t.Run("context == InvalidTensor skips cross-attention (one fewer LayerNorm)", func(t *testing.T) {
		stWith := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, true)
		progWith, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", channels*h*w)
			ctx := bg.P.Pinned("ctx", ctxLen*ctxDim)
			return bg.BuildSpatialTransformerBlock("st", stWith, in, ctx, channels, h, w, ctxLen)
		})
		stWithout := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, false)
		progWithout, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", channels*h*w)
			return bg.BuildSpatialTransformerBlock("st", stWithout, in, ggraph.INVALID_TENSOR, channels, h, w, ctxLen)
		})
		assert.Equal(t, countOp(progWith.Ops(), gprogram.OP_LAYER_NORM)-1, countOp(progWithout.Ops(), gprogram.OP_LAYER_NORM))
	})

	t.Run("every extra block runs in sequence: three LayerNorms and one GEGLU per block", scenarioSpatialTransformerDepth)
}

// ==============================================================================
// CopyInto / ConcatChannels
// ==============================================================================

func TestBuilder_CopyInto(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		src := bg.P.Pinned("src", 6)
		dst := bg.P.Pinned("dst", 6)
		bg.CopyInto("copy", src, dst, 6)
		return [2]ggraph.TensorID{src, dst}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SLICE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(1), op.DimM, "outerDim")
	assert.Equal(t, int32(6), op.DimN, "innerDim")
	assert.Equal(t, int32(0), op.DimK, "start")
	assert.Equal(t, uint32(6), op.Pad[0], "length")
}

func TestBuilder_ConcatChannels(t *testing.T) {
	const aC, bC, h, w = 3, 5, 2, 2
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		a := bg.P.Pinned("a", aC*h*w)
		b := bg.P.Pinned("b", bC*h*w)
		out := bg.ConcatChannels("cat", a, b, aC, bC, h, w)
		return [3]ggraph.TensorID{a, b, out}
	})
	require.Len(t, prog.Ops(), 2)
	assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_SLICE, gprogram.OP_SLICE}, opCodes(prog.Ops()))

	outOff := g.P.Offset(ids[2])
	copyA, copyB := prog.Ops()[0], prog.Ops()[1]
	assert.Equal(t, g.P.Offset(ids[0]), copyA.InAOffset)
	assert.Equal(t, outOff, copyA.OutOffset, "a lands at the concat's first half")
	assert.Equal(t, g.P.Offset(ids[1]), copyB.InAOffset)
	assert.Equal(t, outOff+uint64(aC*h*w), copyB.OutOffset, "b lands right after a's channels")
}

// ==============================================================================
// BuildTimeEmbedding
// ==============================================================================

func TestBuilder_BuildTimeEmbedding(t *testing.T) {
	t.Run("unresolved projection weights: the raw sinusoid passes through untouched", func(t *testing.T) {
		r := &UNetWeights{}
		prog, _, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			sinus := bg.P.Pinned("sinus", 320)
			out := bg.BuildTimeEmbedding(r, sinus, 320, 1280)
			return [2]ggraph.TensorID{sinus, out}
		})
		assert.Empty(t, prog.Ops())
		assert.Equal(t, ids[0], ids[1], "the sinusoid tensor itself is returned unchanged")
	})

	t.Run("resolved weights: Linear -> SiLU -> Linear, with optional biases", func(t *testing.T) {
		r := &UNetWeights{
			TimeEmbed0W: fakeWeight(t, 1280*320), TimeEmbed0B: fakeWeight(t, 1280),
			TimeEmbed2W: fakeWeight(t, 1280*1280), TimeEmbed2B: fakeWeight(t, 1280),
		}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			sinus := bg.P.Pinned("sinus", 320)
			return bg.BuildTimeEmbedding(r, sinus, 320, 1280)
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
		}, opCodes(prog.Ops()))
	})

	t.Run("resolved weights, no biases", func(t *testing.T) {
		r := &UNetWeights{
			TimeEmbed0W: fakeWeight(t, 1280*320),
			TimeEmbed2W: fakeWeight(t, 1280*1280),
		}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			sinus := bg.P.Pinned("sinus", 320)
			return bg.BuildTimeEmbedding(r, sinus, 320, 1280)
		})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_DENSE_GEMM, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM}, opCodes(prog.Ops()))
	})
}

// ==============================================================================
// BuildUNet
// ==============================================================================

func TestBuilder_BuildUNet(t *testing.T) {
	const h, w, latentC, embDim = 4, 4, 4, 320

	minimalWeights := func() *UNetWeights {
		return &UNetWeights{
			ConvInW: fakeWeight(t, embDim*latentC*9), ConvInB: fakeWeight(t, embDim),
			OutNormW: fakeWeight(t, embDim), OutNormB: fakeWeight(t, embDim),
			OutConvW: fakeWeight(t, latentC*embDim*9), OutConvB: fakeWeight(t, latentC),
		}
	}
	convInOnlyWeights := func() *UNetWeights {
		return &UNetWeights{ConvInW: fakeWeight(t, embDim*latentC*9), ConvInB: fakeWeight(t, embDim)}
	}

	t.Run("no input/mid/output blocks: conv_in -> tail only", func(t *testing.T) {
		r := minimalWeights()
		prog, _, id := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", embDim)
			out, err := bg.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_CONV_2_D, gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D,
		}, opCodes(prog.Ops()))
		require.NotEqual(t, ggraph.INVALID_TENSOR, id)
	})

	t.Run("a mid block with resolved weights is included; the tail still closes it off", func(t *testing.T) {
		r := minimalWeights()
		r.MidResBlock0 = *fakeResNet(t, embDim, embDim, embDim, false, false, false)
		r.MidSTBlock1 = *fakeSpatialTransformer(t, embDim, embDim, 4, 64, false)
		r.MidResBlock2 = *fakeResNet(t, embDim, embDim, embDim, false, false, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", embDim)
			out, err := bg.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		ops := prog.Ops()
		assert.Equal(t, gprogram.OP_CONV_2_D, gprogram.VMOpCode(ops[0].OpCode), "conv_in")
		last3 := opCodes(ops[len(ops)-3:])
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_GROUP_NORM, gprogram.OP_SI_LU, gprogram.OP_CONV_2_D}, last3)
		assert.Greater(t, len(ops), 4, "the mid block contributed real ops")
	})

	t.Run("input blocks: downsample changes resolution, resnet+transformer does not", func(t *testing.T) {
		r := minimalWeights()
		r.InputBlocks = []UNetInputBlockConfig{
			{Index: 0, InChannels: embDim, OutChannels: embDim, IsDownsample: false, HasTransformer: true},
			{Index: 1, InChannels: embDim, OutChannels: embDim, IsDownsample: true},
		}
		r.InputResBlocks = []ResNet2DBlock{*fakeResNet(t, embDim, embDim, embDim, false, false, false), {}}
		r.InputSTBlocks = []SpatialTransformerBlock{*fakeSpatialTransformer(t, embDim, embDim, 4, 64, false), {}}
		r.InputDownsampleW = []backend.DevicePtr{nil, fakeWeight(t, embDim*embDim*9)}
		r.InputDownsampleB = []backend.DevicePtr{nil, fakeWeight(t, embDim)}

		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", embDim)
			out, err := bg.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, 0, countOp(prog.Ops(), gprogram.OP_UPSAMPLE_2_D), "sanity: no upsamples on the input side")
		found := false
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_CONV_2_D {
				kH, _, sH, _, _, _ := gprogram.Conv2DUnpack(op.Flags)
				if kH == 3 && sH == 2 {
					found = true
				}
			}
		}
		assert.True(t, found, "the downsample's stride-2 conv must appear somewhere in the program")
	})

	t.Run("skip stack exhausted: an extra output block with nothing left to pop is an error", func(t *testing.T) {
		r := convInOnlyWeights()
		r.OutputBlocks = []UNetOutputBlockConfig{
			{Index: 0, InChannels: embDim, SkipChannels: embDim, OutChannels: embDim, HasResBlock: true},
			{Index: 1, InChannels: embDim, SkipChannels: embDim, OutChannels: embDim, HasResBlock: true},
		}
		r.OutputResBlocks = []ResNet2DBlock{
			*fakeResNet(t, 2*embDim, embDim, embDim, false, false, false),
			{},
		}
		g := NewBuilder()
		latents := g.P.Pinned("latents", latentC*h*w)
		sinus := g.P.Pinned("sinus", embDim)
		_, err := g.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "skip stack empty")
	})

	t.Run("skip channel mismatch is rejected immediately", func(t *testing.T) {
		r := convInOnlyWeights()
		r.OutputBlocks = []UNetOutputBlockConfig{
			{Index: 0, InChannels: embDim, SkipChannels: embDim * 2, OutChannels: embDim, HasResBlock: true},
		}
		r.OutputResBlocks = []ResNet2DBlock{{}}
		g := NewBuilder()
		latents := g.P.Pinned("latents", latentC*h*w)
		sinus := g.P.Pinned("sinus", embDim)
		_, err := g.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "skip channels")
	})

	t.Run("skip spatial mismatch is rejected", func(t *testing.T) {
		r := convInOnlyWeights()
		r.InputBlocks = []UNetInputBlockConfig{{Index: 0, InChannels: embDim, OutChannels: embDim, IsDownsample: true}}
		r.InputDownsampleW = []backend.DevicePtr{fakeWeight(t, embDim*embDim*9)}
		r.InputDownsampleB = []backend.DevicePtr{fakeWeight(t, embDim)}
		r.OutputBlocks = []UNetOutputBlockConfig{
			{Index: 0, InChannels: 2 * embDim, SkipChannels: embDim, OutChannels: embDim, HasResBlock: true},
			{Index: 1, InChannels: 2 * embDim, SkipChannels: embDim, OutChannels: embDim, HasResBlock: true},
		}
		r.OutputResBlocks = []ResNet2DBlock{
			*fakeResNet(t, 2*embDim, embDim, embDim, false, false, false),
			{},
		}
		g := NewBuilder()
		latents := g.P.Pinned("latents", latentC*h*w)
		sinus := g.P.Pinned("sinus", embDim)
		_, err := g.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "is")
		assert.Contains(t, err.Error(), "want")
	})

	t.Run("tembDirect bypasses the sinusoid MLP entirely", func(t *testing.T) {
		r := minimalWeights()
		r.InputBlocks = []UNetInputBlockConfig{{Index: 0, InChannels: embDim, OutChannels: embDim}}
		r.InputResBlocks = []ResNet2DBlock{*fakeResNet(t, embDim, embDim, embDim, true, false, false)}
		r.InputSTBlocks = []SpatialTransformerBlock{{}}
		prog, g, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			tembDirect := bg.P.Pinned("tembDirect", embDim)
			out, err := bg.BuildUNet(r, latents, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, tembDirect, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		require.Zero(t, countOp(prog.Ops(), gprogram.OP_DENSE_GEMM)-1, "only the resnet's own temb projection GEMM, no time-embedding MLP")
		_ = g
	})
}

// ==============================================================================
// maxInt
// ==============================================================================

func TestMaxInt(t *testing.T) {
	assert.Equal(t, 5, maxInt(5, 3))
	assert.Equal(t, 5, maxInt(3, 5))
	assert.Equal(t, 5, maxInt(5, 5))
	assert.Equal(t, -1, maxInt(-1, -2))
}

// ==============================================================================
// VAE decoder helpers: scale, clamp, biasAddNCHWWeight, buildVAEMidAttention
// ==============================================================================

func TestBuilder_Scale(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 10)
		out := bg.scale("s", in, 10, 0.5)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_SCALE, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(10), op.DimM)
	assert.Equal(t, float32(0.5), op.ScalarParam1)
}

func TestBuilder_Clamp(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 10)
		out := bg.clamp("c", in, 10, 0, 1)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_CLAMP, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, float32(0), op.ScalarParam1)
	assert.Equal(t, float32(1), op.ScalarParam2)
}

func TestBuilder_BiasAddNCHWWeight(t *testing.T) {
	bias := fakeWeight(t, 3)
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 3*4)
		out := bg.biasAddNCHWWeight("b", in, bias, 3, 4)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_BIAS_ADD_NCHW, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Zero(t, op.Flags, "the bias comes from the WEIGHTS pool here, unlike biasAddNCHW")
}

func TestBuilder_BuildVAEMidAttention(t *testing.T) {
	const channels, h, w = 8, 4, 4
	r := &VAEWeights{
		MidNormW: fakeWeight(t, channels), MidNormB: fakeWeight(t, channels),
		MidQW: fakeWeight(t, channels*channels), MidQB: fakeWeight(t, channels),
		MidKW: fakeWeight(t, channels*channels), MidKB: fakeWeight(t, channels),
		MidVW: fakeWeight(t, channels*channels), MidVB: fakeWeight(t, channels),
		MidOutW: fakeWeight(t, channels*channels), MidOutB: fakeWeight(t, channels),
	}
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", channels*h*w)
		out := bg.buildVAEMidAttention("mid", r, in, channels, h, w)
		return [2]ggraph.TensorID{in, out}
	})
	ops := prog.Ops()
	assert.Equal(t, gprogram.OP_GROUP_NORM, gprogram.VMOpCode(ops[0].OpCode))
	assert.Equal(t, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.VMOpCode(ops[1].OpCode))
	last := ops[len(ops)-1]
	assert.Equal(t, gprogram.OP_ELEMENTWISE_ADD, gprogram.VMOpCode(last.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), last.InAOffset, "residual against the block's own input")
	assert.Equal(t, g.P.Offset(ids[1]), last.OutOffset)
	for _, op := range ops {
		if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
			assert.InDelta(t, 1.0/math.Sqrt(float64(channels)), op.ScalarParam1, 1e-6)
		}
	}
}

// ==============================================================================
// BuildVAEDecoder / BuildVAEDecoderUpTo
// ==============================================================================

func TestBuilder_BuildVAEDecoder(t *testing.T) {
	const latentC, latentH, latentW = 4, 2, 2
	r := &VAEWeights{
		PostQuantConvW: fakeWeight(t, latentC*latentC), PostQuantConvB: fakeWeight(t, latentC),
		ConvInW: fakeWeight(t, 512*latentC*9), ConvInB: fakeWeight(t, 512),
		MidResBlock1: *fakeResNet(t, 512, 512, 0, false, false, false),
		MidNormW:     fakeWeight(t, 512), MidNormB: fakeWeight(t, 512),
		MidQW: fakeWeight(t, 512*512), MidKW: fakeWeight(t, 512*512), MidVW: fakeWeight(t, 512*512),
		MidOutW:      fakeWeight(t, 512*512),
		MidResBlock2: *fakeResNet(t, 512, 512, 0, false, false, false),
		NormOutW:     fakeWeight(t, 128), NormOutB: fakeWeight(t, 128),
		ConvOutW: fakeWeight(t, 3*128*9), ConvOutB: fakeWeight(t, 3),
	}
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		latents := bg.P.Pinned("latents", latentC*latentH*latentW)
		out, err := bg.BuildVAEDecoder(r, latents, latentC, latentH, latentW, 1.0, nil, nil)
		require.NoError(t, err)
		return out
	})
	progUpTo, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		latents := bg.P.Pinned("latents", latentC*latentH*latentW)
		out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, nil, nil, VAE_STOP_NONE)
		require.NoError(t, err)
		return out
	})
	assert.Equal(t, opCodes(progUpTo.Ops()), opCodes(prog.Ops()), "BuildVAEDecoder is BuildVAEDecoderUpTo with VAEStopNone")
	assert.Equal(t, gprogram.OP_CLAMP, gprogram.VMOpCode(prog.Ops()[len(prog.Ops())-1].OpCode))
}

func TestBuilder_BuildVAEDecoderUpTo(t *testing.T) {
	const latentC, latentH, latentW = 4, 2, 2

	newWeights := func() *VAEWeights {
		return &VAEWeights{
			PostQuantConvW: fakeWeight(t, latentC*latentC), PostQuantConvB: fakeWeight(t, latentC),
			ConvInW: fakeWeight(t, 512*latentC*9), ConvInB: fakeWeight(t, 512),
			MidResBlock1: *fakeResNet(t, 512, 512, 0, false, false, false),
			MidNormW:     fakeWeight(t, 512), MidNormB: fakeWeight(t, 512),
			MidQW: fakeWeight(t, 512*512), MidKW: fakeWeight(t, 512*512), MidVW: fakeWeight(t, 512*512),
			MidOutW:      fakeWeight(t, 512*512),
			MidResBlock2: *fakeResNet(t, 512, 512, 0, false, false, false),
			NormOutW:     fakeWeight(t, 128), NormOutB: fakeWeight(t, 128),
			ConvOutW: fakeWeight(t, 3*128*9), ConvOutB: fakeWeight(t, 3),
		}
	}

	build := func(r *VAEWeights, stop VAEStopAfter) []gprogram.VMOpCode {
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, nil, nil, stop)
			require.NoError(t, err)
			return out
		})
		return opCodes(prog.Ops())
	}

	t.Run("VAEStopConvIn: rescale + two convs, nothing more", func(t *testing.T) {
		ops := build(newWeights(), VAE_STOP_CONV_IN)
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_SCALE, gprogram.OP_CONV_2_D, gprogram.OP_CONV_2_D}, ops)
	})

	t.Run("stop points truncate monotonically: ConvIn < MidRes1 < MidAttn < Mid < None", func(t *testing.T) {
		convIn := len(build(newWeights(), VAE_STOP_CONV_IN))
		midRes1 := len(build(newWeights(), VAE_STOP_MID_RES_1))
		midAttn := len(build(newWeights(), VAE_STOP_MID_ATTN))
		mid := len(build(newWeights(), VAE_STOP_MID))
		none := len(build(newWeights(), VAE_STOP_NONE))
		assert.Less(t, convIn, midRes1)
		assert.Less(t, midRes1, midAttn)
		assert.Less(t, midAttn, mid)
		assert.Less(t, mid, none)
	})

	t.Run("optional per-stage ResNet blocks are skipped when unresolved", func(t *testing.T) {
		r := newWeights()
		r.UpResBlock0 = []ResNet2DBlock{{Weights: model.ResNet2DWeights{}}}
		stages := []VAEUpStage{{InC: 512, OutC: 512, HasUp: false}}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, stages, nil, VAE_STOP_NONE)
			require.NoError(t, err)
			return out
		})
		baseline, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(newWeights(), latents, latentC, latentH, latentW, 1.0, nil, nil, VAE_STOP_NONE)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, opCodes(baseline.Ops()), opCodes(prog.Ops()), "an unresolved stage ResNet block contributes zero ops")
	})

	t.Run("HasUp with a resolved conv emits Upsample then Conv2D; without one, only Upsample", func(t *testing.T) {
		const tailLen = 5
		midLen := len(build(newWeights(), VAE_STOP_MID))

		stageOps := func(r *VAEWeights, stages []VAEUpStage) []gprogram.VMOpCode {
			prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
				latents := bg.P.Pinned("latents", latentC*latentH*latentW)
				out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, stages, nil, VAE_STOP_NONE)
				require.NoError(t, err)
				return out
			})
			ops := opCodes(prog.Ops())
			return ops[midLen : len(ops)-tailLen]
		}

		rWithConv := newWeights()
		rWithConv.UpConvW = []backend.DevicePtr{fakeWeight(t, 512*512*9)}
		rWithConv.UpConvB = []backend.DevicePtr{fakeWeight(t, 512)}
		withConv := stageOps(rWithConv, []VAEUpStage{{InC: 512, OutC: 512, HasUp: true}})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_UPSAMPLE_2_D, gprogram.OP_CONV_2_D}, withConv)

		rNoConv := newWeights()
		noConv := stageOps(rNoConv, []VAEUpStage{{InC: 512, OutC: 512, HasUp: true}})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_UPSAMPLE_2_D}, noConv)
	})

	t.Run("bias05 nil skips biasAddNCHWWeight; present adds it before the final clamp", func(t *testing.T) {
		withoutBias := build(newWeights(), VAE_STOP_NONE)
		assert.Equal(t, gprogram.OP_CLAMP, withoutBias[len(withoutBias)-1])
		assert.NotEqual(t, gprogram.OP_BIAS_ADD_NCHW, withoutBias[len(withoutBias)-2])

		r := newWeights()
		bias := fakeWeight(t, 3)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, nil, bias, VAE_STOP_NONE)
			require.NoError(t, err)
			return out
		})
		ops := opCodes(prog.Ops())
		assert.Equal(t, gprogram.OP_CLAMP, ops[len(ops)-1])
		assert.Equal(t, gprogram.OP_BIAS_ADD_NCHW, ops[len(ops)-2])
	})

	t.Run("a latent shift is added per channel after the rescale and before the convolutions", func(t *testing.T) {
		r := newWeights()
		r.LatentShift = fakeWeight(t, latentC)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 2.5, nil, nil, VAE_STOP_CONV_IN)
			require.NoError(t, err)
			return out
		})
		ops := prog.Ops()
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_SCALE, gprogram.OP_BIAS_ADD_NCHW, gprogram.OP_CONV_2_D, gprogram.OP_CONV_2_D}, opCodes(ops))
		assert.Equal(t, float32(2.5), ops[0].ScalarParam1, "z = latents / scale + shift")
		shift := ops[1]
		assert.Equal(t, ops[0].OutOffset, shift.InAOffset, "the shift reads the rescaled latents")
		assert.Equal(t, [3]int32{1, latentC, latentH * latentW}, [3]int32{shift.DimM, shift.DimN, shift.DimK}, "one bias per latent channel")
		assert.Zero(t, shift.Flags&gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, "the shift vector is a weight")
	})

	t.Run("a VAE without post_quant_conv skips it instead of multiplying by zeros", func(t *testing.T) {
		r := newWeights()
		r.PostQuantConvW, r.PostQuantConvB = nil, nil
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, latentC, latentH, latentW, 1.0, nil, nil, VAE_STOP_CONV_IN)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_SCALE, gprogram.OP_CONV_2_D}, opCodes(prog.Ops()), "rescale then conv_in only")
	})

	t.Run("16-channel latents feed conv_in with 16 input channels", func(t *testing.T) {
		const c16 = 16
		r := newWeights()
		r.PostQuantConvW, r.PostQuantConvB = nil, nil
		r.ConvInW = fakeWeight(t, 512*c16*9)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", c16*latentH*latentW)
			out, err := bg.BuildVAEDecoderUpTo(r, latents, c16, latentH, latentW, 1.0, nil, nil, VAE_STOP_CONV_IN)
			require.NoError(t, err)
			return out
		})
		convIn := prog.Ops()[len(prog.Ops())-1]
		assert.Equal(t, int32(c16), convIn.DimM, "input channels")
		assert.Equal(t, float32(512), convIn.ScalarParam2, "output channels")
	})
}

// ==============================================================================
// BuildCLIPTextEncoder / idx
// ==============================================================================

func TestIdx(t *testing.T) {
	p0, p1 := bmocks.NewMockDevicePtr(t), bmocks.NewMockDevicePtr(t)
	s := []backend.DevicePtr{p0, p1}
	assert.Same(t, p0, idx(s, 0))
	assert.Same(t, p1, idx(s, 1))
	assert.Nil(t, idx(s, 2), "out of range yields nil, not a panic")
	assert.Nil(t, idx(nil, 0))
}

func TestBuilder_QuickGELU(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 8)
		out := bg.quickGELU("g", in, 8)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_QUICK_GELU, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, gprogram.QUICK_GELU_PLAIN_BIT, op.Flags)
}

func TestBuilder_BuildCLIPTextEncoder(t *testing.T) {
	const seqLen, embDim, mlpDim, heads = 6, 8, 16, 2

	newLayerWeights := func(n int, withBias bool) *CLIPWeights {
		r := &CLIPWeights{FinalNormW: fakeWeight(t, embDim), FinalNormB: fakeWeight(t, embDim)}
		for i := 0; i < n; i++ {
			r.LN1W = append(r.LN1W, fakeWeight(t, embDim))
			r.LN1B = append(r.LN1B, fakeWeight(t, embDim))
			r.QW = append(r.QW, fakeWeight(t, embDim*embDim))
			r.KW = append(r.KW, fakeWeight(t, embDim*embDim))
			r.VW = append(r.VW, fakeWeight(t, embDim*embDim))
			r.OutW = append(r.OutW, fakeWeight(t, embDim*embDim))
			r.LN2W = append(r.LN2W, fakeWeight(t, embDim))
			r.LN2B = append(r.LN2B, fakeWeight(t, embDim))
			r.MLP1W = append(r.MLP1W, fakeWeight(t, mlpDim*embDim))
			r.MLP2W = append(r.MLP2W, fakeWeight(t, embDim*mlpDim))
			if withBias {
				r.QB = append(r.QB, fakeWeight(t, embDim))
				r.KB = append(r.KB, fakeWeight(t, embDim))
				r.VB = append(r.VB, fakeWeight(t, embDim))
				r.OutB = append(r.OutB, fakeWeight(t, embDim))
				r.MLP1B = append(r.MLP1B, fakeWeight(t, mlpDim))
				r.MLP2B = append(r.MLP2B, fakeWeight(t, embDim))
			}
		}
		return r
	}

	t.Run("two full layers, then the final LayerNorm", func(t *testing.T) {
		r := newLayerWeights(2, true)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			out, err := bg.BuildCLIPTextEncoder(r, emb, seqLen, embDim, mlpDim, heads, 2)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, 5, countOp(prog.Ops(), gprogram.OP_LAYER_NORM), "2 layers x (ln1+ln2) + 1 final LayerNorm")
	})

	t.Run("causal masking is used for every layer's self-attention", func(t *testing.T) {
		r := newLayerWeights(1, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			out, err := bg.BuildCLIPTextEncoder(r, emb, seqLen, embDim, mlpDim, heads, 1)
			require.NoError(t, err)
			return out
		})
		found := false
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.NotZero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT)
				found = true
			}
		}
		assert.True(t, found)
	})

	t.Run("a ragged (partially resolved) weight slice breaks the loop early rather than panicking", func(t *testing.T) {
		r := newLayerWeights(2, false)
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			out, err := bg.BuildCLIPTextEncoder(r, emb, seqLen, embDim, mlpDim, heads, 5)
			require.NoError(t, err)
			return out
		})
		full := newLayerWeights(2, false)
		expected, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			out, err := bg.BuildCLIPTextEncoder(full, emb, seqLen, embDim, mlpDim, heads, 2)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, opCodes(expected.Ops()), opCodes(prog.Ops()))
	})

	t.Run("numLayers 0: only the final LayerNorm", func(t *testing.T) {
		r := &CLIPWeights{FinalNormW: fakeWeight(t, embDim), FinalNormB: fakeWeight(t, embDim)}
		prog, _, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			out, err := bg.BuildCLIPTextEncoder(r, emb, seqLen, embDim, mlpDim, heads, 0)
			require.NoError(t, err)
			return [2]ggraph.TensorID{emb, out}
		})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_LAYER_NORM}, opCodes(prog.Ops()))
		assert.NotEqual(t, ids[0], ids[1], "the final LayerNorm still produces a fresh output tensor")
	})
}

// ==============================================================================
// BuildProgram
// ==============================================================================

func TestBuildProgram(t *testing.T) {
	t.Run("success: measure -> Plan -> emit -> Build", func(t *testing.T) {
		g := ggraph.NewGraph(nil, nil)
		var in, out ggraph.TensorID
		prog, err := BuildProgram(g, func(bg *Builder) error {
			in = bg.P.Pinned("in", 8)
			out = bg.SiLU("act", in, 8)
			return nil
		})
		require.NoError(t, err)
		require.Len(t, prog.Ops(), 1)
		assert.Equal(t, gprogram.OP_SI_LU, gprogram.VMOpCode(prog.Ops()[0].OpCode))
		assert.Equal(t, g.Plan.Offset(in), prog.Ops()[0].InAOffset)
		assert.Equal(t, g.Plan.Offset(out), prog.Ops()[0].OutOffset)
	})

	t.Run("body's own error short-circuits before any measure-error wrapping", func(t *testing.T) {
		g := ggraph.NewGraph(nil, nil)
		sentinel := assert.AnError
		_, err := BuildProgram(g, func(bg *Builder) error { return sentinel })
		assert.Same(t, sentinel, err, "returned verbatim, not wrapped")
	})

	t.Run("a measure-pass failure is wrapped as a graph-measure error", func(t *testing.T) {
		g := ggraph.NewGraph(nil, nil)
		_, err := BuildProgram(g, func(bg *Builder) error {
			in := bg.P.Pinned("in", 4*2*2)
			bg.Conv2D("bad", in, nil, nil, 4, 8, 2, 2, 3, 3, 1, 1, 0, 0)
			return nil
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph measure")
	})

	t.Run("an emit-pass-only failure is wrapped as a graph-emit error", func(t *testing.T) {
		g := ggraph.NewGraph(nil, nil)
		calls := 0
		_, err := BuildProgram(g, func(bg *Builder) error {
			calls++
			in := bg.P.Pinned("in", 8)
			if calls == 1 {
				bg.SiLU("act", in, 8)
				return nil
			}
			bg.wOff("late_failure", nil)
			return nil
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph emit")
	})

	t.Run("a planning failure is wrapped as a graph-plan error", func(t *testing.T) {
		g := ggraph.NewGraph(nil, nil)
		_, err := BuildProgram(g, func(bg *Builder) error {
			parent := bg.P.Pinned("parent", 4)
			bg.P.SubView("bad_view", parent, 1_000_000, 4)
			return nil
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph plan")
	})
}

// ==============================================================================
// BuildCFG / BuildConcatDualEmb
// ==============================================================================

func TestBuilder_BuildCFG(t *testing.T) {
	t.Run("rescaleFactor <= 0: only CFGGuidance is emitted", func(t *testing.T) {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			cond := bg.P.Pinned("cond", 16)
			uncond := bg.P.Pinned("uncond", 16)
			out := bg.P.Pinned("out", 16)
			bg.BuildCFG(cond, uncond, out, 16, 7.5, 0)
			return [3]ggraph.TensorID{cond, uncond, out}
		})
		require.Len(t, prog.Ops(), 1)
		op := prog.Ops()[0]
		assert.Equal(t, gprogram.OP_CFG_GUIDANCE, gprogram.VMOpCode(op.OpCode))
		assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
		assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
		assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
		assert.Equal(t, int32(16), op.DimM)
		assert.Equal(t, float32(7.5), op.ScalarParam1)
	})

	t.Run("rescaleFactor > 0: CFGRescale follows CFGGuidance", func(t *testing.T) {
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			cond := bg.P.Pinned("cond", 16)
			uncond := bg.P.Pinned("uncond", 16)
			out := bg.P.Pinned("out", 16)
			bg.BuildCFG(cond, uncond, out, 16, 7.5, 0.7)
			return [3]ggraph.TensorID{cond, uncond, out}
		})
		require.Len(t, prog.Ops(), 2)
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_CFG_GUIDANCE, gprogram.OP_CFG_RESCALE}, opCodes(prog.Ops()))
		rescale := prog.Ops()[1]
		assert.Equal(t, g.P.Offset(ids[0]), rescale.InAOffset, "rescale reads back the conditional branch")
		assert.Equal(t, g.P.Offset(ids[2]), rescale.OutOffset)
		assert.Equal(t, float32(0.7), rescale.ScalarParam1)
	})
}

func TestBuilder_BuildConcatDualEmb(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
		a := bg.P.Pinned("a", 5*4)
		b := bg.P.Pinned("b", 5*6)
		out := bg.P.Pinned("out", 5*10)
		bg.BuildConcatDualEmb(a, b, out, 5, 4, 6)
		return [3]ggraph.TensorID{a, b, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_CONCAT_DUAL_EMB, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.InBOffset)
	assert.Equal(t, g.P.Offset(ids[2]), op.OutOffset)
	assert.Equal(t, int32(5), op.DimM)
	assert.Equal(t, int32(4), op.DimN)
	assert.Equal(t, int32(6), op.DimK)
}

// ==============================================================================
// ControlNet: buildEncoder, BuildControlNet, BuildUNetControlled
// ==============================================================================

// fakeControlNet is a ControlNet with one resnet input block (two skip
// connections) and a four-conv hint network that downsamples by 8.
func fakeControlNet(t *testing.T, withMid bool) *ControlNetWeights {
	t.Helper()
	const c = 320
	enc := &UNetWeights{
		ConvInW: fakeWeight(t, c*4*9), ConvInB: fakeWeight(t, c),
		InputBlocks:      []UNetInputBlockConfig{{Index: 1, InChannels: c, OutChannels: c}},
		InputResBlocks:   []ResNet2DBlock{*fakeResNet(t, c, c, 1280, false, false, false)},
		InputSTBlocks:    []SpatialTransformerBlock{{}},
		InputDownsampleW: []backend.DevicePtr{nil},
		InputDownsampleB: []backend.DevicePtr{nil},
	}
	if withMid {
		enc.MidResBlock0 = *fakeResNet(t, c, c, 1280, false, false, false)
		enc.MidSTBlock1 = *fakeSpatialTransformer(t, c, c, 8, 64, false)
		enc.MidResBlock2 = *fakeResNet(t, c, c, 1280, false, false, false)
	}
	return &ControlNetWeights{
		Enc: enc,
		Hint: []ControlHintConv{
			{W: fakeWeight(t, 16*3*9), B: fakeWeight(t, 16), InC: 3, OutC: 16, Stride: 1, Activate: true},
			{W: fakeWeight(t, 16*16*9), B: fakeWeight(t, 16), InC: 16, OutC: 16, Stride: 2, Activate: true},
			{W: fakeWeight(t, 32*16*9), B: fakeWeight(t, 32), InC: 16, OutC: 32, Stride: 2, Activate: true},
			{W: fakeWeight(t, c*32*9), B: fakeWeight(t, c), InC: 32, OutC: c, Stride: 2},
		},
		ZeroW: []backend.DevicePtr{fakeWeight(t, c*c), fakeWeight(t, c*c)},
		ZeroB: []backend.DevicePtr{fakeWeight(t, c), fakeWeight(t, c)},
		ZeroC: []int{c, c},
		MidW:  fakeWeight(t, c*c), MidB: fakeWeight(t, c),
	}
}

func TestBuilder_buildEncoder(t *testing.T) {
	const h, w, c = 4, 4, 320

	t.Run("no blocks: only the initial skip, resolution unchanged", func(t *testing.T) {
		r := &UNetWeights{}
		var skips []unetSkip
		var gotH, gotW int
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			feat := bg.P.Pinned("feat", c*h*w)
			temb := bg.P.Pinned("temb", 1280)
			out, sk, hh, ww := bg.buildEncoder("", r, feat, temb, ggraph.INVALID_TENSOR, h, w, 77)
			skips, gotH, gotW = sk, hh, ww
			return out
		})
		assert.Empty(t, prog.Ops())
		require.Len(t, skips, 1)
		assert.Equal(t, c, skips[0].channels)
		assert.Equal(t, [2]int{h, w}, [2]int{gotH, gotW})
	})

	t.Run("a resnet block adds a skip, a downsample halves the resolution and adds one", func(t *testing.T) {
		r := &UNetWeights{
			InputBlocks: []UNetInputBlockConfig{
				{Index: 1, InChannels: c, OutChannels: c},
				{Index: 2, InChannels: c, OutChannels: c, IsDownsample: true},
			},
			InputResBlocks:   []ResNet2DBlock{*fakeResNet(t, c, c, 1280, false, false, false), {}},
			InputSTBlocks:    []SpatialTransformerBlock{{}, {}},
			InputDownsampleW: []backend.DevicePtr{nil, fakeWeight(t, c*c*9)},
			InputDownsampleB: []backend.DevicePtr{nil, fakeWeight(t, c)},
		}
		var skips []unetSkip
		var gotH int
		runBuild(t, func(bg *Builder) ggraph.TensorID {
			feat := bg.P.Pinned("feat", c*h*w)
			temb := bg.P.Pinned("temb", 1280)
			out, sk, hh, _ := bg.buildEncoder("t.", r, feat, temb, ggraph.INVALID_TENSOR, h, w, 77)
			skips, gotH = sk, hh
			return out
		})
		require.Len(t, skips, 3)
		assert.Equal(t, h, skips[1].h)
		assert.Equal(t, h/2, skips[2].h)
		assert.Equal(t, h/2, gotH)
	})

	t.Run("a mid block is run when its weights exist", func(t *testing.T) {
		withMid := fakeControlNet(t, true).Enc
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			feat := bg.P.Pinned("feat", c*h*w)
			temb := bg.P.Pinned("temb", 1280)
			out, _, _, _ := bg.buildEncoder("", withMid, feat, temb, ggraph.INVALID_TENSOR, h, w, 77)
			return out
		})
		withoutMid := fakeControlNet(t, false).Enc
		progNo, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			feat := bg.P.Pinned("feat", c*h*w)
			temb := bg.P.Pinned("temb", 1280)
			out, _, _, _ := bg.buildEncoder("", withoutMid, feat, temb, ggraph.INVALID_TENSOR, h, w, 77)
			return out
		})
		assert.Greater(t, len(prog.Ops()), len(progNo.Ops()))
	})
}

func TestBuilder_BuildControlNet(t *testing.T) {
	const h, w, hintH, hintW = 2, 2, 16, 16
	build := func(t *testing.T, cw *ControlNetWeights, scale float32) (*gprogram.KernelProgram, *ControlResiduals) {
		t.Helper()
		prog, _, res := runBuild(t, func(bg *Builder) *ControlResiduals {
			latents := bg.P.Pinned("latents", 4*h*w)
			sinus := bg.P.Pinned("sinus", 320)
			hint := bg.P.Pinned("hint", 3*hintH*hintW)
			r, err := bg.BuildControlNet(cw, latents, sinus, ggraph.INVALID_TENSOR, hint, 4, h, w, hintH, hintW, 77, scale)
			require.NoError(t, err)
			return r
		})
		return prog, res
	}

	t.Run("one residual per skip connection plus the middle one", func(t *testing.T) {
		prog, res := build(t, fakeControlNet(t, true), 1)
		require.NotNil(t, res)
		assert.Len(t, res.Down, 2)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, res.Mid)
		// conv_in, 4 hint convs, 3 resnets x 2 convs, mid proj_in/proj_out, 3 zero convs
		assert.Equal(t, 1+4+6+2+3, countOp(prog.Ops(), gprogram.OP_CONV_2_D))
		assert.Equal(t, 0, countOp(prog.Ops(), gprogram.OP_SCALE), "scale 1 needs no scale op")
	})

	t.Run("a scale other than 1 multiplies every residual", func(t *testing.T) {
		prog, _ := build(t, fakeControlNet(t, false), 0.5)
		ops := prog.Ops()
		require.Equal(t, 3, countOp(ops, gprogram.OP_SCALE), "two skips and the middle output")
		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SCALE {
				assert.Equal(t, float32(0.5), op.ScalarParam1)
			}
		}
	})

	t.Run("the hint network has three stride-2 convolutions", func(t *testing.T) {
		prog, _ := build(t, fakeControlNet(t, false), 1)
		strided := 0
		for _, op := range prog.Ops() {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_CONV_2_D {
				kH, _, sH, _, _, _ := gprogram.Conv2DUnpack(op.Flags)
				if kH == 3 && sH == 2 {
					strided++
				}
			}
		}
		assert.Equal(t, 3, strided)
	})

	t.Run("invalid weights are rejected", func(t *testing.T) {
		try := func(mutate func(cw *ControlNetWeights), hh, ww int) error {
			g := NewBuilder()
			latents := g.P.Pinned("latents", 4*h*w)
			sinus := g.P.Pinned("sinus", 320)
			hint := g.P.Pinned("hint", 3*hh*ww)
			cw := fakeControlNet(t, false)
			mutate(cw)
			_, err := g.BuildControlNet(cw, latents, sinus, ggraph.INVALID_TENSOR, hint, 4, h, w, hh, ww, 77, 1)
			return err
		}
		_, err := NewBuilder().BuildControlNet(nil, 0, 0, 0, 0, 4, h, w, hintH, hintW, 77, 1)
		assert.ErrorContains(t, err, "no ControlNet weights")
		assert.ErrorContains(t, try(func(cw *ControlNetWeights) { cw.Hint = nil }, hintH, hintW), "no convolutions")
		assert.ErrorContains(t, try(func(cw *ControlNetWeights) { cw.ZeroW = cw.ZeroW[:1] }, hintH, hintW), "zero convolutions")
		assert.ErrorContains(t, try(func(cw *ControlNetWeights) { cw.MidW = nil }, hintH, hintW), "middle-block zero convolution")
		assert.ErrorContains(t, try(func(cw *ControlNetWeights) {}, 24, 24), "8x the latent size")
		assert.ErrorContains(t, try(func(cw *ControlNetWeights) { cw.ZeroC[1] = 640 }, hintH, hintW), "skip 1 has 320 channels")
	})
}

func TestBuilder_BuildUNetControlled(t *testing.T) {
	const h, w, latentC, c = 2, 2, 4, 320
	weights := func(withMid bool) *UNetWeights {
		cn := fakeControlNet(t, withMid).Enc
		cn.ConvInW, cn.ConvInB = fakeWeight(t, c*latentC*9), fakeWeight(t, c)
		cn.OutNormW, cn.OutNormB = fakeWeight(t, c), fakeWeight(t, c)
		cn.OutConvW, cn.OutConvB = fakeWeight(t, latentC*c*9), fakeWeight(t, latentC)
		return cn
	}
	residuals := func(bg *Builder, n int) *ControlResiduals {
		res := &ControlResiduals{Down: make([]ggraph.TensorID, n)}
		for i := range res.Down {
			res.Down[i] = bg.P.Pinned("res", c*h*w)
		}
		res.Mid = bg.P.Pinned("mid", c*h*w)
		return res
	}

	t.Run("without residuals it equals BuildUNet", func(t *testing.T) {
		r := weights(false)
		a, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", c)
			out, err := bg.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		b, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", c)
			out, err := bg.BuildUNetControlled(r, nil, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, opCodes(a.Ops()), opCodes(b.Ops()))
	})

	t.Run("each skip connection and the middle output get one residual add", func(t *testing.T) {
		r := weights(true)
		plain, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", c)
			out, err := bg.BuildUNet(r, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		ctrl, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", c)
			res := residuals(bg, 2)
			out, err := bg.BuildUNetControlled(r, res, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, countOp(plain.Ops(), gprogram.OP_ELEMENTWISE_ADD)+3, countOp(ctrl.Ops(), gprogram.OP_ELEMENTWISE_ADD),
			"two skip adds and one middle add")
		assert.Equal(t, len(plain.Ops())+3, len(ctrl.Ops()), "nothing else changes")
	})

	t.Run("a residual count that does not match the skip stack is rejected", func(t *testing.T) {
		r := weights(false)
		g := NewBuilder()
		latents := g.P.Pinned("latents", latentC*h*w)
		sinus := g.P.Pinned("sinus", c)
		res := residuals(g, 5)
		_, err := g.BuildUNetControlled(r, res, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "5 ControlNet residuals for 2 skip connections")
	})
}

// ==============================================================================
// SDXL additions: exact GELU, CLIP spec (penultimate/pooled), add_embedding,
// conditioned U-Net, deeper spatial transformers
// ==============================================================================

func TestBuilder_gelu(t *testing.T) {
	prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
		in := bg.P.Pinned("in", 8)
		out := bg.gelu("g", in, 8)
		return [2]ggraph.TensorID{in, out}
	})
	require.Len(t, prog.Ops(), 1)
	op := prog.Ops()[0]
	assert.Equal(t, gprogram.OP_GELU, gprogram.VMOpCode(op.OpCode))
	assert.Equal(t, g.P.Offset(ids[0]), op.InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), op.OutOffset)
	assert.Equal(t, int32(8), op.DimM)
}

func fakeCLIPWeights(t *testing.T, layers, embDim, mlpDim, proj int) *CLIPWeights {
	t.Helper()
	r := &CLIPWeights{FinalNormW: fakeWeight(t, embDim), FinalNormB: fakeWeight(t, embDim)}
	for i := 0; i < layers; i++ {
		r.LN1W = append(r.LN1W, fakeWeight(t, embDim))
		r.LN1B = append(r.LN1B, fakeWeight(t, embDim))
		r.QW = append(r.QW, fakeWeight(t, embDim*embDim))
		r.KW = append(r.KW, fakeWeight(t, embDim*embDim))
		r.VW = append(r.VW, fakeWeight(t, embDim*embDim))
		r.OutW = append(r.OutW, fakeWeight(t, embDim*embDim))
		r.LN2W = append(r.LN2W, fakeWeight(t, embDim))
		r.LN2B = append(r.LN2B, fakeWeight(t, embDim))
		r.MLP1W = append(r.MLP1W, fakeWeight(t, mlpDim*embDim))
		r.MLP2W = append(r.MLP2W, fakeWeight(t, embDim*mlpDim))
	}
	if proj > 0 {
		r.ProjW = fakeWeight(t, proj*embDim)
	}
	return r
}

func TestBuilder_BuildCLIPTextEncoderSpec(t *testing.T) {
	const seqLen, embDim, mlpDim, heads, proj = 6, 8, 16, 2, 5
	spec := func(layers int, quick bool, p int, pen bool) CLIPSpec {
		return CLIPSpec{SeqLen: seqLen, EmbDim: embDim, MLPHidden: mlpDim, Heads: heads, Layers: layers, QuickGELU: quick, ProjDim: p, Penultimate: pen}
	}

	t.Run("the quick GELU of OpenAI CLIP or the exact GELU of OpenCLIP is selected per layer", func(t *testing.T) {
		r := fakeCLIPWeights(t, 3, embDim, mlpDim, 0)
		for _, quick := range []bool{true, false} {
			prog, _, _ := runBuild(t, func(bg *Builder) *CLIPOutputs {
				emb := bg.P.Pinned("emb", seqLen*embDim)
				o, err := bg.BuildCLIPTextEncoderSpec(r, emb, spec(3, quick, 0, false))
				require.NoError(t, err)
				return o
			})
			if quick {
				assert.Equal(t, 3, countOp(prog.Ops(), gprogram.OP_QUICK_GELU))
				assert.Equal(t, 0, countOp(prog.Ops(), gprogram.OP_GELU))
			} else {
				assert.Equal(t, 0, countOp(prog.Ops(), gprogram.OP_QUICK_GELU))
				assert.Equal(t, 3, countOp(prog.Ops(), gprogram.OP_GELU))
			}
		}
	})

	t.Run("the penultimate state is a pinned copy of the output of the layer before the last", func(t *testing.T) {
		r := fakeCLIPWeights(t, 3, embDim, mlpDim, 0)
		var outs *CLIPOutputs
		prog, g, _ := runBuild(t, func(bg *Builder) *CLIPOutputs {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			o, err := bg.BuildCLIPTextEncoderSpec(r, emb, spec(3, false, 0, true))
			require.NoError(t, err)
			outs = o
			return o
		})
		require.NotNil(t, outs)
		assert.NotEqual(t, ggraph.INVALID_TENSOR, outs.Penultimate)
		assert.Equal(t, ggraph.INVALID_TENSOR, outs.Pooled)
		// the copy happens after layer 1 (the second of three): between the second and third attention
		ops := prog.Ops()
		var copyIdx int
		for i, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SLICE && op.OutOffset == g.P.Offset(outs.Penultimate) {
				copyIdx = i
			}
		}
		require.NotZero(t, copyIdx, "a copy into the penultimate tensor")
		assert.Equal(t, 2, countOp(ops[:copyIdx], gprogram.OP_GELU), "two layers ran before the copy")
	})

	t.Run("the projection is applied to every row and copied to a pinned pooled tensor", func(t *testing.T) {
		r := fakeCLIPWeights(t, 2, embDim, mlpDim, proj)
		var outs *CLIPOutputs
		prog, _, _ := runBuild(t, func(bg *Builder) *CLIPOutputs {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			o, err := bg.BuildCLIPTextEncoderSpec(r, emb, spec(2, false, proj, true))
			require.NoError(t, err)
			outs = o
			return o
		})
		assert.NotEqual(t, ggraph.INVALID_TENSOR, outs.Pooled)
		ops := prog.Ops()
		lastLN := lastIndexOfOp(ops, gprogram.OP_LAYER_NORM)
		require.GreaterOrEqual(t, lastLN, 0)
		gemm := ops[lastLN+1]
		assert.Equal(t, int32(seqLen), gemm.DimK, "all rows are projected")
		assert.Equal(t, int32(embDim), gemm.DimM)
		assert.Equal(t, int32(proj), gemm.DimN)
		assert.Equal(t, gprogram.OP_SLICE, gprogram.VMOpCode(ops[len(ops)-1].OpCode))
	})

	t.Run("a missing projection weight reads as zeros like any absent weight", func(t *testing.T) {
		r := fakeCLIPWeights(t, 2, embDim, mlpDim, 0)
		_, _, outs := runBuild(t, func(bg *Builder) *CLIPOutputs {
			emb := bg.P.Pinned("emb", seqLen*embDim)
			o, err := bg.BuildCLIPTextEncoderSpec(r, emb, spec(2, false, proj, false))
			require.NoError(t, err)
			return o
		})
		assert.NotEqual(t, ggraph.INVALID_TENSOR, outs.Pooled)
	})

	t.Run("the penultimate state needs at least two layers", func(t *testing.T) {
		r := fakeCLIPWeights(t, 1, embDim, mlpDim, 0)
		g := NewBuilder()
		emb := g.P.Pinned("emb", seqLen*embDim)
		o, err := g.BuildCLIPTextEncoderSpec(r, emb, spec(1, false, 0, true))
		assert.Nil(t, o)
		assert.ErrorContains(t, err, "at least 2 layers")
	})
}

func TestBuilder_BuildAddEmbedding(t *testing.T) {
	const inDim, outDim = 12, 16
	r := &UNetWeights{
		AddEmbed1W: fakeWeight(t, outDim*inDim), AddEmbed1B: fakeWeight(t, outDim),
		AddEmbed2W: fakeWeight(t, outDim*outDim), AddEmbed2B: fakeWeight(t, outDim),
	}

	t.Run("linear, SiLU, linear with biases", func(t *testing.T) {
		prog, g, ids := runBuild(t, func(bg *Builder) [2]ggraph.TensorID {
			in := bg.P.Pinned("add", inDim)
			return [2]ggraph.TensorID{in, bg.BuildAddEmbedding(r, in, inDim, outDim)}
		})
		assert.Equal(t, []gprogram.VMOpCode{
			gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
		}, opCodes(prog.Ops()))
		first := prog.Ops()[0]
		assert.Equal(t, g.P.Offset(ids[0]), first.InAOffset)
		assert.Equal(t, int32(inDim), first.DimM)
		assert.Equal(t, int32(outDim), first.DimN)
		assert.Equal(t, g.P.Offset(ids[1]), prog.Ops()[4].OutOffset)
	})

	t.Run("without biases there are no bias ops", func(t *testing.T) {
		nb := &UNetWeights{AddEmbed1W: r.AddEmbed1W, AddEmbed2W: r.AddEmbed2W}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			return bg.BuildAddEmbedding(nb, bg.P.Pinned("add", inDim), inDim, outDim)
		})
		assert.Equal(t, []gprogram.VMOpCode{gprogram.OP_DENSE_GEMM, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM}, opCodes(prog.Ops()))
	})
}

func TestBuilder_BuildUNetConditioned(t *testing.T) {
	const h, w, latentC, c, addIn = 2, 2, 4, 320, 16
	weights := func(withAdd bool) *UNetWeights {
		r := fakeControlNet(t, false).Enc
		r.ConvInW, r.ConvInB = fakeWeight(t, c*latentC*9), fakeWeight(t, c)
		r.OutNormW, r.OutNormB = fakeWeight(t, c), fakeWeight(t, c)
		r.OutConvW, r.OutConvB = fakeWeight(t, latentC*c*9), fakeWeight(t, latentC)
		r.TimeEmbed0W, r.TimeEmbed2W = fakeWeight(t, 1280*c), fakeWeight(t, 1280*1280)
		if withAdd {
			r.AddEmbed1W, r.AddEmbed1B = fakeWeight(t, 1280*addIn), fakeWeight(t, 1280)
			r.AddEmbed2W, r.AddEmbed2B = fakeWeight(t, 1280*1280), fakeWeight(t, 1280)
			r.AddEmbedIn = addIn
		}
		return r
	}
	build := func(r *UNetWeights, withAdd bool) (*gprogram.KernelProgram, error) {
		g := NewBuilder()
		latents := g.P.Pinned("latents", latentC*h*w)
		sinus := g.P.Pinned("sinus", c)
		add := ggraph.INVALID_TENSOR
		if withAdd {
			add = g.P.Pinned("add", addIn)
		}
		_, err := g.BuildUNetConditioned(r, nil, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, add, latentC, h, w, 77)
		if err != nil {
			return nil, err
		}
		require.NoError(t, g.P.Plan())
		g.KB = gprogram.NewProgramBuilder()
		g.P.BeginEmit()
		latents = g.P.Pinned("latents", latentC*h*w)
		sinus = g.P.Pinned("sinus", c)
		if withAdd {
			add = g.P.Pinned("add", addIn)
		}
		_, err = g.BuildUNetConditioned(r, nil, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, add, latentC, h, w, 77)
		require.NoError(t, err)
		return g.KB.Build()
	}

	t.Run("the add_embedding MLP and one extra addition appear only with the added conditioning", func(t *testing.T) {
		r := weights(true)
		plain, err := build(r, false)
		require.NoError(t, err)
		cond, err := build(r, true)
		require.NoError(t, err)
		// MLP: 2 GEMMs, 2 bias adds, 1 SiLU, plus the temb + aug addition
		assert.Equal(t, countOp(plain.Ops(), gprogram.OP_DENSE_GEMM)+2, countOp(cond.Ops(), gprogram.OP_DENSE_GEMM))
		assert.Equal(t, countOp(plain.Ops(), gprogram.OP_SI_LU)+1, countOp(cond.Ops(), gprogram.OP_SI_LU))
		assert.Equal(t, countOp(plain.Ops(), gprogram.OP_ELEMENTWISE_ADD)+1, countOp(cond.Ops(), gprogram.OP_ELEMENTWISE_ADD))
	})

	t.Run("without an added vector it equals BuildUNetControlled", func(t *testing.T) {
		r := weights(false)
		a, err := build(r, false)
		require.NoError(t, err)
		b, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			latents := bg.P.Pinned("latents", latentC*h*w)
			sinus := bg.P.Pinned("sinus", c)
			out, err := bg.BuildUNetControlled(r, nil, latents, sinus, ggraph.INVALID_TENSOR, ggraph.INVALID_TENSOR, latentC, h, w, 77)
			require.NoError(t, err)
			return out
		})
		assert.Equal(t, opCodes(a.Ops()), opCodes(b.Ops()))
	})

	t.Run("an added vector for weights without add_embedding is an error", func(t *testing.T) {
		_, err := build(weights(false), true)
		assert.ErrorContains(t, err, "no add_embedding")
	})
}

func scenarioSpatialTransformerDepth(t *testing.T) {
	// A spatial transformer with ExtraBlocks runs every block in sequence: three
	// LayerNorms per block, and the extra blocks share the first block's shape.
	const channels, innerDim, heads, ctxDim, h, w, ctxLen = 8, 8, 2, 6, 3, 3, 77
	extraBlock := func() model.TransformerBlockWeights {
		w := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, true).Weights
		return model.TransformerBlockWeights{
			Norm1Weight: w.Norm1Weight, Norm1Bias: w.Norm1Bias, Attn1: model.CrossAttentionWeights(w.Attn1),
			Norm2Weight: w.Norm2Weight, Norm2Bias: w.Norm2Bias, Attn2: w.Attn2,
			Norm3Weight: w.Norm3Weight, Norm3Bias: w.Norm3Bias,
			FFN: model.FeedForwardWeights{GateWeight: w.FFProjWeight, GateBias: w.FFProjBias, DownWeight: w.FFOutWeight, DownBias: w.FFOutBias},
		}
	}
	build := func(extra int) *gprogram.KernelProgram {
		st := fakeSpatialTransformer(t, channels, innerDim, heads, ctxDim, true)
		for i := 0; i < extra; i++ {
			st.Weights.ExtraBlocks = append(st.Weights.ExtraBlocks, extraBlock())
		}
		prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
			in := bg.P.Pinned("in", channels*h*w)
			ctx := bg.P.Pinned("ctx", ctxLen*ctxDim)
			return bg.BuildSpatialTransformerBlock("st", st, in, ctx, channels, h, w, ctxLen)
		})
		return prog
	}
	one := build(0)
	assert.Equal(t, 3, countOp(one.Ops(), gprogram.OP_LAYER_NORM))
	for extra := 1; extra <= 3; extra++ {
		p := build(extra)
		assert.Equal(t, 3*(1+extra), countOp(p.Ops(), gprogram.OP_LAYER_NORM), "depth %d", 1+extra)
		assert.Equal(t, (1+extra)*countOp(one.Ops(), gprogram.OP_GE_GLU), countOp(p.Ops(), gprogram.OP_GE_GLU))
	}
}

// --- FLUX / T5 weight fixtures -----------------------------------------------

// fakeBytesWeight returns a weight handle of exactly n bytes.
func fakeBytesWeight(t *testing.T, n int64) backend.DevicePtr {
	t.Helper()
	m := bmocks.NewMockDevicePtr(t)
	addr := nextFakeAddr()
	m.EXPECT().Uintptr().Return(addr).Maybe()
	m.EXPECT().Size().Return(n).Maybe()
	return m
}

// fakeLinear returns a Linear of the given encoding for an [n, k] matrix (and an
// [n] float32 bias when bias is set), sized exactly as the encoding requires.
func fakeLinear(t *testing.T, quant gprogram.VMQuantType, k, n int, bias bool) Linear {
	t.Helper()
	rowBytes, err := QuantRowBytes(quant, k)
	require.NoError(t, err)
	l := Linear{W: QWeight{W: fakeBytesWeight(t, int64(n)*int64(rowBytes)), Quant: quant}}
	if bias {
		l.B = fakeWeight(t, n)
	}
	return l
}

// fakeFluxSpec is a small FLUX shape whose widths suit every quantisation (the
// widths of the quantised matrices are multiples of 32).
func fakeFluxSpec() FluxSpec {
	return FluxSpec{Heads: 2, HeadDim: 16, MLPHidden: 128, InChannels: 8, JointDim: 32, PooledDim: 16, TimeDim: 16, NormEps: 1e-6}
}

// fakeFluxStream returns the weights of one double-block stream.
func fakeFluxStream(t *testing.T, s FluxSpec, q gprogram.VMQuantType) FluxStream {
	t.Helper()
	dim := s.Dim()
	return FluxStream{
		Mod:   fakeLinear(t, q, dim, 6*dim, true),
		QKV:   fakeLinear(t, q, dim, 3*dim, true),
		QNorm: fakeWeight(t, s.HeadDim), KNorm: fakeWeight(t, s.HeadDim),
		Proj: fakeLinear(t, q, dim, dim, true),
		MLP0: fakeLinear(t, q, dim, s.MLPHidden, true),
		MLP2: fakeLinear(t, q, s.MLPHidden, dim, true),
	}
}

// fakeFluxSingle returns the weights of one single-stream block.
func fakeFluxSingle(t *testing.T, s FluxSpec, q gprogram.VMQuantType) FluxSingleBlock {
	t.Helper()
	dim := s.Dim()
	return FluxSingleBlock{
		Mod:     fakeLinear(t, q, dim, 3*dim, true),
		Linear1: fakeLinear(t, q, dim, 3*dim+s.MLPHidden, true),
		Linear2: fakeLinear(t, q, dim+s.MLPHidden, dim, true),
		QNorm:   fakeWeight(t, s.HeadDim), KNorm: fakeWeight(t, s.HeadDim),
	}
}

// fakeFluxWeights returns the weights of a transformer with the given block counts.
func fakeFluxWeights(t *testing.T, s FluxSpec, doubles, singles int, q gprogram.VMQuantType) *FluxWeights {
	t.Helper()
	dim := s.Dim()
	w := &FluxWeights{
		ImgIn:       fakeLinear(t, gprogram.QUANT_FP_32, s.InChannels, dim, true),
		TxtIn:       fakeLinear(t, gprogram.QUANT_FP_32, s.JointDim, dim, true),
		TimeIn0:     fakeLinear(t, gprogram.QUANT_FP_32, s.TimeDim, dim, true),
		TimeIn1:     fakeLinear(t, gprogram.QUANT_FP_32, dim, dim, true),
		VecIn0:      fakeLinear(t, gprogram.QUANT_FP_32, s.PooledDim, dim, true),
		VecIn1:      fakeLinear(t, gprogram.QUANT_FP_32, dim, dim, true),
		FinalMod:    fakeLinear(t, q, dim, 2*dim, true),
		FinalLinear: fakeLinear(t, gprogram.QUANT_FP_32, dim, s.InChannels, true),
	}
	for i := 0; i < doubles; i++ {
		w.Double = append(w.Double, FluxDoubleBlock{Img: fakeFluxStream(t, s, q), Txt: fakeFluxStream(t, s, q)})
	}
	for i := 0; i < singles; i++ {
		w.Single = append(w.Single, fakeFluxSingle(t, s, q))
	}
	return w
}

// fakeT5Weights returns the weights of a T5 encoder with s.Layers layers.
func fakeT5Weights(t *testing.T, s T5Spec, q gprogram.VMQuantType) *T5Weights {
	t.Helper()
	w := &T5Weights{FinalNorm: fakeWeight(t, s.Dim)}
	for i := 0; i < s.Layers; i++ {
		w.Layers = append(w.Layers, T5Layer{
			AttnNorm: fakeWeight(t, s.Dim),
			Q:        fakeLinear(t, q, s.Dim, s.Inner(), false),
			K:        fakeLinear(t, q, s.Dim, s.Inner(), false),
			V:        fakeLinear(t, q, s.Dim, s.Inner(), false),
			O:        fakeLinear(t, q, s.Inner(), s.Dim, false),
			FFNorm:   fakeWeight(t, s.Dim),
			Gate:     fakeLinear(t, q, s.Dim, s.FF, false),
			Up:       fakeLinear(t, q, s.Dim, s.FF, false),
			Dn:       fakeLinear(t, q, s.FF, s.Dim, false),
		})
	}
	return w
}
