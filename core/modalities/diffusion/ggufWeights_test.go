package diffusion

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// weightsFixture is a small GGUF with one tensor of every encoding the loader distinguishes.
type weightsFixture struct {
	reader *gguf.Reader
	ts     map[string]tinyTensor
	w      *ggufWeights
}

func newWeightsFixture(t *testing.T) *weightsFixture {
	t.Helper()
	rng := rand.New(rand.NewSource(5))
	ts := []tinyTensor{
		q4_0Tensor("m.q40.weight", []uint64{64, 8}, gaussVals(rng, 64*8, 1, 0)),
		q8_0Tensor("m.q80.weight", []uint64{32, 4}, gaussVals(rng, 32*4, 1, 0)),
		f16Tensor("m.f16.weight", []uint64{4, 3}, gaussVals(rng, 12, 1, 0)),
		f32Tensor("m.f32.weight", []uint64{4, 3}, gaussVals(rng, 12, 1, 0)),
		f16Tensor("m.f16.bias", []uint64{3}, gaussVals(rng, 3, 1, 0)),
		{name: "m.q41.weight", dims: []uint64{32, 2}, typ: 3, raw: make([]byte, 2*20)},
		{name: "m.q4k.weight", dims: []uint64{256, 2}, typ: 12, raw: make([]byte, 2*144)},
		f32Tensor("m.scale", []uint64{16}, gaussVals(rng, 16, 1, 1)),
	}
	f := &weightsFixture{ts: map[string]tinyTensor{}}
	for _, tn := range ts {
		f.ts[tn.name] = tn
	}
	f.reader = parseTypedGGUF(t, nil, ts)
	f.w = newGGUFWeights(newCPUBase(t), f.reader)
	return f
}

func TestGgufInfoProvider_GetTensorInfo(t *testing.T) {
	f := newWeightsFixture(t)
	p := ggufInfoProvider{f.reader}

	t.Run("a present tensor reports its shape, type and bytes", func(t *testing.T) {
		info, ok := p.GetTensorInfo("m.q40.weight")
		require.True(t, ok)
		assert.Equal(t, []uint64{64, 8}, info.Dims)
		assert.Equal(t, uint32(2), info.Type)
		assert.Len(t, info.Data, len(f.ts["m.q40.weight"].raw))
	})

	t.Run("an absent tensor is not found", func(t *testing.T) {
		_, ok := p.GetTensorInfo("nope")
		assert.False(t, ok)
	})
}

func TestGgmlQuant(t *testing.T) {
	for _, tc := range []struct {
		typ    uint32
		quant  gprogram.VMQuantType
		native bool
		ok     bool
	}{
		{0, gprogram.QUANT_FP_32, false, true},
		{1, gprogram.QUANT_FP_32, false, true},
		{30, gprogram.QUANT_FP_32, false, true},
		{2, gprogram.QUANT_Q_4_0, true, true},
		{8, gprogram.QUANT_Q_8_0, true, true},
		{12, gprogram.QUANT_Q_4_K, true, true},
		{13, gprogram.QUANT_Q_5_K, true, true},
		{14, gprogram.QUANT_Q_6_K, true, true},
		{3, 0, false, false},
		{6, 0, false, false},
		{10, 0, false, false},
	} {
		q, native, ok := ggmlQuant(tc.typ)
		assert.Equal(t, tc.ok, ok, "type %d", tc.typ)
		if tc.ok {
			assert.Equal(t, tc.quant, q, "type %d", tc.typ)
			assert.Equal(t, tc.native, native, "type %d", tc.typ)
		}
	}
}

func TestGgmlTypeName(t *testing.T) {
	assert.Equal(t, "Q4_0", ggmlTypeName(2))
	assert.Equal(t, "Q6_K", ggmlTypeName(14))
	assert.Equal(t, "F16", ggmlTypeName(1))
	assert.Equal(t, "BF16", ggmlTypeName(30))
	assert.Equal(t, "type 99", ggmlTypeName(99))
}

func TestNewGGUFWeights(t *testing.T) {
	f := newWeightsFixture(t)
	assert.Same(t, f.reader, f.w.reader)
	assert.True(t, f.w.loader.LazyUpload, "weights are uploaded straight into the weight pool")
	assert.Empty(t, f.w.missing)
	assert.NoError(t, f.w.err("x"))
}

func Test_ggufWeights_info(t *testing.T) {
	f := newWeightsFixture(t)
	info, ok := f.w.info("m.q40.weight")
	assert.True(t, ok)
	assert.Equal(t, "m.q40.weight", info.Name)
	assert.Empty(t, f.w.missing)

	_, ok = f.w.info("blk.9.gone.weight")
	assert.False(t, ok)
	assert.Equal(t, []string{"blk.9.gone.weight"}, f.w.missing, "an absent tensor is recorded, not fatal")
}

func Test_ggufWeights_fail(t *testing.T) {
	f := newWeightsFixture(t)
	f.w.fail("first %d", 1)
	f.w.fail("second")
	require.Len(t, f.w.errs, 2)
	assert.EqualError(t, f.w.errs[0], "first 1")
}

func Test_ggufWeights_f32(t *testing.T) {
	t.Run("a float tensor becomes a lazily converted float32 weight", func(t *testing.T) {
		f := newWeightsFixture(t)
		p := f.w.f32("m.f16.weight", 12)
		require.NotNil(t, p)
		lw, ok := p.(*core.LazyWeight)
		require.True(t, ok, "an f16 tensor is converted on upload, not read now")
		assert.Equal(t, int64(12*4), lw.Size())
		assert.Equal(t, "m.f16.weight", lw.Name())

		drv := f.w.loader.Base.Gpuer.Driver
		dst, err := drv.Alloc(12 * 4)
		require.NoError(t, err)
		defer drv.Free(dst)
		require.NoError(t, lw.UploadTo(drv, dst))
		buf := make([]byte, 12*4)
		require.NoError(t, drv.MemcpyD2H(buf, dst))
		assert.Equal(t, f32s(f.ts["m.f16.weight"].ref), core.BytesToFloat32(buf), "the half values arrive exactly as float32")
		assert.NoError(t, f.w.err("x"))
	})

	t.Run("a tensor with another element count is an error", func(t *testing.T) {
		f := newWeightsFixture(t)
		assert.Nil(t, f.w.f32("m.f16.weight", 11))
		assert.ErrorContains(t, f.w.err("ckpt"), "has 12 elements")
	})

	t.Run("a quantised tensor is not a float tensor", func(t *testing.T) {
		f := newWeightsFixture(t)
		assert.Nil(t, f.w.f32("m.q40.weight", 64*8))
		assert.ErrorContains(t, f.w.err("ckpt"), "stored as Q4_0, want a float tensor")
	})

	t.Run("an unsupported encoding is an error", func(t *testing.T) {
		f := newWeightsFixture(t)
		assert.Nil(t, f.w.f32("m.q41.weight", 64))
		assert.ErrorContains(t, f.w.err("ckpt"), "Q4_1")
	})

	t.Run("a missing tensor is recorded by name", func(t *testing.T) {
		f := newWeightsFixture(t)
		assert.Nil(t, f.w.f32("absent", 3))
		assert.ErrorContains(t, f.w.err("ckpt"), "missing tensor(s) absent")
	})
}

func Test_ggufWeights_matrix(t *testing.T) {
	t.Run("a block-quantised matrix is uploaded raw", func(t *testing.T) {
		f := newWeightsFixture(t)
		m, ok := f.w.matrix("m.q40.weight", 64, 8)
		require.True(t, ok)
		assert.Equal(t, gprogram.QUANT_Q_4_0, m.Quant)
		raw, isRaw := m.W.(*core.LazyRawWeight)
		require.True(t, isRaw)
		assert.Equal(t, int64(8*(64/32*18)), raw.Size())

		drv := f.w.loader.Base.Gpuer.Driver
		dst, err := drv.Alloc(raw.Size())
		require.NoError(t, err)
		defer drv.Free(dst)
		require.NoError(t, raw.UploadTo(drv, dst))
		got := make([]byte, raw.Size())
		require.NoError(t, drv.MemcpyD2H(got, dst))
		assert.Equal(t, f.ts["m.q40.weight"].raw, got, "no host-side conversion")
	})

	t.Run("Q8_0 and the K-quants keep their encoding", func(t *testing.T) {
		f := newWeightsFixture(t)
		m, ok := f.w.matrix("m.q80.weight", 32, 4)
		require.True(t, ok)
		assert.Equal(t, gprogram.QUANT_Q_8_0, m.Quant)
		m, ok = f.w.matrix("m.q4k.weight", 256, 2)
		require.True(t, ok)
		assert.Equal(t, gprogram.QUANT_Q_4_K, m.Quant)
		assert.Equal(t, int64(2*144), m.W.Size())
	})

	t.Run("float matrices are converted to float32", func(t *testing.T) {
		f := newWeightsFixture(t)
		for _, name := range []string{"m.f16.weight", "m.f32.weight"} {
			m, ok := f.w.matrix(name, 4, 3)
			require.True(t, ok, name)
			assert.Equal(t, gprogram.QUANT_FP_32, m.Quant)
			assert.Equal(t, int64(12*4), m.W.Size())
		}
	})

	t.Run("dims are [in, out]: the transposed shape is an error", func(t *testing.T) {
		f := newWeightsFixture(t)
		_, ok := f.w.matrix("m.q40.weight", 8, 64)
		assert.False(t, ok)
		assert.ErrorContains(t, f.w.err("ckpt"), "has dims [64 8], want [8 64] (in, out)")
	})

	t.Run("a vector is not a matrix", func(t *testing.T) {
		f := newWeightsFixture(t)
		_, ok := f.w.matrix("m.scale", 16, 1)
		assert.False(t, ok)
		assert.ErrorContains(t, f.w.err("ckpt"), "want [16 1]")
	})

	t.Run("an encoding without a kernel is an error naming the type", func(t *testing.T) {
		f := newWeightsFixture(t)
		_, ok := f.w.matrix("m.q41.weight", 32, 2)
		assert.False(t, ok)
		err := f.w.err("ckpt")
		require.Error(t, err)
		assert.ErrorContains(t, err, "m.q41.weight")
		assert.ErrorContains(t, err, "Q4_1")
		assert.ErrorContains(t, err, "no compiled GEMM kernel")
	})

	t.Run("a missing tensor is recorded", func(t *testing.T) {
		f := newWeightsFixture(t)
		_, ok := f.w.matrix("blk.0.attn_q.weight", 8, 8)
		assert.False(t, ok)
		assert.ErrorContains(t, f.w.err("ckpt"), "missing tensor(s) blk.0.attn_q.weight")
	})
}

func Test_ggufWeights_linear(t *testing.T) {
	t.Run("weight and bias", func(t *testing.T) {
		f := newWeightsFixture(t)
		l := f.w.linear("m.f16", 4, 3, true)
		require.NotNil(t, l.W.W)
		require.NotNil(t, l.B)
		assert.Equal(t, int64(3*4), l.B.Size(), "the bias is float32")
		assert.NoError(t, f.w.err("x"))
	})

	t.Run("without a bias flag only the weight is read", func(t *testing.T) {
		f := newWeightsFixture(t)
		l := f.w.linear("m.q40", 64, 8, false)
		assert.NotNil(t, l.W.W)
		assert.Nil(t, l.B)
		assert.NoError(t, f.w.err("x"))
	})

	t.Run("a missing bias is an error", func(t *testing.T) {
		f := newWeightsFixture(t)
		l := f.w.linear("m.f32", 4, 3, true)
		assert.Nil(t, l.B)
		assert.ErrorContains(t, f.w.err("ckpt"), "m.f32.bias")
	})
}

func Test_ggufWeights_err(t *testing.T) {
	t.Run("nothing wrong is no error", func(t *testing.T) {
		f := newWeightsFixture(t)
		assert.NoError(t, f.w.err("ckpt"))
	})

	t.Run("missing tensors are listed sorted and joined with the other problems", func(t *testing.T) {
		f := newWeightsFixture(t)
		f.w.info("b.weight")
		f.w.info("a.weight")
		f.w.fail("tensor %q is odd", "c")
		err := f.w.err("ckpt")
		require.Error(t, err)
		assert.Equal(t, `ckpt: missing tensor(s) a.weight, b.weight; tensor "c" is odd`, err.Error())
	})
}
