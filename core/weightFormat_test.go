package core

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// fakeEngine implements the optional capabilities CapsOf reads.
type fakeEngine struct {
	native   map[backend.QuantType]bool
	gemmType backend.QuantType
	kernels  map[string]bool
}

func (f fakeEngine) NativeQuantMatMul(qt backend.QuantType, k int) bool {
	be, _, ok := backend.QuantBlock(qt)
	return ok && f.native[qt] && k%be == 0
}
func (f fakeEngine) GemmWeightType() backend.QuantType { return f.gemmType }
func (f fakeEngine) HasKernel(name string) bool        { return f.kernels[name] }

var gpuLike = fakeEngine{
	native:   map[backend.QuantType]bool{backend.QUANT_Q_8_0: true, backend.QUANT_Q_4_0: true, backend.QUANT_Q_4_K: true, backend.QUANT_Q_5_K: true, backend.QUANT_Q_6_K: true},
	gemmType: backend.QUANT_FP_16,
	kernels:  map[string]bool{QuantizeKernelName: true},
}

func TestCapsOf(t *testing.T) {
	t.Run("reads the optional capabilities", func(t *testing.T) {
		c := CapsOf(gpuLike)
		assert.True(t, c.HalfMatMul)
		assert.True(t, c.QuantizeQ8_0)
		require.NotNil(t, c.NativeMatMul)
		assert.True(t, c.NativeMatMul(backend.QUANT_Q_8_0, 1024))
		assert.False(t, c.NativeMatMul(backend.QUANT_Q_8_0, 1000), "rows must be whole blocks")
	})
	t.Run("an engine without capabilities is the conservative platform", func(t *testing.T) {
		c := CapsOf(struct{}{})
		assert.False(t, c.HalfMatMul)
		assert.False(t, c.QuantizeQ8_0)
		assert.Nil(t, c.NativeMatMul)
	})
}

func TestDecideWeightFormat(t *testing.T) {
	gpu := CapsOf(gpuLike)
	cpuLike := CapsOf(fakeEngine{native: gpuLike.native, gemmType: backend.QUANT_FP_32})
	pol := DefaultFormatPolicy
	big := int64(5376 << 20) // a 5.25 GiB bf16 table

	cases := []struct {
		name  string
		class WeightClass
		src   WeightSource
		caps  FormatCaps
		want  backend.QuantType
	}{
		{"matmul: q8_0 stays q8_0 on a platform with the kernel", ClassMatMul, WeightSource{backend.QUANT_Q_8_0, 1 << 22, 1024}, gpu, backend.QUANT_Q_8_0},
		{"matmul: q4_k stays q4_k", ClassMatMul, WeightSource{backend.QUANT_Q_4_K, 1 << 22, 1024}, gpu, backend.QUANT_Q_4_K},
		{"matmul: q8_0 with unaligned rows goes to fp16", ClassMatMul, WeightSource{backend.QUANT_Q_8_0, 1000 * 8, 1000}, gpu, backend.QUANT_FP_16},
		{"matmul: block format without a kernel goes to fp16", ClassMatMul, WeightSource{backend.QUANT_PQ_2_0, 1 << 22, 1024}, gpu, backend.QUANT_FP_16},
		{"matmul: f32 file goes to fp16 on a half-precision GEMM", ClassMatMul, WeightSource{backend.QUANT_FP_32, 1 << 20, 1024}, gpu, backend.QUANT_FP_16},
		{"matmul: bf16 file goes to fp16", ClassMatMul, WeightSource{backend.QUANT_BF_16, 1 << 20, 1024}, gpu, backend.QUANT_FP_16},
		{"matmul: f16 file stays fp16", ClassMatMul, WeightSource{backend.QUANT_FP_16, 1 << 20, 1024}, gpu, backend.QUANT_FP_16},
		{"matmul: f32 file stays f32 on the cpu platform", ClassMatMul, WeightSource{backend.QUANT_FP_32, 1 << 20, 1024}, cpuLike, backend.QUANT_FP_32},
		{"matmul: q8_0 stays q8_0 on the cpu platform", ClassMatMul, WeightSource{backend.QUANT_Q_8_0, 1 << 20, 1024}, cpuLike, backend.QUANT_Q_8_0},
		{"matmul: no capability at all -> f32", ClassMatMul, WeightSource{backend.QUANT_Q_8_0, 1 << 20, 1024}, FormatCaps{}, backend.QUANT_FP_32},
		{"lookup: q5_k table stays", ClassLookup, WeightSource{backend.QUANT_Q_5_K, 1 << 30, 10752}, gpu, backend.QUANT_Q_5_K},
		{"lookup: big bf16 table is quantised to q8_0", ClassLookup, WeightSource{backend.QUANT_BF_16, big / 2, 10752}, gpu, backend.QUANT_Q_8_0},
		{"lookup: big f32 table is quantised to q8_0", ClassLookup, WeightSource{backend.QUANT_FP_32, 1 << 27, 1024}, gpu, backend.QUANT_Q_8_0},
		{"lookup: small bf16 table stays bf16", ClassLookup, WeightSource{backend.QUANT_BF_16, 1 << 20, 1024}, gpu, backend.QUANT_BF_16},
		{"lookup: big table without the quantiser stays as it is", ClassLookup, WeightSource{backend.QUANT_BF_16, big / 2, 10752}, FormatCaps{}, backend.QUANT_BF_16},
		{"lookup: rows that are not whole q8_0 blocks stay as they are", ClassLookup, WeightSource{backend.QUANT_BF_16, big / 2, 10750}, gpu, backend.QUANT_BF_16},
		{"small: always f32", ClassSmall, WeightSource{backend.QUANT_FP_16, 1024, 1024}, gpu, backend.QUANT_FP_32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := DecideWeightFormat(tc.class, tc.src, tc.caps, pol)
			require.NoError(t, err)
			assert.Equal(t, tc.want, f.Type)
			assert.Equal(t, PlaceVRAM, f.Placement)
		})
	}

	t.Run("lookup quantisation can be switched off by name", func(t *testing.T) {
		p := pol
		p.LookupQuant = backend.QUANT_UNKNOWN
		f, err := DecideWeightFormat(ClassLookup, WeightSource{backend.QUANT_BF_16, big / 2, 10752}, gpu, p)
		require.NoError(t, err)
		assert.Equal(t, backend.QUANT_BF_16, f.Type)
	})
	t.Run("pinned host placement is named but not implemented", func(t *testing.T) {
		p := pol
		p.LookupPlacement = PlaceHostPinned
		_, err := DecideWeightFormat(ClassLookup, WeightSource{backend.QUANT_BF_16, big / 2, 10752}, gpu, p)
		assert.ErrorIs(t, err, ErrPlacementUnsupported)
	})
	t.Run("unknown class", func(t *testing.T) {
		_, err := DecideWeightFormat(WeightClass(9), WeightSource{}, gpu, pol)
		assert.Error(t, err)
	})
}

func TestFormatBytes(t *testing.T) {
	assert.Equal(t, int64(4*1000), FormatBytes(backend.QUANT_FP_32, 1000, 10))
	assert.Equal(t, int64(2*1000), FormatBytes(backend.QUANT_BF_16, 1000, 10))
	assert.Equal(t, int64(34*32), FormatBytes(backend.QUANT_Q_8_0, 1024, 128), "8 rows of 4 blocks")
	// the PLE table of Gemma 4 E4B: 262144 rows of 42*256 values
	const rows, cols = 262144, 42 * 256
	assert.Equal(t, int64(rows*cols*2)>>20, int64(5376), "bf16: 5376 MiB")
	assert.Equal(t, int64(rows)*int64(cols/32)*34>>20, FormatBytes(backend.QUANT_Q_8_0, rows*cols, cols)>>20)
	assert.Equal(t, int64(2856), FormatBytes(backend.QUANT_Q_8_0, rows*cols, cols)>>20, "q8_0: 2856 MiB")
	assert.Equal(t, int64(1848), FormatBytes(backend.QUANT_Q_5_K, rows*cols, cols)>>20, "q5_k: 1848 MiB (what the GGUF holds)")
}

func TestQuantFromGGML(t *testing.T) {
	for in, want := range map[uint32]backend.QuantType{0: backend.QUANT_FP_32, 1: backend.QUANT_FP_16, 8: backend.QUANT_Q_8_0, 12: backend.QUANT_Q_4_K, 13: backend.QUANT_Q_5_K, 14: backend.QUANT_Q_6_K, 30: backend.QUANT_BF_16, 142: backend.QUANT_PQ_2_0, 2: backend.QUANT_Q_4_0, 3: backend.QUANT_Q_4_1} {
		got, ok := QuantFromGGML(in)
		assert.True(t, ok)
		assert.Equal(t, want, got, "ggml type %d", in)
	}
	_, ok := QuantFromGGML(99)
	assert.False(t, ok)
}

func TestUnwrapWeight(t *testing.T) {
	var plain backend.DevicePtr
	p, qt := UnwrapWeight(plain)
	assert.Nil(t, p)
	assert.Equal(t, backend.QUANT_FP_32, qt)
	fw := FormattedWeight{Format: backend.QUANT_Q_8_0}
	_, qt = UnwrapWeight(fw)
	assert.Equal(t, backend.QUANT_Q_8_0, qt)
	_, qt = UnwrapWeight(&fw)
	assert.Equal(t, backend.QUANT_Q_8_0, qt)
}

func TestSliceThirds(t *testing.T) {
	data := []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	parts, shape, ok := SliceThirds(data, []uint64{4, 3}, false)
	require.True(t, ok)
	assert.Equal(t, []uint64{4, 1}, shape, "GGUF order: rows last")
	assert.Equal(t, []byte{4, 5, 6, 7}, parts[1])
	parts, shape, ok = SliceThirds(data, []uint64{3, 4}, true)
	require.True(t, ok)
	assert.Equal(t, []uint64{1, 4}, shape, "row-major order: rows first")
	assert.Equal(t, []byte{8, 9, 10, 11}, parts[2])
	_, _, ok = SliceThirds(data, []uint64{4, 4}, false)
	assert.False(t, ok, "rows not divisible by three")
	_, _, ok = SliceThirds(data[:10], []uint64{4, 3}, false)
	assert.False(t, ok)
}
