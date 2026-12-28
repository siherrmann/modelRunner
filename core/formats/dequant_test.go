package formats

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dequantFn is the shared signature of every Dequantize*ToF32Bytes function.
type dequantFn func(src, dst []byte) error

// errorShapes runs the shared malformed-input subtests of a dequantiser:
// a source that is not a whole number of blocks and a destination that is
// too small. blockBytes==0 skips the source-size check (I8 has none).
func errorShapes(t *testing.T, fn dequantFn, blockBytes, outBytesPerBlock int) {
	t.Helper()
	if blockBytes > 1 {
		t.Run("source not a multiple of the block size", func(t *testing.T) {
			err := fn(make([]byte, blockBytes+1), make([]byte, outBytesPerBlock*4))
			assert.ErrorContains(t, err, "must be a multiple of")
		})
	}
	t.Run("destination too small", func(t *testing.T) {
		err := fn(make([]byte, blockBytes), make([]byte, outBytesPerBlock-1))
		assert.ErrorContains(t, err, "too small")
	})
	t.Run("empty source is a no-op", func(t *testing.T) {
		assert.NoError(t, fn(nil, nil))
	})
}

func TestFloat16ToFloat32(t *testing.T) {
	cases := []struct {
		name string
		in   uint16
		want float32
	}{
		{"zero", 0x0000, 0},
		{"one", 0x3C00, 1},
		{"minus one", 0xBC00, -1},
		{"two", 0x4000, 2},
		{"half", 0x3800, 0.5},
		{"max finite", 0x7BFF, 65504},
		{"smallest subnormal", 0x0001, float32(math.Pow(2, -24))},
		{"largest subnormal", 0x03FF, float32(1023 * math.Pow(2, -24))},
		{"positive infinity", 0x7C00, float32(math.Inf(1))},
		{"negative infinity", 0xFC00, float32(math.Inf(-1))},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, Float16ToFloat32(c.in))
		})
	}

	t.Run("negative zero keeps its sign", func(t *testing.T) {
		got := Float16ToFloat32(0x8000)
		assert.Zero(t, got)
		assert.True(t, math.Signbit(float64(got)))
	})

	t.Run("NaN stays NaN", func(t *testing.T) {
		assert.True(t, math.IsNaN(float64(Float16ToFloat32(0x7E00))))
		assert.True(t, math.IsNaN(float64(Float16ToFloat32(0x7C01))))
	})
}

func TestBF16ToFloat32(t *testing.T) {
	t.Run("exact values", func(t *testing.T) {
		assert.Equal(t, float32(1.0), BF16ToFloat32(0x3F80))
		assert.Equal(t, float32(-2.0), BF16ToFloat32(0xC000))
		assert.Equal(t, float32(0), BF16ToFloat32(0))
	})
	t.Run("negative zero keeps its sign", func(t *testing.T) {
		assert.True(t, math.Signbit(float64(BF16ToFloat32(0x8000))))
	})
	t.Run("inf and NaN", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(BF16ToFloat32(0x7F80)), 1))
		assert.True(t, math.IsInf(float64(BF16ToFloat32(0xFF80)), -1))
		assert.True(t, math.IsNaN(float64(BF16ToFloat32(0x7FC0))))
	})
}

func TestDequantizeQ4_0ToF32Bytes(t *testing.T) {
	t.Run("low nibbles fill the first half, high nibbles the second", func(t *testing.T) {
		src := make([]byte, 18)
		copy(src, le16(0x3C00))
		src[2] = 0x9A // low 0xA -> +2, high 0x9 -> +1
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ4_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(2), got[0])
		assert.Equal(t, float32(1), got[16])
		assert.Equal(t, float32(-8), got[1], "zero nibble decodes to -8")
		assert.Equal(t, float32(-8), got[17])
	})
	t.Run("scale multiplies every value", func(t *testing.T) {
		src := make([]byte, 18)
		copy(src, le16(0x4000)) // 2.0
		src[2] = 0x9A
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ4_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(4), got[0])
		assert.Equal(t, float32(2), got[16])
	})
	t.Run("multiple blocks decode independently", func(t *testing.T) {
		src := make([]byte, 36)
		copy(src, le16(0x3C00))
		copy(src[18:], le16(0x4000))
		for j := 0; j < 16; j++ {
			src[2+j], src[20+j] = 0x99, 0x99
		}
		dst := make([]byte, 64*4)
		require.NoError(t, DequantizeQ4_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(1), got[0])
		assert.Equal(t, float32(2), got[32])
	})
	errorShapes(t, DequantizeQ4_0ToF32Bytes, 18, 32*4)
}

func TestDequantizeQ4_1ToF32Bytes(t *testing.T) {
	src := make([]byte, 20)
	copy(src, le16(0x3C00))
	copy(src[2:], le16(0x0000))
	for j := 0; j < 16; j++ {
		src[4+j] = 0x21
	}
	t.Run("low and high nibbles", func(t *testing.T) {
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ4_1ToF32Bytes(src, dst))
		got := bytesF32(dst)
		for j := 0; j < 16; j++ {
			assert.Equal(t, float32(1), got[j], "low nibble at %d", j)
			assert.Equal(t, float32(2), got[j+16], "high nibble at %d", j)
		}
	})
	t.Run("min is added", func(t *testing.T) {
		withMin := append([]byte(nil), src...)
		copy(withMin[2:], le16(0x4000)) // min = 2.0
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ4_1ToF32Bytes(withMin, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(3), got[0])
		assert.Equal(t, float32(4), got[16])
	})
	errorShapes(t, DequantizeQ4_1ToF32Bytes, 20, 32*4)
}

func TestDequantizeQ8_0ToF32Bytes(t *testing.T) {
	t.Run("signed bytes times the scale", func(t *testing.T) {
		src := make([]byte, 34)
		copy(src, le16(0x3800)) // 0.5
		src[2] = 5
		src[3] = 0xFE // -2
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(2.5), got[0])
		assert.Equal(t, float32(-1), got[1])
		assert.Equal(t, float32(0), got[2])
	})
	t.Run("extreme int8 values", func(t *testing.T) {
		src := make([]byte, 34)
		copy(src, le16(0x3C00))
		src[2] = 0x80 // -128
		src[3] = 0x7F // 127
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(-128), got[0])
		assert.Equal(t, float32(127), got[1])
	})
	errorShapes(t, DequantizeQ8_0ToF32Bytes, 34, 32*4)
}

func TestDequantizeF16ToF32Bytes(t *testing.T) {
	t.Run("converts each half", func(t *testing.T) {
		src := append(le16(0x3C00), le16(0x4000)...)
		dst := make([]byte, 8)
		require.NoError(t, DequantizeF16ToF32Bytes(src, dst))
		assert.Equal(t, []float32{1, 2}, bytesF32(dst))
	})
	t.Run("larger destination is accepted", func(t *testing.T) {
		dst := make([]byte, 16)
		require.NoError(t, DequantizeF16ToF32Bytes(le16(0xBC00), dst))
		assert.Equal(t, float32(-1), bytesF32(dst)[0])
	})
	errorShapes(t, DequantizeF16ToF32Bytes, 2, 4)
}

func TestDequantizeBF16ToF32Bytes(t *testing.T) {
	t.Run("converts each bfloat16", func(t *testing.T) {
		src := append(le16(0x3F80), le16(0xC000)...)
		dst := make([]byte, 8)
		require.NoError(t, DequantizeBF16ToF32Bytes(src, dst))
		assert.Equal(t, []float32{1, -2}, bytesF32(dst))
	})
	t.Run("matches BF16ToFloat32 for random data", func(t *testing.T) {
		src := randBytes(7, 64)
		dst := make([]byte, 128)
		require.NoError(t, DequantizeBF16ToF32Bytes(src, dst))
		for i := 0; i < 32; i++ {
			want := BF16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
			assert.Equal(t, math.Float32bits(want), math.Float32bits(bytesF32(dst)[i]), "element %d", i)
		}
	})
	errorShapes(t, DequantizeBF16ToF32Bytes, 2, 4)
}

func TestDequantizeF64ToF32Bytes(t *testing.T) {
	t.Run("narrows to float32", func(t *testing.T) {
		src := make([]byte, 16)
		binary.LittleEndian.PutUint64(src, math.Float64bits(3.14159))
		binary.LittleEndian.PutUint64(src[8:], math.Float64bits(-0.5))
		dst := make([]byte, 8)
		require.NoError(t, DequantizeF64ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.InDelta(t, 3.14159, got[0], 1e-6)
		assert.Equal(t, float32(-0.5), got[1])
	})
	t.Run("out of range values overflow to infinity", func(t *testing.T) {
		src := make([]byte, 8)
		binary.LittleEndian.PutUint64(src, math.Float64bits(1e300))
		dst := make([]byte, 4)
		require.NoError(t, DequantizeF64ToF32Bytes(src, dst))
		assert.True(t, math.IsInf(float64(bytesF32(dst)[0]), 1))
	})
	errorShapes(t, DequantizeF64ToF32Bytes, 8, 4)
}

func TestDequantizeI8ToF32Bytes(t *testing.T) {
	t.Run("signed conversion", func(t *testing.T) {
		dst := make([]byte, 16)
		require.NoError(t, DequantizeI8ToF32Bytes([]byte{10, 0xF6, 0x80, 0x7F}, dst))
		assert.Equal(t, []float32{10, -10, -128, 127}, bytesF32(dst))
	})
	errorShapes(t, DequantizeI8ToF32Bytes, 1, 4)
}

func TestDequantizeI16ToF32Bytes(t *testing.T) {
	t.Run("signed conversion", func(t *testing.T) {
		src := append(le16(100), le16(0xFF9C)...) // 100, -100
		dst := make([]byte, 8)
		require.NoError(t, DequantizeI16ToF32Bytes(src, dst))
		assert.Equal(t, []float32{100, -100}, bytesF32(dst))
	})
	errorShapes(t, DequantizeI16ToF32Bytes, 2, 4)
}

func TestDequantizeI32ToF32Bytes(t *testing.T) {
	t.Run("signed conversion", func(t *testing.T) {
		src := make([]byte, 8)
		binary.LittleEndian.PutUint32(src, 1000)
		binary.LittleEndian.PutUint32(src[4:], uint32(0xFFFFFC18)) // -1000
		dst := make([]byte, 8)
		require.NoError(t, DequantizeI32ToF32Bytes(src, dst))
		assert.Equal(t, []float32{1000, -1000}, bytesF32(dst))
	})
	errorShapes(t, DequantizeI32ToF32Bytes, 4, 4)
}

func TestDequantizeI64ToF32Bytes(t *testing.T) {
	t.Run("signed conversion", func(t *testing.T) {
		src := make([]byte, 16)
		binary.LittleEndian.PutUint64(src, 10000)
		binary.LittleEndian.PutUint64(src[8:], ^uint64(19999)) // -20000
		dst := make([]byte, 8)
		require.NoError(t, DequantizeI64ToF32Bytes(src, dst))
		assert.Equal(t, []float32{10000, -20000}, bytesF32(dst))
	})
	errorShapes(t, DequantizeI64ToF32Bytes, 8, 4)
}

func TestDequantizeQ4_KToF32Bytes(t *testing.T) {
	t.Run("all zero block decodes to zeros", func(t *testing.T) {
		src := make([]byte, 144)
		copy(src, le16(0x3C00))
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ4_KToF32Bytes(src, dst))
		for i, v := range bytesF32(dst) {
			assert.Zero(t, v, "element %d", i)
		}
	})
	t.Run("scale and min of the low scale groups", func(t *testing.T) {
		src := make([]byte, 144)
		copy(src, le16(0x3C00))     // d = 1
		copy(src[2:], le16(0x3C00)) // dmin = 1
		src[4+0] = 2                // group 0 scale
		src[4+1] = 3                // group 1 scale
		src[4+4] = 1                // group 0 min
		for l := 0; l < 32; l++ {
			src[16+l] = 0x21 // low nibble 1 (group 0), high nibble 2 (group 1)
		}
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ4_KToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(1*2-1), got[0], "group 0: q*scale-min")
		assert.Equal(t, float32(2*3-0), got[32], "group 1: q*scale-min")
		assert.Equal(t, float32(0), got[64], "group 2 has zero scale")
	})
	t.Run("packed scale groups four to seven", func(t *testing.T) {
		src := make([]byte, 144)
		copy(src, le16(0x3C00))
		copy(src[2:], le16(0x3C00))
		src[4+8] = 0x53 // group 4: scale low nibble 3, min high nibble 5
		for l := 0; l < 32; l++ {
			src[16+64+l] = 0x04 // group 4 low nibble = 4
		}
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ4_KToF32Bytes(src, dst))
		assert.Equal(t, float32(4*3-5), bytesF32(dst)[128])
	})
	t.Run("multiple blocks", func(t *testing.T) {
		src := make([]byte, 288)
		dst := make([]byte, 512*4)
		require.NoError(t, DequantizeQ4_KToF32Bytes(src, dst))
	})
	errorShapes(t, DequantizeQ4_KToF32Bytes, 144, 256*4)
}

func TestDequantizeQ6_KToF32Bytes(t *testing.T) {
	newBlock := func() []byte {
		src := make([]byte, 210)
		for i := 0; i < 128; i++ {
			src[i] = 0x11
		}
		for i := 192; i < 208; i++ {
			src[i] = 1
		}
		copy(src[208:], le16(0x3C00))
		return src
	}
	t.Run("zero high bits decode to -31", func(t *testing.T) {
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ6_KToF32Bytes(newBlock(), dst))
		for i, v := range bytesF32(dst) {
			require.Equal(t, float32(-31), v, "element %d", i)
		}
	})
	t.Run("high bits and per-16 scales", func(t *testing.T) {
		src := newBlock()
		src[128] = 0x03 // q1 of element 0 gets high bits 3 -> 1|48 = 49 -> 17
		src[192] = 2    // scale of elements 0..15
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ6_KToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(2*17), got[0])
		assert.Equal(t, float32(2*-31), got[1])
		assert.Equal(t, float32(-31), got[16], "second scale group is untouched")
	})
	t.Run("negative scales are signed", func(t *testing.T) {
		src := newBlock()
		src[192] = 0xFF // -1
		dst := make([]byte, 256*4)
		require.NoError(t, DequantizeQ6_KToF32Bytes(src, dst))
		assert.Equal(t, float32(31), bytesF32(dst)[0])
	})
	errorShapes(t, DequantizeQ6_KToF32Bytes, 210, 256*4)
}

func TestDequantizeQ5_0ToF32Bytes(t *testing.T) {
	newBlock := func() []byte {
		src := make([]byte, 22)
		copy(src, le16(0x3C00))
		src[6] = 0x21
		return src
	}
	t.Run("without high bits", func(t *testing.T) {
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ5_0ToF32Bytes(newBlock(), dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(1-16), got[0])
		assert.Equal(t, float32(2-16), got[16])
	})
	t.Run("fifth bit lifts the value", func(t *testing.T) {
		src := newBlock()
		binary.LittleEndian.PutUint32(src[2:], 1|1<<16) // bit 0 and bit 16
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ5_0ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(1), got[0], "(1|16)-16")
		assert.Equal(t, float32(2), got[16], "(2|16)-16")
		assert.Equal(t, float32(-16), got[1])
	})
	errorShapes(t, DequantizeQ5_0ToF32Bytes, 22, 32*4)
}

func TestDequantizeQ5_1ToF32Bytes(t *testing.T) {
	t.Run("scale, minimum, nibbles and fifth bits", func(t *testing.T) {
		src := make([]byte, 24)
		copy(src, le16(0x3C00))     // d = 1
		copy(src[2:], le16(0xC000)) // m = -2
		binary.LittleEndian.PutUint32(src[4:], 1|1<<16)
		src[8] = 0x21
		dst := make([]byte, 32*4)
		require.NoError(t, DequantizeQ5_1ToF32Bytes(src, dst))
		got := bytesF32(dst)
		assert.Equal(t, float32(1+16-2), got[0])
		assert.Equal(t, float32(2+16-2), got[16])
		assert.Equal(t, float32(-2), got[1])
	})
	errorShapes(t, DequantizeQ5_1ToF32Bytes, 24, 32*4)
}

func TestQuantizeF32ToQ8_0Bytes(t *testing.T) {
	vals := make([]float32, 32)
	for i := range vals {
		vals[i] = float32(i) - 16
	}
	src := f32Bytes(vals)

	t.Run("round-trips within Q8_0 quantization error", func(t *testing.T) {
		dst := make([]byte, Q8_0BytesForElemCount(32))
		require.NoError(t, QuantizeF32ToQ8_0Bytes(src, dst))
		f32 := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(dst, f32))
		tol := 16.0 / 127.0 * 1.01
		for i, want := range vals {
			assert.InDelta(t, want, bytesF32(f32)[i], tol, "element %d", i)
		}
	})

	t.Run("exact layout for a unit scale", func(t *testing.T) {
		in := make([]float32, 32)
		in[0], in[1] = 127, -127
		dst := make([]byte, 34)
		require.NoError(t, QuantizeF32ToQ8_0Bytes(f32Bytes(in), dst))
		assert.Equal(t, uint16(0x3C00), binary.LittleEndian.Uint16(dst))
		assert.Equal(t, byte(127), dst[2])
		assert.Equal(t, byte(0x81), dst[3])
		assert.Equal(t, byte(0), dst[4])
	})

	t.Run("all-zero block scales to zero without dividing by zero", func(t *testing.T) {
		dst := make([]byte, 34)
		require.NoError(t, QuantizeF32ToQ8_0Bytes(make([]byte, 32*4), dst))
		f32 := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(dst, f32))
		for i, v := range bytesF32(f32) {
			assert.Zero(t, v, "element %d", i)
		}
	})

	t.Run("short final block pads harmlessly", func(t *testing.T) {
		in := make([]float32, 10)
		for i := range in {
			in[i] = float32(i)
		}
		dst := make([]byte, Q8_0BytesForElemCount(10))
		require.NoError(t, QuantizeF32ToQ8_0Bytes(f32Bytes(in), dst))
		f32 := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(dst, f32))
		for i := 0; i < 10; i++ {
			assert.InDelta(t, in[i], bytesF32(f32)[i], 9.0/127*1.01, "element %d", i)
		}
	})

	t.Run("multiple blocks get independent scales", func(t *testing.T) {
		in := make([]float32, 64)
		in[0] = 1
		in[32] = 100
		dst := make([]byte, 68)
		require.NoError(t, QuantizeF32ToQ8_0Bytes(f32Bytes(in), dst))
		s0 := Float16ToFloat32(binary.LittleEndian.Uint16(dst[0:]))
		s1 := Float16ToFloat32(binary.LittleEndian.Uint16(dst[34:]))
		assert.InDelta(t, 1.0/127, s0, 1e-4)
		assert.InDelta(t, 100.0/127, s1, 1e-3)
	})

	t.Run("rejects malformed input", func(t *testing.T) {
		assert.ErrorContains(t, QuantizeF32ToQ8_0Bytes(make([]byte, 3), make([]byte, 34)), "multiple of 4")
		assert.ErrorContains(t, QuantizeF32ToQ8_0Bytes(src, make([]byte, 4)), "too small")
	})

	t.Run("empty source is a no-op", func(t *testing.T) {
		assert.NoError(t, QuantizeF32ToQ8_0Bytes(nil, nil))
	})
}

func Test_float32ToFloat16(t *testing.T) {
	cases := []struct {
		name string
		in   float32
		want uint16
	}{
		{"zero", 0, 0x0000},
		{"one", 1, 0x3C00},
		{"minus two", -2, 0xC000},
		{"half", 0.5, 0x3800},
		{"overflow saturates to inf", 1e10, 0x7C00},
		{"negative overflow", -1e10, 0xFC00},
		{"infinity", float32(math.Inf(1)), 0x7C00},
		{"subnormal", float32(math.Pow(2, -24)), 0x0001},
		{"deep underflow keeps the sign", -1e-10, 0x8000},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, float32ToFloat16(c.in))
		})
	}
	t.Run("mantissa is rounded to nearest even", func(t *testing.T) {
		assert.Equal(t, uint16(0x3C02), float32ToFloat16(float32(1+3*math.Pow(2, -11))))
		assert.Equal(t, uint16(0x3C00), float32ToFloat16(float32(1+math.Pow(2, -11))))
	})
	t.Run("NaN stays NaN", func(t *testing.T) {
		got := float32ToFloat16(float32(math.NaN()))
		assert.Equal(t, uint16(0x7C00), got&0x7C00)
		assert.NotZero(t, got&0x03FF)
	})
	t.Run("inverse of Float16ToFloat32 for finite values", func(t *testing.T) {
		for _, bits := range []uint16{0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x8001, 0xBC00} {
			assert.Equal(t, bits, float32ToFloat16(Float16ToFloat32(bits)), "bits %#04x", bits)
		}
	})
}

func TestQ8_0BytesForElemCount(t *testing.T) {
	cases := []struct {
		n    int
		want int64
	}{{0, 0}, {1, 34}, {31, 34}, {32, 34}, {33, 68}, {64, 68}, {65, 102}}
	for _, c := range cases {
		t.Run("", func(t *testing.T) {
			assert.Equal(t, c.want, Q8_0BytesForElemCount(c.n), "n=%d", c.n)
		})
	}
}

func TestRequantizeQ4_1ToQ8_0Bytes(t *testing.T) {
	src := make([]byte, 20)
	copy(src, le16(0x3C00))
	for j := 0; j < 16; j++ {
		src[4+j] = 0x21
	}

	t.Run("matches dequant-then-quantize", func(t *testing.T) {
		dst := make([]byte, Q8_0BytesForElemCount(32))
		require.NoError(t, RequantizeQ4_1ToQ8_0Bytes(src, dst))

		f32 := make([]byte, 32*4)
		require.NoError(t, DequantizeQ8_0ToF32Bytes(dst, f32))
		got := bytesF32(f32)
		for j := 0; j < 16; j++ {
			assert.InDelta(t, 1.0, got[j], 0.02, "low nibble at %d", j)
			assert.InDelta(t, 2.0, got[j+16], 0.02, "high nibble at %d", j)
		}

		scratch := make([]byte, 32*4)
		require.NoError(t, DequantizeQ4_1ToF32Bytes(src, scratch))
		want := make([]byte, len(dst))
		require.NoError(t, QuantizeF32ToQ8_0Bytes(scratch, want))
		assert.Equal(t, want, dst)
	})

	t.Run("several blocks", func(t *testing.T) {
		two := append(append([]byte(nil), src...), src...)
		dst := make([]byte, Q8_0BytesForElemCount(64))
		require.NoError(t, RequantizeQ4_1ToQ8_0Bytes(two, dst))
		assert.Equal(t, dst[:34], dst[34:])
	})

	t.Run("rejects a partial block", func(t *testing.T) {
		assert.ErrorContains(t, RequantizeQ4_1ToQ8_0Bytes(make([]byte, 19), make([]byte, 34)), "multiple of 20")
	})

	t.Run("rejects an undersized destination", func(t *testing.T) {
		assert.ErrorContains(t, RequantizeQ4_1ToQ8_0Bytes(src, make([]byte, 10)), "too small")
	})
}

func TestDequantizeTensor(t *testing.T) {
	t.Run("F32 is copied verbatim", func(t *testing.T) {
		data := f32Bytes([]float32{1, -2, 3})
		dst := make([]byte, len(data))
		require.NoError(t, DequantizeTensor(TensorInfo{Name: "w", Type: 0, Data: data}, dst))
		assert.Equal(t, data, dst)
	})

	t.Run("F32 size mismatch is reported with the tensor name", func(t *testing.T) {
		err := DequantizeTensor(TensorInfo{Name: "blk.0.w", Type: 0, Data: make([]byte, 8)}, make([]byte, 4))
		assert.ErrorContains(t, err, "blk.0.w")
		assert.ErrorContains(t, err, "size mismatch")
	})

	dispatch := []struct {
		name  string
		types []uint32
		data  int
		out   int
		fn    dequantFn
	}{
		{"F16", []uint32{1}, 4, 8, DequantizeF16ToF32Bytes},
		{"Q4_0", []uint32{2}, 18, 128, DequantizeQ4_0ToF32Bytes},
		{"Q4_1", []uint32{3}, 20, 128, DequantizeQ4_1ToF32Bytes},
		{"Q5_0", []uint32{6}, 22, 128, DequantizeQ5_0ToF32Bytes},
		{"Q5_1", []uint32{7}, 24, 128, DequantizeQ5_1ToF32Bytes},
		{"Q8_0", []uint32{8}, 34, 128, DequantizeQ8_0ToF32Bytes},
		{"Q4_K", []uint32{12}, 144, 1024, DequantizeQ4_KToF32Bytes},
		{"Q6_K", []uint32{14}, 210, 1024, DequantizeQ6_KToF32Bytes},
		{"PQ2_0", []uint32{142}, 34, 512, DequantizePQ2_0ToF32Bytes},
		{"I8", []uint32{24, 40, 50}, 4, 16, DequantizeI8ToF32Bytes},
		{"I16", []uint32{25, 41}, 8, 16, DequantizeI16ToF32Bytes},
		{"I32", []uint32{26, 42}, 8, 8, DequantizeI32ToF32Bytes},
		{"F64", []uint32{27}, 16, 8, DequantizeF64ToF32Bytes},
		{"I64", []uint32{28, 43}, 16, 8, DequantizeI64ToF32Bytes},
		{"BF16", []uint32{30}, 8, 16, DequantizeBF16ToF32Bytes},
	}
	for _, c := range dispatch {
		for _, typ := range c.types {
			t.Run(c.name+" type id routes to its dequantiser", func(t *testing.T) {
				data := randBytes(int64(typ), c.data)
				// keep the half-precision scales finite so the comparison is on real numbers
				want := make([]byte, c.out)
				require.NoError(t, c.fn(data, want))
				got := make([]byte, c.out)
				require.NoError(t, DequantizeTensor(TensorInfo{Name: "t", Type: typ, Data: data}, got))
				assert.Equal(t, want, got)
			})
		}
	}

	t.Run("dequantiser errors propagate", func(t *testing.T) {
		err := DequantizeTensor(TensorInfo{Name: "t", Type: 2, Data: make([]byte, 17)}, make([]byte, 128))
		assert.ErrorContains(t, err, "Q4_0")
	})

	t.Run("unsupported type names the type and tensor", func(t *testing.T) {
		err := DequantizeTensor(TensorInfo{Name: "t_bad", Type: 999, Data: make([]byte, 8)}, make([]byte, 8))
		assert.ErrorContains(t, err, "999")
		assert.ErrorContains(t, err, "t_bad")
	})

	t.Run("TensorInfo carries its fields through", func(t *testing.T) {
		info := TensorInfo{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0, Offset: 1024, Data: make([]byte, 16), SizeInBytes: 16}
		dst := make([]byte, 16)
		require.NoError(t, DequantizeTensor(info, dst))
		assert.Equal(t, "blk.0.attn_q.weight", info.Name)
		assert.Equal(t, uint64(16), info.SizeInBytes)
	})
}

func TestDequantizePQ2_0ToF32Bytes(t *testing.T) {
	src := make([]byte, 34)
	copy(src, le16(0x3800))
	for j := 0; j < 128; j++ {
		src[2+j/4] |= byte(j%4) << (uint(j%4) * 2)
	}

	t.Run("2-bit codes map to (code-1)*scale", func(t *testing.T) {
		dst := make([]byte, 128*4)
		require.NoError(t, DequantizePQ2_0ToF32Bytes(src, dst))
		want := []float32{-0.5, 0, 0.5, 1.0}
		for j, got := range bytesF32(dst) {
			assert.Equal(t, want[j%4], got, "element %d", j)
		}
	})

	t.Run("dispatches through DequantizeTensor", func(t *testing.T) {
		direct := make([]byte, 128*4)
		require.NoError(t, DequantizePQ2_0ToF32Bytes(src, direct))
		viaTensor := make([]byte, 128*4)
		require.NoError(t, DequantizeTensor(TensorInfo{Type: 142, Data: src}, viaTensor))
		assert.Equal(t, direct, viaTensor)
	})

	t.Run("a partial block is rejected", func(t *testing.T) {
		assert.ErrorContains(t, DequantizePQ2_0ToF32Bytes(src[:33], make([]byte, 512)), "multiple of 34")
	})

	t.Run("an undersized destination is rejected", func(t *testing.T) {
		assert.ErrorContains(t, DequantizePQ2_0ToF32Bytes(src, make([]byte, 100)), "too small")
	})
}

func TestQ4_KBytesForElemCount(t *testing.T) {
	t.Run("256 values per 144-byte block", func(t *testing.T) {
		assert.Equal(t, int64(144), Q4_KBytesForElemCount(256))
		assert.Equal(t, int64(288), Q4_KBytesForElemCount(512))
		assert.Equal(t, int64(3686400), Q4_KBytesForElemCount(2560*2560))
	})
	t.Run("partial blocks are not counted", func(t *testing.T) {
		assert.Equal(t, int64(0), Q4_KBytesForElemCount(0))
		assert.Equal(t, int64(0), Q4_KBytesForElemCount(255))
	})
}

// q4kRoundTrip quantises and dequantises src through Q4_K.
func q4kRoundTrip(t *testing.T, src []float32) []float32 {
	t.Helper()
	q := make([]byte, Q4_KBytesForElemCount(len(src)))
	require.NoError(t, QuantizeF32ToQ4_KBytes(f32Bytes(src), q))
	out := make([]byte, len(src)*4)
	require.NoError(t, DequantizeQ4_KToF32Bytes(q, out))
	return bytesF32(out)
}

func TestQuantizeF32ToQ4_KBytes(t *testing.T) {
	cases := []struct {
		name string
		gen  func(r *rand.Rand, i int) float32
		tol  float64
	}{
		{"gaussian-ish weights", func(r *rand.Rand, i int) float32 { return float32(r.NormFloat64() * 0.02) }, 0.08},
		{"all positive", func(r *rand.Rand, i int) float32 { return float32(i%97)*0.01 + 0.5 }, 0.03},
		{"all negative", func(r *rand.Rand, i int) float32 { return -float32(i%97)*0.01 - 0.5 }, 0.03},
		{"spans zero asymmetrically", func(r *rand.Rand, i int) float32 { return float32(i%256)*0.01 - 0.3 }, 0.03},
		{"constant", func(r *rand.Rand, i int) float32 { return 0.25 }, 1e-3},
		{"zeros", func(r *rand.Rand, i int) float32 { return 0 }, 0},
	}
	for _, c := range cases {
		t.Run("round trip "+c.name, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			src := make([]float32, 256*7)
			for i := range src {
				src[i] = c.gen(r, i)
			}
			got := q4kRoundTrip(t, src)
			assert.LessOrEqual(t, relErr(t, got, src), c.tol)
		})
	}

	t.Run("every group is independent", func(t *testing.T) {
		src := make([]float32, 256)
		for g := 0; g < 8; g++ {
			mag := 1 + float32(g)
			offset := float32(g%3) - 1
			for i := 0; i < 32; i++ {
				src[g*32+i] = mag*(float32(i)/31*2-1) + offset
			}
		}
		got := q4kRoundTrip(t, src)
		for g := 0; g < 8; g++ {
			e := relErr(t, got[g*32:(g+1)*32], src[g*32:(g+1)*32])
			assert.LessOrEqual(t, e, 0.15, "group %d -- its scale or min is packed wrong", g)
		}
	})

	t.Run("blocks are independent", func(t *testing.T) {
		src := make([]float32, 512)
		for i := 0; i < 256; i++ {
			src[i] = float32(i%16) * 0.001
			src[256+i] = float32(i%16) * 10
		}
		got := q4kRoundTrip(t, src)
		assert.LessOrEqual(t, relErr(t, got[:256], src[:256]), 0.1)
		assert.LessOrEqual(t, relErr(t, got[256:], src[256:]), 0.1)
	})

	t.Run("larger destination leaves the tail untouched", func(t *testing.T) {
		dst := make([]byte, 150)
		for i := range dst {
			dst[i] = 0xAB
		}
		require.NoError(t, QuantizeF32ToQ4_KBytes(f32Bytes(make([]float32, 256)), dst))
		assert.Equal(t, byte(0xAB), dst[149])
	})

	t.Run("empty source is a no-op", func(t *testing.T) {
		assert.NoError(t, QuantizeF32ToQ4_KBytes(nil, nil))
	})

	t.Run("rejects bytes that are not whole float32 values", func(t *testing.T) {
		assert.ErrorContains(t, QuantizeF32ToQ4_KBytes(make([]byte, 1023), make([]byte, 144)), "whole number")
	})

	t.Run("rejects a value count that is not a multiple of 256", func(t *testing.T) {
		assert.ErrorContains(t, QuantizeF32ToQ4_KBytes(make([]byte, 255*4), make([]byte, 144)), "multiple of 256")
	})

	t.Run("rejects an undersized destination", func(t *testing.T) {
		assert.ErrorContains(t, QuantizeF32ToQ4_KBytes(make([]byte, 256*4), make([]byte, 100)), "too small")
	})
}

func Test_bestFitQ4(t *testing.T) {
	t.Run("non-positive scale is returned unchanged", func(t *testing.T) {
		s, m := bestFitQ4([]float32{1, 2}, 0, 0.5)
		assert.Equal(t, float32(0), s)
		assert.Equal(t, float32(0.5), m)
		s, m = bestFitQ4([]float32{1, 2}, -1, 0.5)
		assert.Equal(t, float32(-1), s)
		assert.Equal(t, float32(0.5), m)
	})

	t.Run("a shrunken scale is chosen when it fits better", func(t *testing.T) {
		vals := make([]float32, 16)
		for i := range vals {
			vals[i] = float32(i) * 0.85
		}
		s, m := bestFitQ4(vals, 1, 0)
		assert.InDelta(t, 0.85, s, 1e-6)
		assert.Equal(t, float32(0), m)
		assert.Less(t, fitErrQ4(vals, s, m), fitErrQ4(vals, 1, 0))
	})

	t.Run("the original scale is kept when already exact", func(t *testing.T) {
		vals := make([]float32, 16)
		for i := range vals {
			vals[i] = float32(i)
		}
		s, m := bestFitQ4(vals, 1, 0)
		assert.Equal(t, float32(1), s)
		assert.Equal(t, float32(0), m)
	})

	t.Run("never worse than the input and min is untouched", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		vals := make([]float32, 32)
		for i := range vals {
			vals[i] = float32(r.NormFloat64())
		}
		s, m := bestFitQ4(vals, 0.3, 1.2)
		assert.LessOrEqual(t, fitErrQ4(vals, s, m), fitErrQ4(vals, 0.3, 1.2))
		assert.Equal(t, float32(1.2), m)
		assert.GreaterOrEqual(t, s, float32(0.3*0.85)-1e-6)
		assert.LessOrEqual(t, s, float32(0.3))
	})
}

func Test_fitErrQ4(t *testing.T) {
	t.Run("zero error when values sit on the grid", func(t *testing.T) {
		assert.Equal(t, float32(0), fitErrQ4([]float32{0, 1, 2, 15}, 1, 0))
	})
	t.Run("sums squared error", func(t *testing.T) {
		// 0.5 -> q=1 -> reconstructs 1.0, error 0.5, squared 0.25
		assert.InDelta(t, 0.25, fitErrQ4([]float32{0.5}, 1, 0), 1e-6)
		assert.InDelta(t, 0.5, fitErrQ4([]float32{0.5, 0.5}, 1, 0), 1e-6)
	})
	t.Run("min offsets the grid", func(t *testing.T) {
		assert.Equal(t, float32(0), fitErrQ4([]float32{-1, 0, 1}, 1, 1))
	})
	t.Run("empty slice has no error", func(t *testing.T) {
		assert.Equal(t, float32(0), fitErrQ4(nil, 1, 0))
	})
	t.Run("clipped values contribute their overshoot", func(t *testing.T) {
		assert.InDelta(t, 25, fitErrQ4([]float32{20}, 1, 0), 1e-4)
	})
}

func Test_quant6(t *testing.T) {
	cases := []struct {
		name    string
		v, step float32
		want    uint8
	}{
		{"zero", 0, 1, 0},
		{"rounds down", 2.4, 1, 2},
		{"rounds half up", 2.5, 1, 3},
		{"exact", 40, 2, 20},
		{"clamps high", 1000, 1, 63},
		{"max code", 63, 1, 63},
		{"negative clamps to zero", -5, 1, 0},
		{"zero step", 5, 0, 0},
		{"negative step", 5, -1, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, quant6(c.v, c.step))
		})
	}
}

func Test_quant4(t *testing.T) {
	cases := []struct {
		name          string
		v, scale, min float32
		want          uint8
	}{
		{"on the grid", 3, 1, 0, 3},
		{"rounds half up", 2.5, 1, 0, 3},
		{"min shifts the grid", 0.5, 1, 0.5, 1},
		{"clamps high", 20, 1, 0, 15},
		{"max code", 15, 1, 0, 15},
		{"negative clamps to zero", -1, 1, 0, 0},
		{"zero scale", 3, 0, 0, 0},
		{"negative scale", 3, -1, 0, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, quant4(c.v, c.scale, c.min))
		})
	}
}
