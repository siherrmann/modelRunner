package formats

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDecodeFloat16OrBF16(t *testing.T) {
	t.Run("BF16 quant tags take the top half of a binary32", func(t *testing.T) {
		for _, tag := range []uint32{16, 30} {
			assert.Equal(t, float32(1.0), DecodeFloat16OrBF16(0x3F80, tag), "tag %d", tag)
			assert.Equal(t, float32(-2.0), DecodeFloat16OrBF16(0xC000, tag), "tag %d", tag)
			assert.Equal(t, float32(0.0), DecodeFloat16OrBF16(0x0000, tag), "tag %d", tag)
		}
	})

	t.Run("any other tag decodes IEEE-754 binary16", func(t *testing.T) {
		assert.Equal(t, float32(0.0), DecodeFloat16OrBF16(0x0000, 1))
		assert.Equal(t, float32(1.0), DecodeFloat16OrBF16(0x3C00, 1))
		assert.Equal(t, float32(-1.0), DecodeFloat16OrBF16(0xBC00, 1))
		assert.Equal(t, float32(2.0), DecodeFloat16OrBF16(0x4000, 1))
		assert.Equal(t, float32(65504), DecodeFloat16OrBF16(0x7BFF, 1))
	})

	t.Run("negative zero keeps its sign", func(t *testing.T) {
		got := DecodeFloat16OrBF16(0x8000, 1)
		assert.Equal(t, float32(0), got)
		assert.True(t, math.Signbit(float64(got)), "-0.0 must not decode as +0.0")
	})

	t.Run("subnormals are renormalised, not flushed to zero", func(t *testing.T) {
		got := DecodeFloat16OrBF16(0x0001, 1)
		assert.NotZero(t, got)
		assert.InDelta(t, math.Pow(2, -24), float64(got), 1e-12)
		assert.InDelta(t, 1023*math.Pow(2, -24), float64(DecodeFloat16OrBF16(0x03FF, 1)), 1e-12)
	})

	t.Run("inf and NaN survive", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(DecodeFloat16OrBF16(0x7C00, 1)), 1))
		assert.True(t, math.IsInf(float64(DecodeFloat16OrBF16(0xFC00, 1)), -1))
		assert.True(t, math.IsNaN(float64(DecodeFloat16OrBF16(0x7C01, 1))))
	})
}

func TestF16ToFloat32(t *testing.T) {
	t.Run("matches the non-BF16 branch of DecodeFloat16OrBF16", func(t *testing.T) {
		for _, bits := range []uint16{0x0000, 0x0001, 0x3C00, 0xBC00, 0x7C00, 0x7C01} {
			a, b := F16ToFloat32(bits), DecodeFloat16OrBF16(bits, 0)
			if math.IsNaN(float64(a)) {
				assert.True(t, math.IsNaN(float64(b)))
				continue
			}
			assert.Equal(t, a, b, "bits %#04x", bits)
		}
	})

	t.Run("agrees with Float16ToFloat32 for every bit pattern", func(t *testing.T) {
		for i := 0; i <= 0xFFFF; i++ {
			a, b := F16ToFloat32(uint16(i)), Float16ToFloat32(uint16(i))
			if math.IsNaN(float64(a)) {
				if !assert.True(t, math.IsNaN(float64(b)), "bits %#04x", i) {
					return
				}
				continue
			}
			if !assert.Equal(t, a, b, "bits %#04x", i) {
				return
			}
		}
	})
}

func TestFloat32ToBF16(t *testing.T) {
	t.Run("exactly representable values round-trip", func(t *testing.T) {
		for _, f := range []float32{0, 1, -1, 2, -0.5, 65536} {
			assert.Equal(t, f, BF16ToFloat32(Float32ToBF16(f)), "%v", f)
		}
	})

	t.Run("keeps the top 16 bits", func(t *testing.T) {
		assert.Equal(t, uint16(0x3F80), Float32ToBF16(1.0))
		assert.Equal(t, uint16(0xC000), Float32ToBF16(-2.0))
		assert.Equal(t, uint16(0x0000), Float32ToBF16(0))
		assert.Equal(t, uint16(0x8000), Float32ToBF16(float32(math.Copysign(0, -1))))
	})

	t.Run("inexact values lose only low mantissa bits", func(t *testing.T) {
		assert.InDelta(t, 3.14159, float64(BF16ToFloat32(Float32ToBF16(3.14159))), 0.02)
	})

	t.Run("inf stays inf", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(BF16ToFloat32(Float32ToBF16(float32(math.Inf(1))))), 1))
		assert.True(t, math.IsInf(float64(BF16ToFloat32(Float32ToBF16(float32(math.Inf(-1))))), -1))
	})
}

func TestFloat32SliceToBytes(t *testing.T) {
	t.Run("nil and empty give nil", func(t *testing.T) {
		assert.Nil(t, Float32SliceToBytes(nil))
		assert.Nil(t, Float32SliceToBytes([]float32{}))
	})

	t.Run("length is four bytes per element", func(t *testing.T) {
		out := Float32SliceToBytes([]float32{1.0, -2.0, 0.5})
		assert.Len(t, out, 12)
	})

	t.Run("view aliases the input memory", func(t *testing.T) {
		in := []float32{1.0, -2.0, 0.5}
		out := Float32SliceToBytes(in)
		assert.Equal(t, f32Bytes(in), out)
		in[0] = 0
		assert.Equal(t, []byte{0, 0, 0, 0}, out[:4])
	})
}

func TestFloat32ToFloat16(t *testing.T) {
	t.Run("exact values", func(t *testing.T) {
		cases := []struct {
			name string
			in   float32
			want uint16
		}{
			{"zero", 0, 0x0000},
			{"one", 1, 0x3C00},
			{"minus one", -1, 0xBC00},
			{"two", 2, 0x4000},
			{"half", 0.5, 0x3800},
			{"max finite", 65504, 0x7BFF},
			{"smallest subnormal", float32(math.Pow(2, -24)), 0x0001},
			{"smallest normal", float32(math.Pow(2, -14)), 0x0400},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				assert.Equal(t, c.want, Float32ToFloat16(c.in))
			})
		}
	})

	t.Run("negative zero keeps its sign bit", func(t *testing.T) {
		assert.Equal(t, uint16(0x8000), Float32ToFloat16(float32(math.Copysign(0, -1))))
	})

	t.Run("overflow saturates to infinity", func(t *testing.T) {
		assert.Equal(t, uint16(0x7C00), Float32ToFloat16(1e10))
		assert.Equal(t, uint16(0xFC00), Float32ToFloat16(-1e10))
		assert.Equal(t, uint16(0x7C00), Float32ToFloat16(65520), "rounding carries into the exponent")
	})

	t.Run("inf and NaN", func(t *testing.T) {
		assert.Equal(t, uint16(0x7C00), Float32ToFloat16(float32(math.Inf(1))))
		assert.Equal(t, uint16(0xFC00), Float32ToFloat16(float32(math.Inf(-1))))
		nan := Float32ToFloat16(float32(math.NaN()))
		assert.Equal(t, uint16(0x7C00), nan&0x7C00)
		assert.NotZero(t, nan&0x03FF, "NaN must keep a non-zero mantissa")
	})

	t.Run("underflow flushes to signed zero", func(t *testing.T) {
		assert.Equal(t, uint16(0x0000), Float32ToFloat16(1e-10))
		assert.Equal(t, uint16(0x8000), Float32ToFloat16(-1e-10))
		assert.Equal(t, uint16(0x0000), Float32ToFloat16(float32(math.Pow(2, -25))), "tie rounds to even (zero)")
	})

	t.Run("rounds to nearest even", func(t *testing.T) {
		tie := float32(1 + math.Pow(2, -11))
		assert.Equal(t, uint16(0x3C00), Float32ToFloat16(tie), "tie to even stays at 1.0")
		assert.Equal(t, uint16(0x3C02), Float32ToFloat16(float32(1+3*math.Pow(2, -11))))
	})

	t.Run("every non-NaN binary16 value round-trips", func(t *testing.T) {
		for i := 0; i <= 0xFFFF; i++ {
			f := F16ToFloat32(uint16(i))
			if math.IsNaN(float64(f)) {
				continue
			}
			if !assert.Equal(t, uint16(i), Float32ToFloat16(f), "bits %#04x", i) {
				return
			}
		}
	})
}
