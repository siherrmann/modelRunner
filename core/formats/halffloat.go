package formats

import (
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/membytes"
)

// TODO: add comment
func DecodeFloat16OrBF16(u16 uint16, quantType uint32) float32 {
	if quantType == 30 || quantType == 16 {
		return math.Float32frombits(uint32(u16) << 16)
	}
	sign := uint32(u16>>15) & 0x0001
	exp := uint32(u16>>10) & 0x001F
	mant := uint32(u16) & 0x03FF

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x03FF
	case 31:
		if mant == 0 {
			return math.Float32frombits((sign << 31) | 0x7F800000)
		}
		return float32(math.NaN())
	}

	exp = exp + (127 - 15)
	mant = mant << 13
	return math.Float32frombits((sign << 31) | (exp << 23) | mant)
}

// TODO: add comment
func F16ToFloat32(u16 uint16) float32 {
	return DecodeFloat16OrBF16(u16, 0)
}

// TODO: add comment
func Float32ToBF16(f float32) uint16 {
	return uint16(math.Float32bits(f) >> 16)
}

// TODO: add comment
func Float32SliceToBytes(slice []float32) []byte {
	return membytes.Of(slice)
}

// TODO: add comment
func Float32ToFloat16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int32((b>>23)&0xFF) - 127 + 15
	mant := b & 0x7FFFFF

	switch {
	case (b>>23)&0xFF == 0xFF:
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	case exp >= 0x1F:
		return sign | 0x7C00
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - exp)
		half := uint32(1) << (shift - 1)
		rounded := (mant + half - 1 + ((mant >> shift) & 1)) >> shift
		return sign | intconv.Wrap[uint16](rounded)
	default:
		rounded := (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13
		if rounded&0x400 != 0 {
			return sign | uint16((exp+1)<<10)
		}
		return sign | uint16(exp<<10) | uint16(rounded)
	}
}
