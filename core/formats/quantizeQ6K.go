package formats

import (
	"encoding/binary"
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// QuantizeQ6_K packs src (whole blocks of 256 values) into Q6_K: 6-bit codes with an 8-bit scale per 16 values.
func QuantizeQ6_K(src []float32, dst []byte) {
	for b := 0; b < len(src)/256; b++ {
		x, out := src[b*256:][:256], dst[b*210:][:210]
		var scale [16]float32
		var largest float32
		for g := range scale {
			scale[g] = bestScale6(x[g*16:][:16])
			if math.Abs(float64(scale[g])) > math.Abs(float64(largest)) {
				largest = scale[g]
			}
		}
		clear(out)
		half := Float32ToFloat16(-largest / 128) // the largest scale becomes -128, the end of the range that reaches further
		binary.LittleEndian.PutUint16(out[208:], half)
		d := F16ToFloat32(half)
		if d == 0 {
			continue
		}
		for g, s := range scale {
			q := int8(max(-128, min(127, math.RoundToEven(float64(s/d)))))
			out[192+g] = intconv.Wrap[byte](q)
			step := d * float32(q)
			for i, v := range x[g*16:][:16] {
				code := intconv.Wrap[uint8](code6(v, step) + 32)
				at := g*16 + i
				n, part, l := at/128, at/32%4, at%32
				out[n*64+part%2*32+l] |= code & 15 << (part / 2 * 4)
				out[128+n*32+l] |= code >> 4 << (2 * part)
			}
		}
	}
}

// code6 is the 6-bit code (-32..31) nearest to v / step.
func code6(v, step float32) int {
	if step == 0 {
		return 0
	}
	return int(max(-32, min(31, math.RoundToEven(float64(v/step)))))
}

// bestScale6 finds the scale with the least squared error for 6-bit codes. The value furthest from zero gets a code around -32; for each of
// these the least-squares scale of the resulting codes is tried.
func bestScale6(x []float32) (scale float32) {
	var far float32
	for _, v := range x {
		if math.Abs(float64(v)) > math.Abs(float64(far)) {
			far = v
		}
	}
	if far == 0 {
		return 0
	}
	var best float32
	for _, code := range [...]float32{-32, -31.4, -30.8, -32.6, -33.2} {
		inv := code / far
		var xq, qq float32
		for _, v := range x {
			q := v * inv
			if q < 0 {
				q -= 0.5
			} else {
				q += 0.5
			}
			c := float32(max(-32, min(31, int(q))))
			xq += v * c
			qq += c * c
		}
		if qq > 0 && xq*xq > best*qq { // the error of the least-squares scale is sum(x^2) - xq^2/qq
			best, scale = xq*xq/qq, xq/qq
		}
	}
	return scale
}
