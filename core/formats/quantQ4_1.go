package formats

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// QuantizeF32ToQ4_1Blocks quantizes src (a whole number of 32-value blocks) to ggml block_q4_1 into dst
// (len(src)/32*20 bytes): per block d = (max - min) / 15 and m = min as fp16, element j in the low nibble of byte j
// for j < 16 and in the high nibble of byte j-16 above (quantize_row_q4_1_ref).
func QuantizeF32ToQ4_1Blocks(src []float32, dst []byte) error {
	if len(src)%32 != 0 {
		return fmt.Errorf("Q4_1: %d values are not a whole number of 32-value blocks", len(src))
	}
	nb := len(src) / 32
	if len(dst) < nb*20 {
		return fmt.Errorf("Q4_1: destination holds %d bytes, need %d", len(dst), nb*20)
	}
	for b := 0; b < nb; b++ {
		x := src[b*32 : b*32+32]
		mn, mx := float32(math.Inf(1)), float32(math.Inf(-1))
		for _, v := range x {
			mn = min(mn, v)
			mx = max(mx, v)
		}
		d := (mx - mn) / 15
		id := float32(0)
		if d != 0 {
			id = 1 / d
		}
		o := dst[b*20 : b*20+20]
		binary.LittleEndian.PutUint16(o[0:], Float32ToFloat16(d))
		binary.LittleEndian.PutUint16(o[2:], Float32ToFloat16(mn))
		for j := 0; j < 16; j++ {
			q0 := min(15, int((x[j]-mn)*id+0.5))
			q1 := min(15, int((x[j+16]-mn)*id+0.5))
			o[4+j] = intconv.Wrap[byte](q0) | intconv.Wrap[byte](q1)<<4
		}
	}
	return nil
}

// Q4_1BytesForElemCount is the block_q4_1 size of n values (n a multiple of 32).
func Q4_1BytesForElemCount(n int) int64 { return int64(n/32) * 20 }

// mxfp4Values are the e2m1 codes of ggml's kvalues_mxfp4 (twice the real values; the block scale is halved to match).
var mxfp4Values = [16]float32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

// DequantizeMXFP4ToF32Bytes dequantizes ggml block_mxfp4 (17 B per 32 values: e8m0 exponent, 16 bytes of e2m1 nibble pairs;
// value j in the low nibble of byte j, j+16 in the high nibble) to little-endian f32 bytes.
func DequantizeMXFP4ToF32Bytes(src []byte, dst []byte) error {
	if len(src)%17 != 0 {
		return fmt.Errorf("MXFP4 source size (%d) must be a multiple of 17 bytes", len(src))
	}
	nb := len(src) / 17
	if len(dst) < nb*32*4 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), nb*32*4)
	}
	for b := 0; b < nb; b++ {
		blk := src[b*17 : b*17+17]
		e := uint32(blk[0])
		var bits uint32
		if e < 2 {
			bits = 0x00200000 << e
		} else {
			bits = (e - 1) << 23
		}
		d := math.Float32frombits(bits)
		out := dst[b*128:]
		for j := 0; j < 16; j++ {
			binary.LittleEndian.PutUint32(out[j*4:], math.Float32bits(d*mxfp4Values[blk[1+j]&0x0F]))
			binary.LittleEndian.PutUint32(out[(j+16)*4:], math.Float32bits(d*mxfp4Values[blk[1+j]>>4]))
		}
	}
	return nil
}
