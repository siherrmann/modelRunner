package formats

import (
	"encoding/binary"
	"fmt"
	"math"
)

// DequantizeQ5_KToF32Bytes decodes Q5_K blocks (256 weights in 176 bytes: d, dmin, 12 bytes of 6-bit scales and mins, 32 bytes of high
// bits, 128 bytes of low nibbles) into little-endian float32 bytes, following ggml's dequantize_row_q5_K. Gemma 4 stores its per-layer
// embedding table in it.
func DequantizeQ5_KToF32Bytes(src []byte, dst []byte) error {
	const block, blockLen = 256, 176
	if len(src)%blockLen != 0 {
		return fmt.Errorf("Q5_K source size (%d) must be a multiple of %d bytes", len(src), blockLen)
	}
	n := len(src) / blockLen
	if len(dst) < n*block*4 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), n*block*4)
	}
	scaleMin := func(j int, q []byte) (float32, float32) {
		if j < 4 {
			return float32(q[j] & 63), float32(q[j+4] & 63)
		}
		return float32((q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)), float32((q[j+4] >> 4) | ((q[j] >> 6) << 4))
	}
	put := func(i int, v float32) error {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("Q5_K: decoded a non-finite value")
		}
		binary.LittleEndian.PutUint32(dst[4*i:], math.Float32bits(v))
		return nil
	}
	for b := 0; b < n; b++ {
		blk := src[b*blockLen : (b+1)*blockLen]
		d := Float16ToFloat32(binary.LittleEndian.Uint16(blk[0:2]))
		dmin := Float16ToFloat32(binary.LittleEndian.Uint16(blk[2:4]))
		scales, qh, ql := blk[4:16], blk[16:48], blk[48:176]
		base := b * block
		is, off := 0, 0
		u1, u2 := byte(1), byte(2)
		for j := 0; j < block; j += 64 {
			sc1, m1 := scaleMin(is, scales)
			sc2, m2 := scaleMin(is+1, scales)
			d1, mm1 := d*sc1, dmin*m1
			d2, mm2 := d*sc2, dmin*m2
			for l := 0; l < 32; l++ {
				hi := float32(0)
				if qh[l]&u1 != 0 {
					hi = 16
				}
				if err := put(base+j+l, d1*(float32(ql[off+l]&0xF)+hi)-mm1); err != nil {
					return err
				}
			}
			for l := 0; l < 32; l++ {
				hi := float32(0)
				if qh[l]&u2 != 0 {
					hi = 16
				}
				if err := put(base+j+32+l, d2*(float32(ql[off+l]>>4)+hi)-mm2); err != nil {
					return err
				}
			}
			off += 32
			is += 2
			u1 <<= 2
			u2 <<= 2
		}
	}
	return nil
}
