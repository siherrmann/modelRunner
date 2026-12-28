package formats

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// The ternary GGUF types of the TernaryNet llama.cpp fork (ggml-common.h there): every weight is a small integer code
// times a scale, the codes packed as base-3 (or base-5) digits of byte fractions. T3_2 and P5_1 stay packed and run in
// gpuer's MoE tier kernels; U27_1 and U81_1 hold codes that fit int8 with one fp16 scale per 128 weights, so they are
// repacked bit-exactly into Q8_0.
const (
	// GGML_TYPE_P5_1 is the five-level type: 128 weights in {-2..2} * d, 40 bytes.
	GGML_TYPE_P5_1 uint32 = 64
	// GGML_TYPE_U27_1 is the 27-level type: 128 weights in {-13..13} * d, 80 bytes.
	GGML_TYPE_U27_1 uint32 = 66
	// GGML_TYPE_T3_2 is the ternary type: 512 weights in {-1, 0, 1} times one grid scale per 128, 108 bytes.
	GGML_TYPE_T3_2 uint32 = 67
	// GGML_TYPE_U81_1 is the 81-level type: 128 weights in {-40..40} * d, 108 bytes.
	GGML_TYPE_U81_1 uint32 = 68
)

// tritDigit is digit n (0 most significant) of a byte that stores trits as ceil(256 q / 3^m).
func tritDigit(b byte, n int) int {
	pw := [5]int{1, 3, 9, 27, 81}
	return ((int(b) * pw[n]) & 0xFF) * 3 >> 8
}

// tritChunk writes the 32 trits (0..2) of chunk c of one 128-trit part, from its 24 five-trit bytes qs and its two
// four-trit bytes qh: weight 4i+l is qs[4c+l] digit i for i <= 4, qs[16+2c] / qs[17+2c] digit l for i = 5, 6, and for
// i = 7 qs[16+2c+l] digit 4 (l < 2) or qh[c/2] digit 2(c%2)+l-2.
func tritChunk(qs, qh []byte, c int, t *[32]int) {
	for i := 0; i < 5; i++ {
		for l := 0; l < 4; l++ {
			t[4*i+l] = tritDigit(qs[4*c+l], i)
		}
	}
	x0, x1, s, p := qs[16+2*c], qs[17+2*c], qh[c>>1], 2*(c&1)
	for l := 0; l < 4; l++ {
		t[20+l] = tritDigit(x0, l)
		t[24+l] = tritDigit(x1, l)
	}
	t[28], t[29] = tritDigit(x0, 4), tritDigit(x1, 4)
	t[30], t[31] = tritDigit(s, p), tritDigit(s, p+1)
}

// tritPart locates one ternary part of a U27_1 / U81_1 block: the offsets of its 24 qs and 2 qh bytes.
type tritPart struct{ qs, qh int }

// uParts are the parts of a U81_1 block, most significant first; U27_1 uses the first three.
var uParts = [4]tritPart{{4, 2}, {28, 52}, {56, 54}, {80, 104}}

// uCodes writes the 128 codes of one U27_1 (parts 3) or U81_1 (parts 4) block: sum of 3^(parts-1-j) (trit_j - 1).
func uCodes(blk []byte, parts int, q *[128]int8) {
	var t [32]int
	for c := 0; c < 4; c++ {
		var acc [32]int
		for j := 0; j < parts; j++ {
			tritChunk(blk[uParts[j].qs:uParts[j].qs+24], blk[uParts[j].qh:uParts[j].qh+2], c, &t)
			for r := range acc {
				acc[r] = 3*acc[r] + t[r] - 1
			}
		}
		for r, v := range acc {
			q[32*c+r] = intconv.Wrap[int8](v)
		}
	}
}

// uFormat is the block geometry of U27_1 / U81_1: bytes per block and ternary parts.
func uFormat(ggmlType uint32) (blockBytes, parts int, err error) {
	switch ggmlType {
	case GGML_TYPE_U27_1:
		return 80, 3, nil
	case GGML_TYPE_U81_1:
		return 108, 4, nil
	}
	return 0, 0, fmt.Errorf("ggml type %d is not U27_1 or U81_1", ggmlType)
}

// RepackUToQ8_0Bytes rewrites U27_1 or U81_1 blocks as Q8_0 blocks, bit-exactly: each 128-weight block becomes four
// Q8_0 blocks carrying its fp16 scale and its codes, which fit int8. dst holds len(src)/blockBytes*4*34 bytes.
func RepackUToQ8_0Bytes(ggmlType uint32, src, dst []byte) error {
	bb, parts, err := uFormat(ggmlType)
	if err != nil {
		return err
	}
	if len(src)%bb != 0 {
		return fmt.Errorf("source size (%d) must be a multiple of %d bytes", len(src), bb)
	}
	n := len(src) / bb
	if len(dst) < n*4*34 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), n*4*34)
	}
	var q [128]int8
	for i := 0; i < n; i++ {
		blk := src[i*bb : (i+1)*bb]
		uCodes(blk, parts, &q)
		for c := 0; c < 4; c++ {
			out := dst[(4*i+c)*34:]
			out[0], out[1] = blk[0], blk[1]
			for r := 0; r < 32; r++ {
				out[2+r] = intconv.Wrap[byte](q[32*c+r])
			}
		}
	}
	return nil
}

// DequantizeUToF32Bytes decodes U27_1 or U81_1 blocks to little-endian float32: code times the fp16 block scale.
func DequantizeUToF32Bytes(ggmlType uint32, src, dst []byte) error {
	bb, parts, err := uFormat(ggmlType)
	if err != nil {
		return err
	}
	if len(src)%bb != 0 {
		return fmt.Errorf("source size (%d) must be a multiple of %d bytes", len(src), bb)
	}
	n := len(src) / bb
	if len(dst) < n*128*4 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), n*128*4)
	}
	var q [128]int8
	for i := 0; i < n; i++ {
		blk := src[i*bb : (i+1)*bb]
		d := Float16ToFloat32(binary.LittleEndian.Uint16(blk))
		uCodes(blk, parts, &q)
		for r, v := range q {
			binary.LittleEndian.PutUint32(dst[(128*i+r)*4:], math.Float32bits(float32(v)*d))
		}
	}
	return nil
}

// DequantizeT3_2ToF32Bytes decodes T3_2 blocks to little-endian float32: per 128-weight sub-block s the trit minus one
// times the grid scale of code k[s] (backend.T3_2Grid).
func DequantizeT3_2ToF32Bytes(src, dst []byte) error {
	if len(src)%108 != 0 {
		return fmt.Errorf("T3_2 source size (%d) must be a multiple of 108 bytes", len(src))
	}
	n := len(src) / 108
	if len(dst) < n*512*4 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), n*512*4)
	}
	var t [32]int
	for i := 0; i < n; i++ {
		blk := src[i*108:]
		for s := 0; s < 4; s++ {
			d := backend.T3_2Grid(blk[s])
			for c := 0; c < 4; c++ {
				tritChunk(blk[12+24*s:36+24*s], blk[4+2*s:6+2*s], c, &t)
				for r, v := range t {
					binary.LittleEndian.PutUint32(dst[(512*i+128*s+32*c+r)*4:], math.Float32bits(float32(v-1)*d))
				}
			}
		}
	}
	return nil
}

// p5Digits writes n base-5 digits (0..4, most significant first) of the fraction g/256 to out at stride 4.
func p5Digits(g uint32, n int, out []int) {
	for k := 0; k < n; k++ {
		g *= 5
		out[4*k] = int(g>>8) - 2
		g &= 0xFF
	}
}

// DequantizeP5_1ToF32Bytes decodes P5_1 blocks to little-endian float32. Per 32-weight chunk c and lane j, code byte
// A = qs[8c+j] holds weights j, 4+j, 8+j and B = qs[8c+4+j] weights 12+j, 16+j, 20+j as base-5 fractions in their top 7
// bits; the pair 24+j, 28+j is a 5-bit fraction whose low bits are the low bits of A and B and whose top 3 bits come
// from the 48-bit field qs[32..37] (12 bits per chunk, 3 per lane). The fp16 scale is at byte 38.
func DequantizeP5_1ToF32Bytes(src, dst []byte) error {
	if len(src)%40 != 0 {
		return fmt.Errorf("P5_1 source size (%d) must be a multiple of 40 bytes", len(src))
	}
	n := len(src) / 40
	if len(dst) < n*128*4 {
		return fmt.Errorf("destination slice size (%d) too small, need at least %d bytes", len(dst), n*128*4)
	}
	var codes [128]int
	for i := 0; i < n; i++ {
		blk := src[i*40 : (i+1)*40]
		d := Float16ToFloat32(binary.LittleEndian.Uint16(blk[38:]))
		var h uint64
		for k := 0; k < 6; k++ {
			h |= uint64(blk[32+k]) << (8 * k)
		}
		for c := 0; c < 4; c++ {
			w := codes[32*c:]
			for j := 0; j < 4; j++ {
				a, b := uint32(blk[8*c+j]), uint32(blk[8*c+4+j])
				p5Digits(a&0xFE, 3, w[j:])
				p5Digits(b&0xFE, 3, w[12+j:])
				p5Digits((a&1|(b&1)<<1|intconv.Wrap[uint32](h>>(12*c+3*j))&7<<2)<<3, 2, w[24+j:])
			}
		}
		for r, v := range codes {
			binary.LittleEndian.PutUint32(dst[(128*i+r)*4:], math.Float32bits(float32(v)*d))
		}
	}
	return nil
}
