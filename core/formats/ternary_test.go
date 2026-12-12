package formats

import (
	"encoding/binary"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// tritByte packs trits d (0..2, digit 0 most significant) as ggml-common.h states it: ceil(256 q / 3^n).
func tritByte(d ...int) byte {
	q, p := 0, 1
	for _, v := range d {
		q = 3*q + v
		p *= 3
	}
	return byte((256*q + p - 1) / p)
}

// packTritPart lays 128 trits (weight order) out as ggml-common.h states it: 24 five-trit bytes and 2 four-trit bytes.
func packTritPart(t []int) (qs [24]byte, qh [2]byte) {
	for c := 0; c < 4; c++ {
		w := t[32*c:]
		for l := 0; l < 4; l++ {
			qs[4*c+l] = tritByte(w[l], w[4+l], w[8+l], w[12+l], w[16+l])
		}
		qs[16+2*c] = tritByte(w[20], w[21], w[22], w[23], w[28])
		qs[17+2*c] = tritByte(w[24], w[25], w[26], w[27], w[29])
	}
	for h := 0; h < 2; h++ {
		a, b := t[64*h:], t[64*h+32:]
		qh[h] = tritByte(a[30], a[31], b[30], b[31])
	}
	return qs, qh
}

// encodeU packs 128 codes into one U27_1 (parts 3) or U81_1 (parts 4) block with fp16 scale d.
func encodeU(codes []int, parts int, d uint16) []byte {
	blk := make([]byte, map[int]int{3: 80, 4: 108}[parts])
	binary.LittleEndian.PutUint16(blk, d)
	half := (pow3(parts) - 1) / 2
	for j := 0; j < parts; j++ {
		t := make([]int, 128)
		for i, c := range codes {
			t[i] = (c + half) / pow3(parts-1-j) % 3
		}
		qs, qh := packTritPart(t)
		copy(blk[uParts[j].qs:], qs[:])
		copy(blk[uParts[j].qh:], qh[:])
	}
	return blk
}

func pow3(n int) int {
	p := 1
	for ; n > 0; n-- {
		p *= 3
	}
	return p
}

// encodeT3_2 packs 512 codes (-1..1) and four grid codes into one T3_2 block.
func encodeT3_2(codes []int, k [4]byte) []byte {
	blk := make([]byte, 108)
	copy(blk, k[:])
	for s := 0; s < 4; s++ {
		t := make([]int, 128)
		for i := range t {
			t[i] = codes[128*s+i] + 1
		}
		qs, qh := packTritPart(t)
		copy(blk[4+2*s:], qh[:])
		copy(blk[12+24*s:], qs[:])
	}
	return blk
}

// encodeP5_1 packs 128 codes (-2..2) and an fp16 scale into one P5_1 block, as ggml-common.h states it.
func encodeP5_1(codes []int, d uint16) []byte {
	blk := make([]byte, 40)
	frac := func(q, den, scale int) int { return (q*scale + den - 1) / den }
	var h uint64
	for c := 0; c < 4; c++ {
		u := func(i int) int { return codes[32*c+i] + 2 }
		for j := 0; j < 4; j++ {
			p := frac(5*u(24+j)+u(28+j), 25, 32)
			blk[8*c+j] = byte(frac(25*u(j)+5*u(4+j)+u(8+j), 125, 128)<<1 | p&1)
			blk[8*c+4+j] = byte(frac(25*u(12+j)+5*u(16+j)+u(20+j), 125, 128)<<1 | p>>1&1)
			h |= uint64(p>>2) << (12*c + 3*j)
		}
	}
	for i := 0; i < 6; i++ {
		blk[32+i] = byte(h >> (8 * i))
	}
	binary.LittleEndian.PutUint16(blk[38:], d)
	return blk
}

func randCodes(r *rand.Rand, n, lim int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = r.Intn(2*lim+1) - lim
	}
	return out
}

func TestTritDigit(t *testing.T) {
	t.Run("reads every digit of every packed byte back", func(t *testing.T) {
		for v := 0; v < 243; v++ {
			d := []int{v / 81, v / 27 % 3, v / 9 % 3, v / 3 % 3, v % 3}
			for n := range d {
				assert.Equal(t, d[n], tritDigit(tritByte(d...), n), "value %d digit %d", v, n)
			}
		}
	})
}

func TestTritChunk(t *testing.T) {
	t.Run("places every trit of a part at its weight", func(t *testing.T) {
		trits := randCodes(rand.New(rand.NewSource(1)), 128, 1)
		for i := range trits {
			trits[i]++
		}
		qs, qh := packTritPart(trits)
		for c := 0; c < 4; c++ {
			var got [32]int
			tritChunk(qs[:], qh[:], c, &got)
			assert.Equal(t, trits[32*c:32*c+32], got[:], "chunk %d", c)
		}
	})
}

func TestUCodes(t *testing.T) {
	for _, tc := range []struct {
		name       string
		parts, lim int
	}{{"u27_1 codes span -13..13", 3, 13}, {"u81_1 codes span -40..40", 4, 40}} {
		t.Run(tc.name, func(t *testing.T) {
			codes := randCodes(rand.New(rand.NewSource(2)), 128, tc.lim)
			codes[0], codes[1] = -tc.lim, tc.lim
			var q [128]int8
			uCodes(encodeU(codes, tc.parts, 0x3c00), tc.parts, &q)
			for i, c := range codes {
				assert.Equal(t, int8(c), q[i], "weight %d", i)
			}
		})
	}
}

func TestUFormat(t *testing.T) {
	t.Run("knows both block sizes", func(t *testing.T) {
		bb, parts, err := uFormat(GGML_TYPE_U27_1)
		require.NoError(t, err)
		assert.Equal(t, [2]int{80, 3}, [2]int{bb, parts})
		bb, parts, err = uFormat(GGML_TYPE_U81_1)
		require.NoError(t, err)
		assert.Equal(t, [2]int{108, 4}, [2]int{bb, parts})
	})

	t.Run("refuses another type", func(t *testing.T) {
		_, _, err := uFormat(8)
		require.Error(t, err)
	})
}

func TestRepackUToQ8_0Bytes(t *testing.T) {
	t.Run("q8_0 decodes to the same values as the source", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		for _, typ := range []uint32{GGML_TYPE_U27_1, GGML_TYPE_U81_1} {
			_, parts, _ := uFormat(typ)
			lim := (pow3(parts) - 1) / 2
			src := append(encodeU(randCodes(r, 128, lim), parts, 0x2e66), encodeU(randCodes(r, 128, lim), parts, 0xa412)...)
			q8 := make([]byte, 8*34)
			require.NoError(t, RepackUToQ8_0Bytes(typ, src, q8))
			want, got := make([]byte, 256*4), make([]byte, 256*4)
			require.NoError(t, DequantizeUToF32Bytes(typ, src, want))
			require.NoError(t, DequantizeQ8_0ToF32Bytes(q8, got))
			assert.Equal(t, want, got, "type %d", typ)
		}
	})

	t.Run("refuses a partial block and a short destination", func(t *testing.T) {
		require.Error(t, RepackUToQ8_0Bytes(GGML_TYPE_U27_1, make([]byte, 79), make([]byte, 136)))
		require.Error(t, RepackUToQ8_0Bytes(GGML_TYPE_U27_1, make([]byte, 80), make([]byte, 135)))
	})
}

func TestDequantizeUToF32Bytes(t *testing.T) {
	t.Run("each code times the block scale", func(t *testing.T) {
		codes := randCodes(rand.New(rand.NewSource(4)), 128, 40)
		dst := make([]byte, 512)
		require.NoError(t, DequantizeUToF32Bytes(GGML_TYPE_U81_1, encodeU(codes, 4, 0xb800), dst)) // -0.5
		for i, v := range bytesF32(dst) {
			assert.Equal(t, float32(codes[i])*-0.5, v, "weight %d", i)
		}
	})

	t.Run("refuses a short destination", func(t *testing.T) {
		require.Error(t, DequantizeUToF32Bytes(GGML_TYPE_U27_1, make([]byte, 80), make([]byte, 511)))
	})
}

func TestDequantizeT3_2ToF32Bytes(t *testing.T) {
	t.Run("each code times its sub-block's grid scale", func(t *testing.T) {
		codes := randCodes(rand.New(rand.NewSource(5)), 512, 1)
		k := [4]byte{0, 8, 200, 255}
		dst := make([]byte, 2048)
		require.NoError(t, DequantizeT3_2ToF32Bytes(encodeT3_2(codes, k), dst))
		for i, v := range bytesF32(dst) {
			assert.Equal(t, float32(codes[i])*backend.T3_2Grid(k[i/128]), v, "weight %d", i)
		}
	})

	t.Run("refuses a partial block", func(t *testing.T) {
		require.Error(t, DequantizeT3_2ToF32Bytes(make([]byte, 107), make([]byte, 2048)))
	})
}

func TestP5Digits(t *testing.T) {
	t.Run("reads the base-5 digits of a packed fraction", func(t *testing.T) {
		out := make([]int, 9)
		p5Digits(uint32((25*4+5*0+3)*128+124)/125<<1, 3, out) // codes 2, -2, 1: ceil(128 q / 125) in the top 7 bits
		assert.Equal(t, []int{2, -2, 1}, []int{out[0], out[4], out[8]})
	})
}

func TestDequantizeP5_1ToF32Bytes(t *testing.T) {
	t.Run("each code times the block scale", func(t *testing.T) {
		codes := randCodes(rand.New(rand.NewSource(6)), 256, 2)
		src := append(encodeP5_1(codes[:128], 0x3c00), encodeP5_1(codes[128:], 0x3800)...) // 1, 0.5
		dst := make([]byte, 1024)
		require.NoError(t, DequantizeP5_1ToF32Bytes(src, dst))
		for i, v := range bytesF32(dst) {
			d := float32(1)
			if i >= 128 {
				d = 0.5
			}
			assert.Equal(t, float32(codes[i])*d, v, "weight %d", i)
		}
	})

	t.Run("refuses a partial block", func(t *testing.T) {
		require.Error(t, DequantizeP5_1ToF32Bytes(make([]byte, 39), make([]byte, 512)))
	})
}
