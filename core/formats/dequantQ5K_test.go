package formats

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

// q5kBlock is one Q5_K block with d = 1, dmin = 0, every scale 1, low nibble 1 and high nibble 2 everywhere, and no high bits.
func q5kBlock() []byte {
	b := make([]byte, 176)
	binary.LittleEndian.PutUint16(b[0:2], 0x3C00) // d = 1 (binary16)
	for j := 0; j < 4; j++ {
		b[4+j] = 1  // scales of sub-blocks 0..3
		b[12+j] = 1 // scales of sub-blocks 4..7 (low nibble), mins 0
	}
	for i := 48; i < 176; i++ {
		b[i] = 0x21
	}
	return b
}

func q5kFloat(dst []byte, i int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(dst[4*i:]))
}

func TestDequantizeQ5_KToF32Bytes(t *testing.T) {
	src := q5kBlock()
	dst := make([]byte, 256*4)
	require.NoError(t, DequantizeQ5_KToF32Bytes(src, dst))
	require.Equal(t, float32(1), q5kFloat(dst, 0), "low nibble of the first half")
	require.Equal(t, float32(2), q5kFloat(dst, 32), "high nibble of the second half")
	require.Equal(t, float32(2), q5kFloat(dst, 255))

	src[16] = 1 // high bit of weight 0 (first 32 of the first 64)
	require.NoError(t, DequantizeQ5_KToF32Bytes(src, dst))
	require.Equal(t, float32(17), q5kFloat(dst, 0))

	require.NoError(t, DequantizeTensor(TensorInfo{Name: "t", Type: 13, Data: q5kBlock()}, dst), "DequantizeTensor handles Q5_K")
	require.Error(t, DequantizeQ5_KToF32Bytes(src[:100], dst))
	require.Error(t, DequantizeQ5_KToF32Bytes(src, dst[:16]))
}
