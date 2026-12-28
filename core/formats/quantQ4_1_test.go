package formats

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDequantizeMXFP4ToF32Bytes(t *testing.T) {
	block := []byte{129, 0x91, 0xf7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x2c} // exponent 1: the codes times 2
	t.Run("low nibbles first, then the high ones", func(t *testing.T) {
		out := make([]byte, 128)
		require.NoError(t, DequantizeMXFP4ToF32Bytes(block, out))
		want := make([]float32, 32)
		want[0], want[16], want[1], want[17], want[15], want[31] = 2, -2, 24, -24, -8, 4
		for i, w := range want {
			assert.Equal(t, w, math.Float32frombits(binary.LittleEndian.Uint32(out[4*i:])), i)
		}
	})
	t.Run("sizes that do not fit", func(t *testing.T) {
		assert.Error(t, DequantizeMXFP4ToF32Bytes(block[:16], make([]byte, 128)))
		assert.Error(t, DequantizeMXFP4ToF32Bytes(block, make([]byte, 127)))
	})
}

func TestQuantizeF32ToQ4_1Blocks(t *testing.T) {
	t.Run("the 16 levels between minimum and maximum survive", func(t *testing.T) {
		src := make([]float32, 64)
		for i := range src {
			src[i] = float32(i%16) - 4
		}
		dst, back := make([]byte, Q4_1BytesForElemCount(len(src))), make([]byte, len(src)*4)
		require.NoError(t, QuantizeF32ToQ4_1Blocks(src, dst))
		require.NoError(t, DequantizeQ4_1ToF32Bytes(dst, back))
		for i, want := range src {
			assert.Equal(t, want, math.Float32frombits(binary.LittleEndian.Uint32(back[i*4:])), i)
		}
	})
	t.Run("a constant block", func(t *testing.T) {
		dst := make([]byte, 20)
		require.NoError(t, QuantizeF32ToQ4_1Blocks(make([]float32, 32), dst))
		assert.Equal(t, make([]byte, 20), dst)
	})
	t.Run("lengths that do not fit are errors", func(t *testing.T) {
		assert.Error(t, QuantizeF32ToQ4_1Blocks(make([]float32, 31), make([]byte, 20)))
		assert.Error(t, QuantizeF32ToQ4_1Blocks(make([]float32, 64), make([]byte, 20)))
	})
}

func TestQ4_1BytesForElemCount(t *testing.T) {
	t.Run("20 bytes a block of 32 values", func(t *testing.T) {
		assert.EqualValues(t, 0, Q4_1BytesForElemCount(0))
		assert.EqualValues(t, 40, Q4_1BytesForElemCount(64))
	})
}
