package formats

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDequantizeFP8BToF32Bytes(t *testing.T) {
	block := func(scale float32, codes ...byte) []byte {
		out := make([]byte, FP8B_BLOCK_BYTES)
		binary.LittleEndian.PutUint32(out, math.Float32bits(scale))
		copy(out[4:], codes)
		return out
	}
	t.Run("codes times the scale of their block", func(t *testing.T) {
		got := make([]float32, 256)
		require.NoError(t, DequantizeFP8BToF32Bytes(append(block(2, 0x38, 0xB0, 0x01, 0x7E), block(0.5, 0x38)...), Float32SliceToBytes(got)))
		assert.Equal(t, []float32{2, -1, 2.0 / 512, 896, 0}, got[:5])
		assert.Equal(t, []float32{0.5, 0}, got[128:130])
	})
	t.Run("sizes that do not fit", func(t *testing.T) {
		assert.ErrorContains(t, DequantizeFP8BToF32Bytes(make([]byte, 131), make([]byte, 512)), "no whole blocks")
		assert.ErrorContains(t, DequantizeFP8BToF32Bytes(make([]byte, 132), make([]byte, 511)), "do not fit")
	})
}

func TestPackFP8B(t *testing.T) {
	const rows, cols = 4, 256
	values := TensorInfo{Dims: []uint64{rows, cols}, Data: make([]byte, rows*cols)}
	for i := range values.Data {
		values.Data[i] = byte(0x30 + i%16)
	}
	scales := TensorInfo{Dims: []uint64{2, 2}, Data: Float32SliceToBytes([]float32{1, 2, 3, 4})}
	size := rows * cols / 128 * FP8B_BLOCK_BYTES
	t.Run("every block of 128 values gets the scale of its part of the matrix", func(t *testing.T) {
		dst, got := make([]byte, size), make([]float32, rows*cols)
		require.NoError(t, PackFP8B(values, scales, dst))
		require.NoError(t, DequantizeFP8BToF32Bytes(dst, Float32SliceToBytes(got)))
		for i, v := range got {
			r, c := i/cols, i%cols
			require.Equal(t, E4M3Values[values.Data[i]]*float32(1+r/2*2+c/128), v, i)
		}
	})
	t.Run("shapes that do not fit", func(t *testing.T) {
		assert.ErrorContains(t, PackFP8B(TensorInfo{Dims: []uint64{4}}, scales, nil), "shape")
		assert.Error(t, PackFP8B(values, TensorInfo{Dims: []uint64{0, 2}}, make([]byte, size)))
		assert.Error(t, PackFP8B(values, TensorInfo{Dims: []uint64{3, 2}, Data: make([]byte, 24)}, make([]byte, size)))
		assert.Error(t, PackFP8B(values, scales, make([]byte, size-1)))
	})
}
