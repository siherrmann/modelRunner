package formats

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// TYPE_FP_8_B is FP8 (E4M3) behind one fp32 scale per 128 values: what the experts of an FP8 checkpoint with block scales become in memory,
// without changing a weight.
const TYPE_FP_8_B = 200

// FP8B_BLOCK_BYTES is the size of 128 FP8 values and their scale.
const FP8B_BLOCK_BYTES = 132

// E4M3Values are the values of all FP8 codes (exponent bias 7).
var E4M3Values = func() (t [256]float32) {
	for i := range t {
		e, m := i>>3&15, float64(i&7)
		v := m / 512
		if e != 0 {
			v = math.Ldexp(8+m, e-10)
		}
		if i > 127 {
			v = -v
		}
		t[i] = float32(v)
	}
	t[0x7F], t[0xFF] = float32(math.NaN()), float32(math.NaN())
	return t
}()

// DequantizeFP8BToF32Bytes decodes FP8B blocks to fp32.
func DequantizeFP8BToF32Bytes(src []byte, dst []byte) error {
	if len(src)%FP8B_BLOCK_BYTES != 0 || len(dst) < len(src)/FP8B_BLOCK_BYTES*512 {
		return fmt.Errorf("FP8B: %d bytes are no whole blocks or do not fit into %d", len(src), len(dst))
	}
	for b := 0; b < len(src)/FP8B_BLOCK_BYTES; b++ {
		blk, out := src[b*FP8B_BLOCK_BYTES:][:FP8B_BLOCK_BYTES], dst[b*512:]
		scale := math.Float32frombits(binary.LittleEndian.Uint32(blk))
		for i, v := range blk[4:] {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(E4M3Values[v]*scale))
		}
	}
	return nil
}

// PackFP8B rewrites an FP8 matrix t (rows, columns) as FP8B without changing a value: its scales s, one fp32 factor per block of the matrix,
// move in front of the 128 values they apply to.
func PackFP8B(t, s TensorInfo, dst []byte) error {
	if len(t.Dims) != 2 || len(s.Dims) != 2 {
		return fmt.Errorf("FP8B: values of shape %v with scales of shape %v", t.Dims, s.Dims)
	}
	rows, cols, blockRows, blockCols := intconv.To[int](t.Dims[0]), intconv.To[int](t.Dims[1]), intconv.To[int](s.Dims[0]), intconv.To[int](s.Dims[1])
	size := cols / 128 * FP8B_BLOCK_BYTES
	if blockRows == 0 || blockCols == 0 || rows%blockRows != 0 || cols%blockCols != 0 || cols/blockCols%128 != 0 ||
		len(t.Data) != rows*cols || len(s.Data) != 4*blockRows*blockCols || len(dst) != rows*size {
		return fmt.Errorf("FP8B: %v values with %v scales do not become %d bytes", t.Dims, s.Dims, len(dst))
	}
	for r := 0; r < rows; r++ {
		scales := s.Data[r/(rows/blockRows)*blockCols*4:]
		for b := 0; b < cols/128; b++ {
			out := dst[r*size+b*FP8B_BLOCK_BYTES:]
			copy(out[:4], scales[b/(cols/blockCols/128)*4:])
			copy(out[4:], t.Data[r*cols+b*128:][:128])
		}
	}
	return nil
}
