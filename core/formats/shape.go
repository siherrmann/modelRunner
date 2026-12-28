package formats

import (
	"fmt"
	"math"
	"math/bits"
)

// CheckShape returns the number of elements of a tensor shape read from a file. It rejects a dimension above the 32 bits the kernels index with and a
// product that overflows, so the shape of a parsed tensor converts to int without a further check.
func CheckShape(dims []uint64) (uint64, error) {
	n := uint64(1)
	for _, d := range dims {
		if d > math.MaxInt32 {
			return 0, fmt.Errorf("dimension %d of shape %v is too large", d, dims)
		}
		hi, lo := bits.Mul64(n, d)
		if hi != 0 || lo > math.MaxInt64/8 {
			return 0, fmt.Errorf("shape %v has too many elements", dims)
		}
		n = lo
	}
	return n, nil
}
