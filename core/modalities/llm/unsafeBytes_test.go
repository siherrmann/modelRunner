package llm

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// These two helpers are the staging shape for every H2D/D2H of a fixed-layout
// value in this package, including gprogram.VMRuntimeState. A wrong length here
// would silently truncate or over-read the struct the GPU then executes
// against, so the length and the aliasing contract are both worth pinning.

func TestAsBytes(t *testing.T) {
	t.Run("length is exactly the value's size", func(t *testing.T) {
		var st gprogram.VMRuntimeState
		b := asBytes(&st)
		assert.Len(t, b, int(unsafe.Sizeof(st)))
	})

	t.Run("it aliases rather than copies", func(t *testing.T) {
		v := int32(0)
		b := asBytes(&v)
		require.Len(t, b, 4)
		v = 0x01020304
		assert.Equal(t, uint32(0x01020304), binary.LittleEndian.Uint32(b))
	})

	t.Run("a struct's fields land at their real offsets", func(t *testing.T) {
		st := gprogram.VMRuntimeState{TokenPos: 7, MaxSeqLen: 4096}
		b := asBytes(&st)
		assert.Equal(t, uint32(7), binary.LittleEndian.Uint32(b[0:4]))
		assert.Equal(t, uint32(4096), binary.LittleEndian.Uint32(b[4:8]))
	})
}

func TestSliceAsBytes(t *testing.T) {
	t.Run("an empty or nil slice yields nil, not a zero-length alias", func(t *testing.T) {
		assert.Nil(t, sliceAsBytes([]int32{}))
		assert.Nil(t, sliceAsBytes[int32](nil))
	})

	t.Run("length is len * element size", func(t *testing.T) {
		assert.Len(t, sliceAsBytes([]int32{1, 2, 3}), 12)
		assert.Len(t, sliceAsBytes([]float32{1, 2}), 8)
		assert.Len(t, sliceAsBytes([]byte{1, 2, 3}), 3)
	})

	t.Run("values round-trip through the byte view", func(t *testing.T) {
		in := []float32{1.5, -2.25, 0}
		b := sliceAsBytes(in)
		for i, want := range in {
			got := math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
			assert.Equal(t, want, got, "element %d", i)
		}
	})

	t.Run("it aliases rather than copies", func(t *testing.T) {
		in := []int32{0}
		b := sliceAsBytes(in)
		in[0] = 0x0A0B0C0D
		assert.Equal(t, uint32(0x0A0B0C0D), binary.LittleEndian.Uint32(b))
	})
}
