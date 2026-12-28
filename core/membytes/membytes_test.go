package membytes

import (
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOf(t *testing.T) {
	t.Run("empty", func(t *testing.T) { assert.Nil(t, Of([]int32{})) })
	t.Run("covers every element", func(t *testing.T) {
		b := Of([]uint64{1, 2, 3})
		assert.Len(t, b, 24)
		assert.Equal(t, uint64(3), binary.NativeEndian.Uint64(b[16:]))
	})
	t.Run("shares the memory", func(t *testing.T) {
		s := []uint32{0}
		binary.NativeEndian.PutUint32(Of(s), 7)
		assert.Equal(t, uint32(7), s[0])
	})
}

func TestOfValue(t *testing.T) {
	t.Run("covers the value", func(t *testing.T) {
		v := uint32(9)
		assert.Equal(t, uint32(9), binary.NativeEndian.Uint32(OfValue(&v)))
		assert.Len(t, OfValue(&v), 4)
	})
}
