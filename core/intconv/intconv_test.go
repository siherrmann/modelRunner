package intconv

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTry(t *testing.T) {
	t.Run("value that fits", func(t *testing.T) {
		v, ok := Try[int32](uint64(math.MaxInt32))
		assert.True(t, ok)
		assert.Equal(t, int32(math.MaxInt32), v)
	})
	t.Run("too large", func(t *testing.T) {
		_, ok := Try[int32](uint64(math.MaxInt32 + 1))
		assert.False(t, ok)
	})
	t.Run("negative to unsigned of the same width", func(t *testing.T) {
		_, ok := Try[uint64](int64(-1))
		assert.False(t, ok)
	})
	t.Run("unsigned to signed of the same width", func(t *testing.T) {
		_, ok := Try[int64](uint64(math.MaxUint64))
		assert.False(t, ok)
	})
	t.Run("negative to a narrower signed type", func(t *testing.T) {
		v, ok := Try[int8](-128)
		assert.True(t, ok)
		assert.Equal(t, int8(-128), v)
	})
}

func TestTo(t *testing.T) {
	t.Run("value that fits", func(t *testing.T) { assert.Equal(t, uint32(7), To[uint32](7)) })
	t.Run("value that does not fit", func(t *testing.T) {
		assert.PanicsWithValue(t, "intconv: 256 does not fit uint8", func() { To[uint8](256) })
	})
	t.Run("negative to unsigned", func(t *testing.T) { assert.Panics(t, func() { To[uint64](-1) }) })
}

func TestWrap(t *testing.T) {
	t.Run("drops the high bits", func(t *testing.T) { assert.Equal(t, byte(0x34), Wrap[byte](0x1234)) })
	t.Run("keeps the two's complement form", func(t *testing.T) {
		assert.Equal(t, uint32(math.MaxUint32), Wrap[uint32](int32(-1)))
		assert.Equal(t, int32(-1), Wrap[int32](uint32(math.MaxUint32)))
	})
}

func BenchmarkTo(b *testing.B) {
	var s int32
	for i := range b.N {
		s += To[int32](i & 0xffff)
	}
	_ = s
}
