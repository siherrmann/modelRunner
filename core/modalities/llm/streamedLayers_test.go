package llm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
)

func TestStreamedLayers_keep(t *testing.T) {
	data := []byte{1, 2, 3, 4}
	same := func(a, b []byte) bool { return &a[0] == &b[0] }
	t.Run("a pinned copy, as long as the limit allows", func(t *testing.T) {
		d, _ := pinningDriver(t, cpuDriver(t), nil)
		s := &streamedLayers{driver: d, left: 6}
		first := s.keep(data)
		assert.Equal(t, data, first)
		assert.False(t, same(data, first))
		assert.True(t, same(data, s.keep(data)), "the second would exceed the limit")
		assert.Equal(t, int64(2), s.left)
		assert.Len(t, s.free, 1)
	})
	t.Run("the driver has no pinned memory left", func(t *testing.T) {
		d, _ := pinningDriver(t, cpuDriver(t), errors.New("no"))
		s := &streamedLayers{driver: d, left: 6}
		assert.True(t, same(data, s.keep(data)))
		assert.Equal(t, int64(6), s.left)
	})
	t.Run("a device that shares the memory", func(t *testing.T) {
		assert.True(t, same(data, (&streamedLayers{driver: cpuDriver(t), left: 6}).keep(data)))
	})
}

func TestStreamedLayers_close(t *testing.T) {
	t.Run("gives everything back once", func(t *testing.T) {
		d, pinned := pinningDriver(t, cpuDriver(t), nil)
		s := &streamedLayers{driver: d, left: 100}
		s.keep([]byte{1})
		s.keep([]byte{2})
		s.close()
		s.close()
		pinned.AssertNumberOfCalls(t, "FreePinned", 2)
		pinned.AssertCalled(t, "FreePinned", mock.Anything)
	})
}
