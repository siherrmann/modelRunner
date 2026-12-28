package llm

import (
	"bytes"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	gmocks "github.com/siherrmann/gpuer/backend/mocks"
)

// filledLayer is a layer of experts whose bytes are all their own number.
func filledLayer(t *testing.T, d backend.GPUDriver, unit int64, experts, hot int) *expertLayer {
	t.Helper()
	y, err := newExpertLayer(d, unit, experts, hot, experts-hot)
	require.NoError(t, err)
	t.Cleanup(func() { y.close(d) })
	for e, place := range y.place {
		if e < hot {
			require.NoError(t, d.MemcpyH2D(y.vram.Offset(int64(e)*unit, unit), expertBytes(unit, e)))
		} else {
			copy(y.hostPlace(place), expertBytes(unit, e))
		}
	}
	return y
}

func expertBytes(unit int64, e int) []byte { return bytes.Repeat([]byte{byte(e)}, int(unit)) }

// expertAt reads an expert from wherever it is.
func expertAt(t *testing.T, d backend.GPUDriver, y *expertLayer, e int) []byte {
	t.Helper()
	if int(y.place[e]) >= y.hot {
		return y.hostPlace(y.place[e])
	}
	b := make([]byte, y.unit)
	require.NoError(t, d.MemcpyD2H(b, y.vram.Offset(int64(y.place[e])*y.unit, y.unit)))
	return b
}

func TestNewExpertLayer(t *testing.T) {
	d := cpuDriver(t)
	for _, c := range []struct {
		name          string
		hot, hostSize int
	}{{"nothing in VRAM", 0, 4}, {"split, with one free place", 3, 2}, {"all in VRAM", 4, 0}} {
		t.Run(c.name, func(t *testing.T) {
			y := filledLayer(t, d, 64, 4, c.hot)
			if c.hostSize == 0 {
				assert.Nil(t, y.host)
			} else {
				assert.Len(t, y.host.bytes, c.hostSize*64)
			}
			assert.Equal(t, c.hot > 0, y.vram != nil)
			for e := range 4 {
				assert.Equal(t, expertBytes(64, e), expertAt(t, d, y, e))
			}
		})
	}
	t.Run("experts beyond the places are cold", func(t *testing.T) {
		y, err := newExpertLayer(d, 64, 4, 1, 1)
		require.NoError(t, err)
		defer y.close(d)
		assert.Equal(t, []int32{0, 1, coldExpert, coldExpert}, y.place)
	})
	t.Run("no host memory", func(t *testing.T) {
		pinning, _ := pinningDriver(t, d, errors.New("out of memory"))
		_, err := newExpertLayer(pinning, 64, 4, 2, 2)
		assert.ErrorContains(t, err, "out of memory")
	})
}

func TestHostPlaces(t *testing.T) {
	t.Run("a place more than experts, if they can move", func(t *testing.T) {
		assert.Equal(t, 8, hostPlaces(0, 8))
		assert.Equal(t, 6, hostPlaces(3, 5))
		assert.Equal(t, 0, hostPlaces(8, 0))
	})
}

func TestNewHostBlock(t *testing.T) {
	t.Run("memory of a device without its own", func(t *testing.T) {
		b, err := newHostBlock(cpuDriver(t), 128)
		require.NoError(t, err)
		defer b.close()
		b.bytes[5] = 9
		assert.Equal(t, b.bytes, b.device.(interface{ Bytes() []byte }).Bytes()[:128], "both sides see the same bytes")
	})
	t.Run("pinned by the driver", func(t *testing.T) {
		d, pinned := pinningDriver(t, cpuDriver(t), nil)
		b, err := newHostBlock(d, 128)
		require.NoError(t, err)
		assert.Len(t, b.bytes, 128)
		b.close()
		pinned.AssertNumberOfCalls(t, "FreePinned", 1)
	})
	t.Run("a device whose memory the host cannot see, and that pins none", func(t *testing.T) {
		d, p := gmocks.NewMockGPUDriver(t), gmocks.NewMockDevicePtr(t)
		d.EXPECT().Alloc(int64(128)).Return(p, nil)
		d.EXPECT().Free(p).Return(nil)
		d.EXPECT().Name().Return("remote")
		_, err := newHostBlock(d, 128)
		assert.ErrorContains(t, err, "remote")
	})
	t.Run("no memory", func(t *testing.T) {
		d := gmocks.NewMockGPUDriver(t)
		d.EXPECT().Alloc(int64(128)).Return(nil, errors.New("out of memory"))
		_, err := newHostBlock(d, 128)
		assert.ErrorContains(t, err, "out of memory")
	})
}

func TestHostBlock_close(t *testing.T) {
	t.Run("frees once, and nothing without a block", func(t *testing.T) {
		d, pinned := pinningDriver(t, cpuDriver(t), nil)
		b, err := newHostBlock(d, 128)
		require.NoError(t, err)
		b.close()
		b.close()
		(*hostBlock)(nil).close()
		pinned.AssertNumberOfCalls(t, "FreePinned", 1)
	})
}

// twoAddresses is a pointer of a device with an address space of its own next to that of the CPU, as on Metal.
type twoAddresses struct {
	backend.DevicePtr
	gpu uintptr
}

func (p twoAddresses) GPUAddress() uintptr { return p.gpu }

func TestExpertAddress(t *testing.T) {
	p := gmocks.NewMockDevicePtr(t)
	p.EXPECT().RawPointer().Return(uintptr(100)).Maybe()
	t.Run("one address space", func(t *testing.T) { assert.Equal(t, uint64(100), expertAddress(p)) })
	t.Run("the address of the GPU where there are two", func(t *testing.T) {
		assert.Equal(t, uint64(7000), expertAddress(twoAddresses{p, 7000}))
	})
	t.Run("a GPU address the driver does not know", func(t *testing.T) {
		assert.Equal(t, uint64(100), expertAddress(twoAddresses{p, 0}))
	})
}

func TestExpertLayer_address(t *testing.T) {
	t.Run("VRAM first, then host memory", func(t *testing.T) {
		y := filledLayer(t, cpuDriver(t), 64, 4, 2)
		assert.Equal(t, uint64(y.vram.RawPointer())+64, y.address(1))
		assert.Equal(t, uint64(y.host.device.RawPointer()), y.address(2))
		assert.Equal(t, uint64(y.host.device.RawPointer())+128, y.address(4))
	})
}

func TestExpertLayer_buffers(t *testing.T) {
	d := cpuDriver(t)
	t.Run("both places", func(t *testing.T) {
		y := filledLayer(t, d, 64, 4, 2)
		assert.Equal(t, []backend.DevicePtr{y.vram, y.host.device}, y.buffers())
	})
	t.Run("one place", func(t *testing.T) {
		assert.Len(t, filledLayer(t, d, 64, 4, 0).buffers(), 1)
		assert.Len(t, filledLayer(t, d, 64, 4, 4).buffers(), 1)
	})
}

func TestExpertLayer_hostPlace(t *testing.T) {
	t.Run("the places behind those in VRAM", func(t *testing.T) {
		assert.Equal(t, expertBytes(64, 3), filledLayer(t, cpuDriver(t), 64, 4, 2).hostPlace(3))
	})
}

func TestExpertLayer_swap(t *testing.T) {
	t.Run("every expert keeps its bytes, however often they move", func(t *testing.T) {
		d := cpuDriver(t)
		y := filledLayer(t, d, 64, 6, 2)
		for _, w := range [][2]int{{0, 5}, {1, 3}, {5, 0}, {3, 4}, {0, 1}} {
			require.NoError(t, y.swap(d, w[0], w[1]))
			assert.GreaterOrEqual(t, int(y.place[w[0]]), y.hot)
			assert.Less(t, int(y.place[w[1]]), y.hot)
			seen := map[int32]bool{y.spare: true}
			for e, p := range y.place {
				assert.Equal(t, expertBytes(64, e), expertAt(t, d, y, e))
				seen[p] = true
			}
			assert.Len(t, seen, 7, "no two experts at one place")
		}
	})
}

func TestExpertLayer_close(t *testing.T) {
	t.Run("twice, and without a layer", func(t *testing.T) {
		d := cpuDriver(t)
		y, err := newExpertLayer(d, 64, 4, 2, 2)
		require.NoError(t, err)
		y.close(d)
		y.close(d)
		(*expertLayer)(nil).close(d)
		assert.Nil(t, y.vram)
	})
}
