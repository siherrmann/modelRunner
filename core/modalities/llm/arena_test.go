package llm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// memDriver wraps a real driver and reports a fixed amount of device memory,
// so the arena sizing against free/total VRAM can be driven deterministically.
type memDriver struct {
	backend.GPUDriver
	free, total int64
}

func (m memDriver) FreeMemory() (int64, int64) { return m.free, m.total }

// failingDriver fails Free and/or Alloc on demand.
type failingDriver struct {
	backend.GPUDriver
	failFree, failAlloc bool
}

func (f failingDriver) Free(p backend.DevicePtr) error {
	if f.failFree {
		return errors.New("free failed")
	}
	return f.GPUDriver.Free(p)
}

func (f failingDriver) Alloc(n int64) (backend.DevicePtr, error) {
	if f.failAlloc {
		return nil, errors.New("alloc failed")
	}
	return f.GPUDriver.Alloc(n)
}

func TestNewSharedWeightArena(t *testing.T) {
	t.Run("starts empty and unowned", func(t *testing.T) {
		a := NewSharedWeightArena()
		require.NotNil(t, a)
		buf, size := a.Buffer()
		assert.Nil(t, buf)
		assert.Zero(t, size)
		assert.Nil(t, a.owner)
	})
}

func TestSharedWeightArena_SetMaxBytes(t *testing.T) {
	t.Run("caps the arena at the requested size", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		a.SetMaxBytes(1 << 20)
		require.NoError(t, a.Claim(&ModelRunner{}, g.Driver, 8<<20))
		assert.Equal(t, int64(1<<20), a.Size())
	})
	t.Run("zero removes the cap", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		a.SetMaxBytes(1 << 20)
		a.SetMaxBytes(0)
		require.NoError(t, a.Claim(&ModelRunner{}, g.Driver, 2<<20))
		assert.Equal(t, int64(2<<20), a.Size())
	})
}

func TestSharedWeightArena_SetReserve(t *testing.T) {
	t.Run("a reserve is held back from the total memory of the card", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		a.SetReserve(6 << 20)
		d := memDriver{GPUDriver: g.Driver, free: 1 << 40, total: 10 << 20}
		require.NoError(t, a.Claim(&ModelRunner{}, d, 64<<20))
		assert.Equal(t, int64(4<<20), a.Size())
	})
	t.Run("zero reserve leaves the request unbounded", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		a.SetReserve(6 << 20)
		a.SetReserve(0)
		d := memDriver{GPUDriver: g.Driver, free: 1 << 40, total: 10 << 20}
		require.NoError(t, a.Claim(&ModelRunner{}, d, 3<<20))
		assert.Equal(t, int64(3<<20), a.Size())
	})
}

func TestSharedWeightArena_Size(t *testing.T) {
	t.Run("zero before the first claim", func(t *testing.T) {
		assert.Zero(t, NewSharedWeightArena().Size())
	})
	t.Run("the claimed capacity afterwards", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.Claim(&ModelRunner{}, g.Driver, 1<<20))
		assert.Equal(t, int64(1<<20), a.Size())
	})
}

func TestSharedWeightArena_targetSizeLocked(t *testing.T) {
	g, _ := newCPUCtx(t)
	for _, tc := range []struct {
		name         string
		max, reserve int64
		total        int64
		need         int64
		want         int64
	}{
		{"unbounded asks for what is needed", 0, 0, 0, 100, 100},
		{"max bytes below need wins", 40, 0, 0, 100, 40},
		{"max bytes above need is ignored", 400, 0, 0, 100, 100},
		{"reserve against total", 0, 30, 100, 100, 70},
		{"reserve does not matter when need is smaller", 0, 30, 100, 50, 50},
		{"reserve larger than total clamps to zero", 0, 200, 100, 50, 0},
		{"unknown total ignores the reserve", 0, 30, 0, 50, 50},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &SharedWeightArena{maxBytes: tc.max, reserveBytes: tc.reserve}
			d := backend.GPUDriver(memDriver{GPUDriver: g.Driver, free: 1 << 40, total: tc.total})
			assert.Equal(t, tc.want, a.targetSizeLocked(d, tc.need))
		})
	}
}

func TestSharedWeightArena_ensureCapacityLocked(t *testing.T) {
	t.Run("allocates the first buffer", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 1<<20))
		buf, size := a.Buffer()
		assert.NotNil(t, buf)
		assert.Equal(t, int64(1<<20), size)
	})
	t.Run("never shrinks and keeps the buffer when the target fits", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 2<<20))
		before, _ := a.Buffer()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 1<<20))
		after, size := a.Buffer()
		assert.Equal(t, before, after)
		assert.Equal(t, int64(2<<20), size)
	})
	t.Run("grows by replacing the buffer", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 1<<20))
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 3<<20))
		assert.Equal(t, int64(3<<20), a.Size())
	})
	t.Run("a failing free of the old buffer is reported", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 1<<20))
		err := a.ensureCapacityLocked(failingDriver{GPUDriver: g.Driver, failFree: true}, 2<<20)
		require.Error(t, err)
		assert.ErrorContains(t, err, "free old")
	})
	t.Run("a failing alloc is reported", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		err := a.ensureCapacityLocked(failingDriver{GPUDriver: g.Driver, failAlloc: true}, 1<<20)
		require.Error(t, err)
		assert.ErrorContains(t, err, "grow")
	})
	t.Run("free memory bounds the allocation by the headroom margin", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		d := memDriver{GPUDriver: g.Driver, free: vramHeadroomMargin + (2 << 20), total: 1 << 40}
		require.NoError(t, a.ensureCapacityLocked(d, 64<<20))
		assert.Equal(t, int64(2<<20), a.Size())
	})
	t.Run("no free memory left is an error", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		d := memDriver{GPUDriver: g.Driver, free: vramHeadroomMargin, total: 1 << 40}
		err := a.ensureCapacityLocked(d, 64<<20)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no VRAM")
	})
}

func TestSharedWeightArena_Claim(t *testing.T) {
	t.Run("claiming makes the model the owner", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		assert.Same(t, m, a.owner)
	})
	t.Run("a second model cannot claim an owned arena", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.Claim(&ModelRunner{}, g.Driver, 1<<20))
		err := a.Claim(&ModelRunner{}, g.Driver, 1<<20)
		require.Error(t, err)
		assert.ErrorContains(t, err, "still owned")
	})
	t.Run("the owner may claim again without reallocating", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		before, _ := a.Buffer()
		require.NoError(t, a.Claim(m, g.Driver, 4<<20))
		after, size := a.Buffer()
		assert.Equal(t, before, after)
		assert.Equal(t, int64(1<<20), size)
	})
	t.Run("an empty arena is refused and leaves no owner", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		err := a.Claim(&ModelRunner{}, g.Driver, 0)
		require.Error(t, err)
		assert.Nil(t, a.owner)
	})
	t.Run("an allocation failure leaves no owner", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		err := a.Claim(&ModelRunner{}, failingDriver{GPUDriver: g.Driver, failAlloc: true}, 1<<20)
		require.Error(t, err)
		assert.Nil(t, a.owner)
	})
}

func TestSharedWeightArena_Release(t *testing.T) {
	t.Run("the owner releases and the buffer persists", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		a.Release(m)
		assert.Nil(t, a.owner)
		assert.Equal(t, int64(1<<20), a.Size())
	})
	t.Run("a model that does not own the arena changes nothing", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		a.Release(&ModelRunner{})
		assert.Same(t, m, a.owner)
	})
	t.Run("releasing an unowned arena is a no-op", func(t *testing.T) {
		a := NewSharedWeightArena()
		a.Release(&ModelRunner{})
		assert.Nil(t, a.owner)
	})
}

func TestSharedWeightArena_Buffer(t *testing.T) {
	t.Run("returns the claimed buffer and its size", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.Claim(&ModelRunner{}, g.Driver, 1<<20))
		buf, size := a.Buffer()
		assert.NotNil(t, buf)
		assert.Equal(t, int64(1<<20), size)
	})
}

func TestSharedWeightArena_Discard(t *testing.T) {
	t.Run("the owner discards buffer and ownership", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		a.Discard(m, g.Driver)
		buf, size := a.Buffer()
		assert.Nil(t, buf)
		assert.Zero(t, size)
		assert.Nil(t, a.owner)
	})
	t.Run("another model owning the arena keeps it", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		m := &ModelRunner{}
		require.NoError(t, a.Claim(m, g.Driver, 1<<20))
		a.Discard(&ModelRunner{}, g.Driver)
		assert.Same(t, m, a.owner)
		assert.Equal(t, int64(1<<20), a.Size())
	})
	t.Run("an unowned arena is discarded and a nil driver only forgets", func(t *testing.T) {
		g, _ := newCPUCtx(t)
		a := NewSharedWeightArena()
		require.NoError(t, a.ensureCapacityLocked(g.Driver, 1<<20))
		a.Discard(nil, nil)
		assert.Zero(t, a.Size())
	})
}
