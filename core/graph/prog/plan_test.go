package prog

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

func TestNewPlan(t *testing.T) {
	t.Run("records on a stream of its own", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		require.NoError(t, p.Err())
		assert.NotNil(t, p.Rec())
		assert.NotNil(t, p.stream)
	})
	t.Run("no engine fails", func(t *testing.T) {
		d, _ := cpuEngine(t)
		p := NewPlan(nil, backend.DriverContext{Driver: d})
		assert.ErrorContains(t, p.Err(), "needs an engine and a driver")
		assert.Nil(t, p.stream)
	})
	t.Run("no driver fails", func(t *testing.T) {
		_, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{})
		assert.ErrorContains(t, p.Err(), "needs an engine and a driver")
	})
}

func TestSym_slot(t *testing.T) {
	t.Run("whole buffer is the root slot", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		s := p.Input(16).(*Sym)
		assert.Equal(t, s.root, s.slot())
	})
	t.Run("sub-range views are memoised", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		s := p.Scratch(16)
		v := s.Offset(4, 8).(*Sym).slot()
		assert.NotEqual(t, s.(*Sym).root, v)
		assert.Equal(t, v, s.Offset(4, 8).(*Sym).slot())
		assert.NotEqual(t, v, s.Offset(8, 8).(*Sym).slot())
	})
}

func TestSym_Uintptr(t *testing.T) {
	t.Run("is zero", func(t *testing.T) {
		assert.Zero(t, (&Sym{}).Uintptr())
	})
}

func TestSym_RawPointer(t *testing.T) {
	t.Run("is zero", func(t *testing.T) {
		assert.Zero(t, (&Sym{}).RawPointer())
	})
}

func TestSym_Size(t *testing.T) {
	t.Run("whole and sub-range", func(t *testing.T) {
		d, eng := cpuEngine(t)
		s := NewPlan(eng, backend.DriverContext{Driver: d}).Input(32)
		assert.Equal(t, int64(32), s.Size())
		assert.Equal(t, int64(8), s.Offset(4, 8).Size())
	})
}

func TestSym_Offset(t *testing.T) {
	t.Run("offsets accumulate on the same root", func(t *testing.T) {
		d, eng := cpuEngine(t)
		s := NewPlan(eng, backend.DriverContext{Driver: d}).Input(32).(*Sym)
		o := s.Offset(8, 16).Offset(4, 4).(*Sym)
		assert.Equal(t, s.root, o.root)
		assert.Equal(t, int64(12), o.off)
		assert.Equal(t, int64(4), o.size)
		assert.Equal(t, int64(32), o.whole)
	})
}

func TestPlan_sym(t *testing.T) {
	t.Run("shares one view table", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		a := p.sym(1, 8)
		b := p.sym(2, 4)
		assert.Same(t, a.views, b.views)
		assert.Equal(t, int64(8), a.whole)
	})
}

func TestPlan_Scratch(t *testing.T) {
	t.Run("symbolic intermediate", func(t *testing.T) {
		d, eng := cpuEngine(t)
		s := NewPlan(eng, backend.DriverContext{Driver: d}).Scratch(64)
		require.IsType(t, &Sym{}, s)
		assert.Equal(t, int64(64), s.Size())
	})
	t.Run("no recorder is nil", func(t *testing.T) {
		assert.Nil(t, NewPlan(nil, backend.DriverContext{}).Scratch(64))
	})
}

func TestPlan_Input(t *testing.T) {
	t.Run("symbolic program buffer", func(t *testing.T) {
		d, eng := cpuEngine(t)
		s := NewPlan(eng, backend.DriverContext{Driver: d}).Input(64)
		require.IsType(t, &Sym{}, s)
		assert.Equal(t, int64(64), s.Size())
	})
	t.Run("no recorder is nil", func(t *testing.T) {
		assert.Nil(t, NewPlan(nil, backend.DriverContext{}).Input(64))
	})
}

func TestPlan_Own(t *testing.T) {
	t.Run("buffer is freed with the program", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		x, err := d.Alloc(16)
		require.NoError(t, err)
		p.Own(x)
		p.Own(nil)
		assert.Len(t, p.own, 1)
		c, err := p.Build()
		require.NoError(t, err)
		c.Release()
		assert.Nil(t, c.own)
	})
}

func TestPlan_OnRelease(t *testing.T) {
	t.Run("runs on release", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		ran := 0
		p.OnRelease(func() { ran++ })
		c, err := p.Build()
		require.NoError(t, err)
		assert.Equal(t, 0, ran)
		c.Release()
		assert.Equal(t, 1, ran)
		c.Release()
		assert.Equal(t, 1, ran)
	})
}

func TestPlan_Build(t *testing.T) {
	t.Run("recording error frees owned memory", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		ran := 0
		p.OnRelease(func() { ran++ })
		p.Fail(errors.New("broken"))
		_, err := p.Build()
		assert.EqualError(t, err, "broken")
		assert.Equal(t, 1, ran)
		assert.Nil(t, p.stream)
	})
	t.Run("scratch is placed in a shared arena", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in, out := p.Input(16), p.Input(16)
		mid := p.Scratch(16)
		p.Scale(in, mid, 4, 2)
		p.Scale(mid, out, 4, 3)
		need, err := p.ScratchBytes()
		require.NoError(t, err)
		a, err := backend.NewArena(d, need)
		require.NoError(t, err)
		defer a.Free()
		p.SetArena(a)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		assert.Nil(t, c.arena)
		require.NoError(t, d.MemcpyH2D(c.Ptr(in), f32b([]float32{1, 2, 3, 4})))
		require.NoError(t, c.Run())
		assert.Equal(t, []float32{6, 12, 18, 24}, download(t, d, c.Ptr(out), 4))
	})
	t.Run("too small shared arena fails", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		mid := p.Scratch(64)
		p.Scale(mid, mid, 16, 2)
		a, err := backend.NewArena(d, 4)
		require.NoError(t, err)
		defer a.Free()
		p.SetArena(a)
		_, err = p.Build()
		assert.ErrorContains(t, err, "shared arena holds 4")
	})
	t.Run("program without scratch needs no arena", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in := p.Input(16)
		p.Scale(in, in, 4, 2)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		assert.Nil(t, c.arena)
	})
}

func TestPlan_freeOwn(t *testing.T) {
	t.Run("runs cleanups once and drops the stream", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		ran := 0
		p.OnRelease(func() { ran++ })
		p.freeOwn()
		p.freeOwn()
		assert.Equal(t, 1, ran)
		assert.Nil(t, p.stream)
		assert.Nil(t, p.own)
	})
}

func TestCompiled_Ptr(t *testing.T) {
	t.Run("resolves symbolic memory and passes real memory through", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in := p.Input(16)
		real := upload(t, d, make([]float32, 4))
		p.Scale(in, real, 4, 1)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		assert.NotNil(t, c.Ptr(in))
		assert.NotZero(t, c.Ptr(in).Uintptr())
		assert.Equal(t, real, c.Ptr(real))
	})
}

func TestCompiled_Ops(t *testing.T) {
	t.Run("counts the ops", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in := p.Input(16)
		p.Scale(in, in, 4, 1)
		p.ReLU(in, in, 4)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		assert.Equal(t, 2, c.Ops())
	})
}

func TestCompiled_Run(t *testing.T) {
	// A Plan with scratch, sub-range views of scratch and an input/output buffer replays to the same bytes as the same ops run
	// one by one.
	t.Run("scratch views match eager", func(t *testing.T) {
		d, eng := cpuEngine(t)
		dctx := backend.DriverContext{Driver: d}

		const n = 16
		w, err := d.Alloc(n * 4)
		require.NoError(t, err)
		wv := make([]float32, n)
		for i := range wv {
			wv[i] = float32(i%5) - 2
		}
		require.NoError(t, d.MemcpyH2D(w, f32b(wv)))

		p := NewPlan(eng, dctx)
		in := p.Input(n * 4)
		out := p.Input(n * 4)
		mid := p.Scratch(n * 4)
		p.Call("Scale", in, mid, n, float32(3))
		// two halves through views of the scratch buffer, written to the output
		p.Call("ElementwiseAdd", mid.Offset(0, n*2), w.Offset(0, n*2), out.Offset(0, n*2), n/2)
		p.Call("ElementwiseMul", mid.Offset(n*2, n*2), w.Offset(n*2, n*2), out.Offset(n*2, n*2), n/2)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()

		x := make([]float32, n)
		for run := 0; run < 3; run++ {
			for i := range x {
				x[i] = float32(i + run)
			}
			require.NoError(t, d.MemcpyH2D(c.Ptr(in), f32b(x)))
			require.NoError(t, c.Run())
			got := make([]byte, n*4)
			require.NoError(t, d.MemcpyD2H(got, c.Ptr(out)))
			g := core.BytesToFloat32(got)
			for i := 0; i < n; i++ {
				want := x[i] * 3
				if i < n/2 {
					want += wv[i]
				} else {
					want *= wv[i]
				}
				require.Equal(t, want, g[i], "run %d element %d", run, i)
			}
		}
	})
	t.Run("failing op errors", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		in := p.Input(16)
		p.Dispatch("no-such-kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{in}, nil)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		assert.ErrorIs(t, c.Run(), backend.ErrBatchUnsupported)
	})
}

func TestCompiled_Release(t *testing.T) {
	t.Run("nil is a no-op", func(t *testing.T) {
		var c *Compiled
		assert.NotPanics(t, c.Release)
	})
	t.Run("frees the owned arena", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		mid := p.Scratch(16)
		p.Scale(mid, mid, 4, 1)
		c, err := p.Build()
		require.NoError(t, err)
		assert.NotNil(t, c.arena)
		assert.NotPanics(t, c.Release)
	})
}

func TestNewCache(t *testing.T) {
	t.Run("empty with its limit", func(t *testing.T) {
		c := NewCache[string](3)
		assert.Equal(t, 3, c.limit)
		assert.Equal(t, 0, c.Len())
	})
}

func TestCache_GetOr(t *testing.T) {
	// build compiles a one-op program on the CPU engine.
	build := func(t *testing.T) func() (*Compiled, error) {
		d, eng := cpuEngine(t)
		return func() (*Compiled, error) {
			q := NewPlan(eng, backend.DriverContext{Driver: d})
			a := q.Input(16)
			q.Call("Scale", a, a, 4, float32(1))
			return q.Build()
		}
	}
	t.Run("evicts the oldest beyond the limit", func(t *testing.T) {
		b := build(t)
		cache := NewCache[int](2)
		for k := 0; k < 4; k++ {
			_, err := cache.GetOr(k, b)
			require.NoError(t, err)
		}
		require.Equal(t, 2, cache.Len())
		require.Equal(t, 4, cache.Builds)
		cache.Release()
	})
	t.Run("a cached shape is not rebuilt", func(t *testing.T) {
		b := build(t)
		cache := NewCache[string](0)
		defer cache.Release()
		first, err := cache.GetOr("a", b)
		require.NoError(t, err)
		second, err := cache.GetOr("a", b)
		require.NoError(t, err)
		assert.Same(t, first, second)
		assert.Equal(t, 1, cache.Builds)
	})
	t.Run("unbounded keeps everything", func(t *testing.T) {
		b := build(t)
		cache := NewCache[int](0)
		defer cache.Release()
		for k := 0; k < 5; k++ {
			_, err := cache.GetOr(k, b)
			require.NoError(t, err)
		}
		assert.Equal(t, 5, cache.Len())
	})
	t.Run("build error is returned and nothing cached", func(t *testing.T) {
		cache := NewCache[int](0)
		_, err := cache.GetOr(1, func() (*Compiled, error) { return nil, errors.New("nope") })
		assert.EqualError(t, err, "nope")
		assert.Equal(t, 0, cache.Len())
		assert.Equal(t, 0, cache.Builds)
	})
}

func TestCache_Len(t *testing.T) {
	t.Run("counts programs", func(t *testing.T) {
		cache := NewCache[int](0)
		_, err := cache.GetOr(1, func() (*Compiled, error) { return nil, nil })
		require.NoError(t, err)
		assert.Equal(t, 1, cache.Len())
	})
}

func TestCache_Release(t *testing.T) {
	t.Run("empties the cache", func(t *testing.T) {
		cache := NewCache[int](0)
		_, err := cache.GetOr(1, func() (*Compiled, error) { return nil, nil })
		require.NoError(t, err)
		cache.Release()
		assert.Equal(t, 0, cache.Len())
		assert.Nil(t, cache.order)
	})
	t.Run("nil is a no-op", func(t *testing.T) {
		var c *Cache[int]
		assert.NotPanics(t, c.Release)
	})
}

func TestPlan_RunOnce(t *testing.T) {
	t.Run("replays once and frees", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		x := upload(t, d, []float32{1, 2})
		ran := 0
		p.OnRelease(func() { ran++ })
		p.Scale(x, x, 2, 2)
		require.NoError(t, p.RunOnce())
		assert.Equal(t, []float32{2, 4}, download(t, d, x, 2))
		assert.Equal(t, 1, ran)
	})
	t.Run("build error", func(t *testing.T) {
		assert.Error(t, NewPlan(nil, backend.DriverContext{}).RunOnce())
	})
	t.Run("run error", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		x := upload(t, d, []float32{1})
		p.Dispatch("no-such-kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{x}, nil)
		assert.ErrorIs(t, p.RunOnce(), backend.ErrBatchUnsupported)
	})
}

func TestInt32Bytes(t *testing.T) {
	t.Run("little endian", func(t *testing.T) {
		assert.Equal(t, []byte{1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0x04, 0x03, 0x02, 0x01}, Int32Bytes([]int32{1, -1, 0x01020304}))
	})
	t.Run("empty", func(t *testing.T) {
		assert.Empty(t, Int32Bytes(nil))
	})
}

func TestPlan_Fail(t *testing.T) {
	t.Run("keeps the first error", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		p.Fail(errors.New("a"))
		p.Fail(errors.New("b"))
		assert.EqualError(t, p.Err(), "a")
	})
}

func TestPlan_ScratchBytes(t *testing.T) {
	t.Run("disjoint lifetimes share memory", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		const bytes = 4096
		in := p.Input(bytes)
		a := p.Scratch(bytes)
		p.Scale(in, a, bytes/4, 1)
		p.Scale(a, in, bytes/4, 1)
		b := p.Scratch(bytes)
		p.Scale(in, b, bytes/4, 1)
		p.Scale(b, in, bytes/4, 1)
		need, err := p.ScratchBytes()
		require.NoError(t, err)
		assert.GreaterOrEqual(t, need, int64(bytes))
		assert.Less(t, need, int64(2*bytes))
	})
	t.Run("recording error", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		p.Fail(errors.New("x"))
		_, err := p.ScratchBytes()
		assert.EqualError(t, err, "x")
	})
}

func TestPlan_SetArena(t *testing.T) {
	t.Run("sets the shared arena", func(t *testing.T) {
		d, eng := cpuEngine(t)
		p := NewPlan(eng, backend.DriverContext{Driver: d})
		a, err := backend.NewArena(d, 64)
		require.NoError(t, err)
		defer a.Free()
		p.SetArena(a)
		assert.Same(t, a, p.shared)
	})
}
