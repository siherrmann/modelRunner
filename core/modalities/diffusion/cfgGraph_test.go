package diffusion

import (
	"math"
	"math/rand"
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

// The graph form of classifier-free guidance must match the MathEngine form it
// replaced, including the stddev rescale -- whose opcode (OpCFGRescale) is new
// and is NOT exercised by the end-to-end image test, which runs at rescale 0.
// The graph tests here need a device. Creating a SECOND Metal Gpuer in one process
// after closing the first faults, so they share one and never close it -- the
// same reason newGraphTestEnv shares its environment.
var (
	cfgTestGpuerOnce sync.Once
	cfgTestGpuer     *gpuer.Gpuer
	cfgTestGpuerErr  error
)

func cfgTestDevice(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	cfgTestGpuerOnce.Do(func() {
		cfgTestGpuer, cfgTestGpuerErr = gpuer.New(gpuer.PLATFORM_AUTO)
	})
	if cfgTestGpuerErr != nil || cfgTestGpuer == nil || cfgTestGpuer.Driver == nil {
		t.Skipf("no GPU platform available: %v", cfgTestGpuerErr)
	}
	return cfgTestGpuer
}

// cfgDevice returns the shared device plus its loaded module, skipping when the
// backend has none.
func cfgDevice(t *testing.T) (*gpuer.Gpuer, backend.Module) {
	t.Helper()
	g := cfgTestDevice(t)
	mod := graphModule(g.Engine)
	if mod == nil {
		t.Skip("backend has no loaded module")
	}
	return g, mod
}

func cfgUp(t *testing.T, g *gpuer.Gpuer, v []float32) backend.DevicePtr {
	t.Helper()
	d, err := g.Driver.Alloc(int64(len(v)) * 4)
	require.NoError(t, err)
	require.NoError(t, g.Driver.MemcpyH2D(d, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)))
	t.Cleanup(func() { g.Driver.Free(d) })
	return d
}

func cfgDown(t *testing.T, g *gpuer.Gpuer, d backend.DevicePtr, n int) []float32 {
	t.Helper()
	out := make([]float32, n)
	require.NoError(t, g.Driver.SynchronizeDevice())
	require.NoError(t, g.Driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), d))
	return out
}

// fakeModuleEngine is a tiny stand-in for an engine that exposes a module.
type fakeModuleEngine struct{ mod backend.Module }

func (f fakeModuleEngine) Module() backend.Module { return f.mod }

func TestGraphModule(t *testing.T) {
	t.Run("nil engine has no module", func(t *testing.T) {
		assert.Nil(t, graphModule(nil))
	})

	t.Run("an engine without Module() has no module", func(t *testing.T) {
		assert.Nil(t, graphModule(struct{}{}))
	})

	t.Run("an engine that provides a module returns it", func(t *testing.T) {
		g := cfgTestDevice(t)
		want := graphModule(g.Engine)
		if want == nil {
			t.Skip("backend has no loaded module")
		}
		assert.Equal(t, want, graphModule(fakeModuleEngine{mod: want}))
	})
}

func Test_cfgGraphCache_release(t *testing.T) {
	t.Run("an empty cache releases as a no-op", func(t *testing.T) {
		g := cfgTestDevice(t)
		var c cfgGraphCache
		assert.NotPanics(t, func() { c.release(g.Driver) })
		assert.Empty(t, c.entries)
	})

	t.Run("populated entries are dropped", func(t *testing.T) {
		g, mod := cfgDevice(t)
		const n = 16
		dCond, dUncond := cfgUp(t, g, fill(n, 1)), cfgUp(t, g, fill(n, 0))
		dOut := cfgUp(t, g, fill(n, 0))
		var c cfgGraphCache
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		require.NoError(t, applyCFGViaGraph(g.Driver, mod, stream, &c, dCond, dUncond, dOut, n, 2, 0))
		require.Len(t, c.entries, 1)

		c.release(g.Driver)
		assert.Empty(t, c.entries)
		assert.NotPanics(t, func() { c.release(g.Driver) }, "release is idempotent")
	})
}

func Test_concatGraphCache_release(t *testing.T) {
	t.Run("an empty cache releases as a no-op", func(t *testing.T) {
		g := cfgTestDevice(t)
		var c concatGraphCache
		assert.NotPanics(t, func() { c.release(g.Driver) })
		assert.Empty(t, c.entries)
	})

	t.Run("populated entries are dropped", func(t *testing.T) {
		g, mod := cfgDevice(t)
		dA, dB := cfgUp(t, g, fill(2*3, 1)), cfgUp(t, g, fill(2*4, 2))
		dOut := cfgUp(t, g, fill(2*7, 0))
		var c concatGraphCache
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		require.NoError(t, concatDualEmbViaGraph(g.Driver, mod, stream, &c, dA, dB, dOut, 2, 3, 4))
		require.Len(t, c.entries, 1)

		c.release(g.Driver)
		assert.Empty(t, c.entries)
	})
}

func Test_buildCFGGraph(t *testing.T) {
	g, mod := cfgDevice(t)
	stream := backend.DriverContext{Driver: g.Driver}.Stream

	t.Run("compiles a region for the keyed element count", func(t *testing.T) {
		key := cfgGraphKey{numElements: 32, scale: 4, rescale: 0.5}
		c, err := buildCFGGraph(g.Driver, mod, stream, key)
		require.NoError(t, err)
		require.NotNil(t, c)
		defer c.g.ReleasePools(g.Driver)
		assert.Equal(t, 32, c.numElements)
		assert.NotEqual(t, c.cond, c.uncond)
		assert.NotEqual(t, c.uncond, c.out)
	})

	t.Run("every build is an independent region", func(t *testing.T) {
		key := cfgGraphKey{numElements: 8, scale: 1}
		a, err := buildCFGGraph(g.Driver, mod, stream, key)
		require.NoError(t, err)
		defer a.g.ReleasePools(g.Driver)
		b, err := buildCFGGraph(g.Driver, mod, stream, key)
		require.NoError(t, err)
		defer b.g.ReleasePools(g.Driver)
		assert.NotSame(t, a, b)
		assert.NotSame(t, a.g, b.g)
	})
}

func TestApplyCFGViaGraph(t *testing.T) {
	t.Run("a missing driver or module reports the unsupported capability", func(t *testing.T) {
		var c cfgGraphCache
		err := applyCFGViaGraph(nil, nil, nil, &c, nil, nil, nil, 4, 1, 0)
		assert.ErrorIs(t, err, ggraph.ErrBatchUnsupported)
	})

	t.Run("a nil operand is rejected before any work", func(t *testing.T) {
		g, mod := cfgDevice(t)
		d := cfgUp(t, g, fill(4, 1))
		var c cfgGraphCache
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		for name, ops := range map[string][3]backend.DevicePtr{
			"cond":   {nil, d, d},
			"uncond": {d, nil, d},
			"out":    {d, d, nil},
		} {
			err := applyCFGViaGraph(g.Driver, mod, stream, &c, ops[0], ops[1], ops[2], 4, 1, 0)
			assert.ErrorContains(t, err, "nil operand", name)
		}
		assert.Empty(t, c.entries)
	})

	t.Run("matches the MathEngine form", func(t *testing.T) {
		g, mod := cfgDevice(t)
		const n = 4 * 64 * 64
		rng := rand.New(rand.NewSource(7))
		cond := make([]float32, n)
		uncond := make([]float32, n)
		for i := range cond {
			cond[i] = float32(rng.NormFloat64()) * 1.7
			uncond[i] = float32(rng.NormFloat64()) * 0.6
		}
		dCond, dUncond := cfgUp(t, g, cond), cfgUp(t, g, uncond)
		stream := backend.DriverContext{Driver: g.Driver}.Stream

		for _, tc := range []struct {
			name           string
			scale, rescale float32
		}{
			{"no rescale", 7.5, 0},
			{"rescale 0.7", 7.5, 0.7},
			{"rescale 1.0, scale 3", 3.0, 1.0},
		} {
			t.Run(tc.name, func(t *testing.T) {
				dGot := cfgUp(t, g, make([]float32, n))
				want := cfgRescaledRef(cond, uncond, tc.scale, tc.rescale)

				var cache cfgGraphCache
				defer cache.release(g.Driver)
				require.NoError(t, applyCFGViaGraph(g.Driver, mod, stream, &cache, dCond, dUncond, dGot, n, tc.scale, tc.rescale))
				got := cfgDown(t, g, dGot, n)

				var maxDiff float64
				for i := range want {
					if d := math.Abs(float64(want[i] - got[i])); d > maxDiff {
						maxDiff = d
					}
				}
				require.Less(t, maxDiff, 1e-4, "graph CFG diverged from the MathEngine form")

				if tc.rescale > 0 {
					var plain cfgGraphCache
					defer plain.release(g.Driver)
					dPlain := cfgUp(t, g, make([]float32, n))
					require.NoError(t, applyCFGViaGraph(g.Driver, mod, stream, &plain, dCond, dUncond, dPlain, n, tc.scale, 0))
					p := cfgDown(t, g, dPlain, n)
					var d float64
					for i := range p {
						if x := math.Abs(float64(p[i] - got[i])); x > d {
							d = x
						}
					}
					require.Greater(t, d, 1e-3, "the rescale had no effect, so it was not applied")
				}
			})
		}
	})

	t.Run("plain guidance is uncond plus scale times the difference", func(t *testing.T) {
		g, mod := cfgDevice(t)
		dCond := cfgUp(t, g, []float32{3, 5})
		dUncond := cfgUp(t, g, []float32{1, 1})
		dOut := cfgUp(t, g, []float32{0, 0})
		var c cfgGraphCache
		defer c.release(g.Driver)
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		require.NoError(t, applyCFGViaGraph(g.Driver, mod, stream, &c, dCond, dUncond, dOut, 2, 2, 0))
		got := cfgDown(t, g, dOut, 2)
		assert.InDelta(t, 5, float64(got[0]), 1e-4)
		assert.InDelta(t, 9, float64(got[1]), 1e-4)
	})

	t.Run("the cache is keyed on shape and scalars", func(t *testing.T) {
		g, mod := cfgDevice(t)
		dCond, dUncond, dOut := cfgUp(t, g, fill(4, 2)), cfgUp(t, g, fill(4, 1)), cfgUp(t, g, fill(4, 0))
		var c cfgGraphCache
		defer c.release(g.Driver)
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		call := func(scale, rescale float32) {
			require.NoError(t, applyCFGViaGraph(g.Driver, mod, stream, &c, dCond, dUncond, dOut, 4, scale, rescale))
		}
		call(2, 0)
		call(2, 0)
		assert.Len(t, c.entries, 1, "same key reuses the compiled region")
		call(3, 0)
		assert.Len(t, c.entries, 2, "a different scale needs its own region")
		call(3, -1)
		assert.Len(t, c.entries, 2, "a negative rescale is clamped to 0 and reuses the plain region")
		assert.InDelta(t, 4, float64(cfgDown(t, g, dOut, 4)[0]), 1e-4, "scale 3: 1 + 3*(2-1)")
	})
}

func TestConcatDualEmbViaGraph(t *testing.T) {
	t.Run("a missing driver or module reports the unsupported capability", func(t *testing.T) {
		var c concatGraphCache
		err := concatDualEmbViaGraph(nil, nil, nil, &c, nil, nil, nil, 1, 1, 1)
		assert.ErrorIs(t, err, ggraph.ErrBatchUnsupported)
	})

	t.Run("a nil operand is rejected", func(t *testing.T) {
		g, mod := cfgDevice(t)
		d := cfgUp(t, g, fill(4, 1))
		var c concatGraphCache
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		err := concatDualEmbViaGraph(g.Driver, mod, stream, &c, d, nil, d, 1, 2, 2)
		assert.ErrorContains(t, err, "nil operand")
	})

	t.Run("rows are concatenated feature-wise", func(t *testing.T) {
		g, mod := cfgDevice(t)
		dA := cfgUp(t, g, []float32{1, 2, 3, 4})             // 2 rows x dim 2
		dB := cfgUp(t, g, []float32{10, 20, 30, 40, 50, 60}) // 2 rows x dim 3
		dOut := cfgUp(t, g, make([]float32, 10))
		var c concatGraphCache
		defer c.release(g.Driver)
		stream := backend.DriverContext{Driver: g.Driver}.Stream
		require.NoError(t, concatDualEmbViaGraph(g.Driver, mod, stream, &c, dA, dB, dOut, 2, 2, 3))
		assert.Equal(t, []float32{1, 2, 10, 20, 30, 3, 4, 40, 50, 60}, cfgDown(t, g, dOut, 10))
		assert.Len(t, c.entries, 1)
	})

	t.Run("matches the MathEngine form", func(t *testing.T) {
		g, mod := cfgDevice(t)
		const contextLen, dim1, dim2 = 77, 768, 1280
		rng := rand.New(rand.NewSource(11))
		a := make([]float32, contextLen*dim1)
		b := make([]float32, contextLen*dim2)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range b {
			b[i] = float32(rng.NormFloat64())
		}
		dA, dB := cfgUp(t, g, a), cfgUp(t, g, b)

		n := contextLen * (dim1 + dim2)
		dWant := cfgUp(t, g, make([]float32, n))
		dGot := cfgUp(t, g, make([]float32, n))

		stream := backend.DriverContext{Driver: g.Driver}.Stream
		require.NoError(t, g.Engine.ConcatDualEmb(backend.DriverContext{Driver: g.Driver, Stream: stream}, dA, dB, dWant, contextLen, dim1, dim2))

		var cache concatGraphCache
		defer cache.release(g.Driver)
		require.NoError(t, concatDualEmbViaGraph(g.Driver, mod, stream, &cache, dA, dB, dGot, contextLen, dim1, dim2))

		want, got := cfgDown(t, g, dWant, n), cfgDown(t, g, dGot, n)
		for i := range want {
			require.Equal(t, want[i], got[i], "element %d differs", i)
		}
		require.Equal(t, a[0], got[0])
		require.Equal(t, b[0], got[dim1])
	})
}

// cfgRescaledRef is the host-side float64 oracle for classifier-free guidance with
// std-rescaling: out = (uncond + scale*(cond-uncond)) * (rf*std(cond)/std(cfg) + 1 - rf).
func cfgRescaledRef(cond, uncond []float32, scale, rf float32) []float32 {
	n := len(cond)
	cfg := make([]float64, n)
	var sumC, sumG float64
	for i := range cfg {
		cfg[i] = float64(uncond[i]) + float64(scale)*(float64(cond[i])-float64(uncond[i]))
		sumC += float64(cond[i])
		sumG += cfg[i]
	}
	out := make([]float32, n)
	factor := 1.0
	if rf > 0 {
		meanC, meanG := sumC/float64(n), sumG/float64(n)
		var sqC, sqG float64
		for i := range cfg {
			dc, dg := float64(cond[i])-meanC, cfg[i]-meanG
			sqC += dc * dc
			sqG += dg * dg
		}
		ratio := 1.0
		if sd := math.Sqrt(sqG / float64(n)); sd > 1e-8 {
			ratio = math.Sqrt(sqC/float64(n)) / sd
		}
		factor = float64(rf)*ratio + (1 - float64(rf))
	}
	for i := range out {
		out[i] = float32(cfg[i] * factor)
	}
	return out
}
