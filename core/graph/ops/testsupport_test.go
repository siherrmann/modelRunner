package ops

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core"
)

// newCtx builds a real CPU-backed GPUContext (hermetic, no hardware).
func newCtx(t *testing.T, useWeightManager bool) (core.GPUContext, func()) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)

	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)

	pool := gkvcache.NewBufferPool(g.Driver)

	var weights core.WeightResolver
	if useWeightManager {
		weights = &core.WeightManager{Base: &core.BaseModelRunner{Gpuer: g}}
	} else {
		weights = &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}}
	}

	ctx := core.GPUContext{Driver: g.Driver, Stream: stream, BufferPool: pool, Weights: weights}
	return ctx, func() {
		pool.Clear()
		g.Driver.DestroyStream(stream)
		g.Close()
	}
}

func upload(t *testing.T, ctx core.GPUContext, vals []float32) backend.DevicePtr {
	t.Helper()
	d, err := ctx.Driver.Alloc(int64(len(vals) * 4))
	require.NoError(t, err)
	require.NoError(t, ctx.Driver.MemcpyH2D(d, f32Bytes(vals)))
	return d
}

func f32Bytes(v []float32) []byte {
	out := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(f))
	}
	return out
}

func download(t *testing.T, ctx core.GPUContext, d backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, ctx.Driver.MemcpyD2H(buf, d))
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return out
}

func abs(f float32) float64 { return math.Abs(float64(f)) }
func exp(f float64) float64 { return math.Exp(f) }

// bareCtx is a context with a driver and pool but no weight holder, so no engine resolves.
func bareCtx(ctx core.GPUContext) core.GPUContext {
	return core.GPUContext{Driver: ctx.Driver, Stream: ctx.Stream, BufferPool: ctx.BufferPool}
}

// dirtyPool leaves a freed 0xFF-filled buffer of the given float count in the
// context pool so the next AllocBuf of that size returns stale bytes.
func dirtyPool(t *testing.T, ctx core.GPUContext, floats int) {
	t.Helper()
	d, err := ctx.AllocBuf(int64(floats * 4))
	require.NoError(t, err)
	b := make([]byte, floats*4)
	for i := range b {
		b[i] = 0xFF
	}
	require.NoError(t, ctx.Driver.MemcpyH2D(d, b))
	ctx.FreeBuf(d)
}
