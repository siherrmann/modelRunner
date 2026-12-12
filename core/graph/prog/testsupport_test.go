package prog

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"

	"github.com/siherrmann/modelrunner/core"
)

func f32b(v []float32) []byte { return core.Float32ToBytes(v) }

// cpuEngine returns an initialised CPU driver and its math engine, closed at
// the end of the test.
func cpuEngine(t *testing.T) (*cpu.Driver, *cpumath.MathEngine) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	eng := cpumath.NewMathEngine(d)
	t.Cleanup(func() { _ = eng.Close() })
	return d, eng
}

// cpuBuilder returns a Builder started through New on a CPU engine reached
// the way models reach it: through the context's weight holder.
func cpuBuilder(t *testing.T) (*Builder, *cpu.Driver) {
	t.Helper()
	d, eng := cpuEngine(t)
	g := &gpuer.Gpuer{Driver: d, Engine: eng}
	ctx := core.GPUContext{Driver: d, Weights: &core.WeightManager{Base: &core.BaseModelRunner{Gpuer: g}}}
	return New(ctx), d
}

// halfEngine is the CPU engine reporting fp16 as its GEMM weight type, so
// MatMul takes the long-sequence path that expands a block-quantised weight
// to fp16 scratch (the CPU engine itself reports fp32).
type halfEngine struct {
	*cpumath.MathEngine
}

// GemmWeightType reports fp16, the type of a matrix-unit GEMM.
func (halfEngine) GemmWeightType() backend.QuantType { return backend.QUANT_FP_16 }

// upload copies host floats into a fresh CPU device buffer.
func upload(t *testing.T, d *cpu.Driver, v []float32) backend.DevicePtr {
	t.Helper()
	p, err := d.Alloc(int64(len(v)) * 4)
	require.NoError(t, err)
	require.NoError(t, d.MemcpyH2D(p, f32b(v)))
	t.Cleanup(func() { _ = d.Free(p) })
	return p
}

// download reads n floats from a device buffer.
func download(t *testing.T, d *cpu.Driver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	raw := make([]byte, n*4)
	require.NoError(t, d.MemcpyD2H(raw, p))
	return core.BytesToFloat32(raw)
}

// devBufs returns n device buffers of size floats each, freed at the end of
// the test.
func devBufs(t *testing.T, d *cpu.Driver, n, size int) []backend.DevicePtr {
	t.Helper()
	out := make([]backend.DevicePtr, n)
	for i := range out {
		out[i] = upload(t, d, make([]float32, size))
	}
	return out
}

// assertRecords checks that record adds exactly want ops to a fresh CPU
// Builder without a recording error: the engine method exists and takes the
// arguments the typed recorder passes.
func assertRecords(t *testing.T, want int, record func(b *Builder, bufs []backend.DevicePtr)) {
	t.Helper()
	b, d := cpuBuilder(t)
	record(b, devBufs(t, d, 4, 64))
	require.NoError(t, b.Err())
	assert.Equal(t, want, b.Len())
}

// runUnary records op on a fresh CPU Builder from in into an output buffer of
// outN floats, replays it once and returns the output.
func runUnary(t *testing.T, in []float32, outN int, op func(b *Builder, in, out backend.DevicePtr)) []float32 {
	t.Helper()
	b, d := cpuBuilder(t)
	dIn, dOut := upload(t, d, in), upload(t, d, make([]float32, outN))
	op(b, dIn, dOut)
	require.NoError(t, b.RunOnce())
	return download(t, d, dOut, outN)
}
