package encoder

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// uploadF32 allocates a device buffer holding vals and registers its release.
func uploadF32(t *testing.T, d backend.GPUDriver, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := d.Alloc(int64(len(vals) * 4))
	require.NoError(t, err)
	t.Cleanup(func() { d.Free(p) })
	require.NoError(t, d.MemcpyH2D(p, f32ToBytes(vals)))
	return p
}

func downloadF32(t *testing.T, d backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	b := make([]byte, n*4)
	require.NoError(t, d.MemcpyD2H(b, p))
	return bytesToF32(b, n)
}

// runRec records fn into a plan on the test engine, compiles it and replays it once.
func runRec(t *testing.T, ctx backend.DriverContext, eng backend.MathEngine, fn func(p *prog.Plan)) {
	t.Helper()
	p := prog.NewPlan(eng, ctx)
	fn(p)
	require.NoError(t, p.RunOnce())
}

func TestSelfAttention(t *testing.T) {
	t.Run("is bidirectional: row 0 attends to token 1", func(t *testing.T) {
		ctx, eng, d := cpuTestEngine(t)

		const batch, seqLen, nHeads, headDim = 1, 2, 1, 1
		dQ := uploadF32(t, d, []float32{1, -1})
		dK := uploadF32(t, d, []float32{1, -1})
		dV := uploadF32(t, d, []float32{10, 20})
		dOut := uploadF32(t, d, make([]float32, seqLen))

		runRec(t, ctx, eng, func(p *prog.Plan) { recSelfAttention(p, dQ, dK, dV, dOut, batch, seqLen, nHeads, headDim, 1.0) })
		got := downloadF32(t, d, dOut, seqLen)

		assert.InDeltaSlice(t, []float32{11.192, 18.808}, got, 1e-2)
		assert.Greater(t, got[0], float32(10.5), "row 0 output should reflect attending to token 1, not just itself")
	})

	t.Run("zero queries give a uniform average over the values", func(t *testing.T) {
		ctx, eng, d := cpuTestEngine(t)

		dQ := uploadF32(t, d, []float32{0, 0, 0})
		dK := uploadF32(t, d, []float32{5, -3, 2})
		dV := uploadF32(t, d, []float32{3, 6, 9})
		dOut := uploadF32(t, d, make([]float32, 3))

		runRec(t, ctx, eng, func(p *prog.Plan) { recSelfAttention(p, dQ, dK, dV, dOut, 1, 3, 1, 1, 1.0) })
		assert.InDeltaSlice(t, []float32{6, 6, 6}, downloadF32(t, d, dOut, 3), 1e-3)
	})
}

func TestBuildLookaheadMaskBias(t *testing.T) {
	read := func(t *testing.T, seqLen, lookahead int) []float32 {
		t.Helper()
		_, _, d := cpuTestEngine(t)
		p, err := BuildLookaheadMaskBias(d, seqLen, lookahead)
		require.NoError(t, err)
		defer d.Free(p)
		return downloadF32(t, d, p, seqLen*seqLen)
	}

	t.Run("lookahead 0 masks every strictly-future position", func(t *testing.T) {
		got := read(t, 3, 0)
		want := []float32{
			0, -1e9, -1e9,
			0, 0, -1e9,
			0, 0, 0,
		}
		assert.Equal(t, want, got)
	})

	t.Run("lookahead 1 allows one future token", func(t *testing.T) {
		got := read(t, 3, 1)
		want := []float32{
			0, 0, -1e9,
			0, 0, 0,
			0, 0, 0,
		}
		assert.Equal(t, want, got)
	})

	t.Run("lookahead covering the sequence masks nothing", func(t *testing.T) {
		assert.Equal(t, make([]float32, 9), read(t, 3, 2))
		assert.Equal(t, make([]float32, 9), read(t, 3, 100))
	})

	t.Run("single-token sequence", func(t *testing.T) {
		assert.Equal(t, []float32{0}, read(t, 1, 0))
	})
}

func TestLookaheadAttention(t *testing.T) {
	t.Run("lookahead 0 is causal: row 0 sees only itself", func(t *testing.T) {
		ctx, eng, d := cpuTestEngine(t)
		dQ := uploadF32(t, d, []float32{1, -1})
		dK := uploadF32(t, d, []float32{1, -1})
		dV := uploadF32(t, d, []float32{10, 20})
		dOut := uploadF32(t, d, make([]float32, 2))
		mask, err := BuildLookaheadMaskBias(d, 2, 0)
		require.NoError(t, err)
		defer d.Free(mask)

		runRec(t, ctx, eng, func(p *prog.Plan) { recLookaheadAttention(p, dQ, dK, dV, dOut, mask, 2, 1, 1, 1.0) })
		assert.InDeltaSlice(t, []float32{10, 18.808}, downloadF32(t, d, dOut, 2), 1e-2)
	})

	t.Run("a mask that hides nothing equals bidirectional self-attention", func(t *testing.T) {
		ctx, eng, d := cpuTestEngine(t)
		dQ := uploadF32(t, d, []float32{1, -1})
		dK := uploadF32(t, d, []float32{1, -1})
		dV := uploadF32(t, d, []float32{10, 20})
		dOut := uploadF32(t, d, make([]float32, 2))
		dRef := uploadF32(t, d, make([]float32, 2))
		mask, err := BuildLookaheadMaskBias(d, 2, 5)
		require.NoError(t, err)
		defer d.Free(mask)

		runRec(t, ctx, eng, func(p *prog.Plan) { recLookaheadAttention(p, dQ, dK, dV, dOut, mask, 2, 1, 1, 1.0) })
		runRec(t, ctx, eng, func(p *prog.Plan) { recSelfAttention(p, dQ, dK, dV, dRef, 1, 2, 1, 1, 1.0) })
		assert.InDeltaSlice(t, downloadF32(t, d, dRef, 2), downloadF32(t, d, dOut, 2), 1e-4)
	})

	t.Run("every head is processed with its own slice", func(t *testing.T) {
		ctx, eng, d := cpuTestEngine(t)
		// Head layout is [nHeads, seqLen, headDim]; head 0 mirrors the
		// single-head case, head 1 has zero queries (uniform attention
		// over its two causally visible tokens).
		dQ := uploadF32(t, d, []float32{1, -1, 0, 0})
		dK := uploadF32(t, d, []float32{1, -1, 7, 9})
		dV := uploadF32(t, d, []float32{10, 20, 2, 4})
		dOut := uploadF32(t, d, make([]float32, 4))
		mask, err := BuildLookaheadMaskBias(d, 2, 0)
		require.NoError(t, err)
		defer d.Free(mask)

		runRec(t, ctx, eng, func(p *prog.Plan) { recLookaheadAttention(p, dQ, dK, dV, dOut, mask, 2, 2, 1, 1.0) })
		assert.InDeltaSlice(t, []float32{10, 18.808, 2, 3}, downloadF32(t, d, dOut, 4), 1e-2)
	})

}
