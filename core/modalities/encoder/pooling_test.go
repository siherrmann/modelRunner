package encoder

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

func TestBuildMeanPoolWeights(t *testing.T) {
	t.Run("normalizes a 0/1 mask to sum to 1 over valid positions", func(t *testing.T) {
		w, err := BuildMeanPoolWeights([]float32{1, 1, 1, 0})
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{1.0 / 3, 1.0 / 3, 1.0 / 3, 0}, w, 1e-6)
	})

	t.Run("all-valid mask", func(t *testing.T) {
		w, err := BuildMeanPoolWeights([]float32{1, 1, 1, 1})
		require.NoError(t, err)
		var sum float32
		for _, v := range w {
			sum += v
		}
		assert.InDelta(t, float32(1.0), sum, 1e-6)
	})

	t.Run("fractional mask values keep their relative proportions", func(t *testing.T) {
		w, err := BuildMeanPoolWeights([]float32{1, 3})
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{0.25, 0.75}, w, 1e-6)
	})

	t.Run("single valid position gets weight 1", func(t *testing.T) {
		w, err := BuildMeanPoolWeights([]float32{0, 1, 0})
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 0}, w)
	})

	t.Run("empty mask errors", func(t *testing.T) {
		_, err := BuildMeanPoolWeights(nil)
		assert.ErrorContains(t, err, "empty mask")
	})

	t.Run("all-zero mask errors instead of dividing by zero", func(t *testing.T) {
		_, err := BuildMeanPoolWeights([]float32{0, 0, 0})
		assert.ErrorContains(t, err, "no valid")
	})

	t.Run("negative-sum mask errors", func(t *testing.T) {
		_, err := BuildMeanPoolWeights([]float32{-1, -2})
		assert.Error(t, err)
	})
}

func TestMeanPool(t *testing.T) {
	run := func(t *testing.T, hidden, mask []float32, seqLen, hiddenDim int) []float32 {
		t.Helper()
		ctx, eng, d := cpuTestEngine(t)
		weights, err := BuildMeanPoolWeights(mask)
		require.NoError(t, err)

		dHidden, err := d.Alloc(int64(len(hidden) * 4))
		require.NoError(t, err)
		defer d.Free(dHidden)
		require.NoError(t, d.MemcpyH2D(dHidden, f32ToBytes(hidden)))

		dWeights, err := d.Alloc(int64(len(weights) * 4))
		require.NoError(t, err)
		defer d.Free(dWeights)
		require.NoError(t, d.MemcpyH2D(dWeights, f32ToBytes(weights)))

		dOut, err := d.Alloc(int64(hiddenDim * 4))
		require.NoError(t, err)
		defer d.Free(dOut)

		runRec(t, ctx, eng, func(p *prog.Plan) { recMeanPool(p, dWeights, dHidden, dOut, seqLen, hiddenDim) })

		outBytes := make([]byte, hiddenDim*4)
		require.NoError(t, d.MemcpyD2H(outBytes, dOut))
		return bytesToF32(outBytes, hiddenDim)
	}

	t.Run("masked positions are excluded from the average", func(t *testing.T) {
		hidden := []float32{
			1, 2, 3, 4,
			10, 20, 30, 40,
			100, 200, 300, 400,
		}
		got := run(t, hidden, []float32{1, 0, 1}, 3, 4)
		assert.InDeltaSlice(t, []float32{50.5, 101, 151.5, 202}, got, 1e-3)
	})

	t.Run("all-valid mask is the plain average", func(t *testing.T) {
		got := run(t, []float32{2, 4, 6, 8}, []float32{1, 1}, 2, 2)
		assert.InDeltaSlice(t, []float32{4, 6}, got, 1e-3)
	})

	t.Run("a single position is returned unchanged", func(t *testing.T) {
		got := run(t, []float32{3, -5, 7}, []float32{1}, 1, 3)
		assert.InDeltaSlice(t, []float32{3, -5, 7}, got, 1e-5)
	})

	t.Run("a one-hot mask selects exactly that row", func(t *testing.T) {
		got := run(t, []float32{1, 2, 3, 4}, []float32{0, 1}, 2, 2)
		assert.InDeltaSlice(t, []float32{3, 4}, got, 1e-5)
	})
}

func TestSelectCLS(t *testing.T) {
	t.Run("copies the first row of the hidden states", func(t *testing.T) {
		ctx, _, d := cpuTestEngine(t)

		const hiddenDim = 4
		hidden := []float32{
			1, 2, 3, 4,
			10, 20, 30, 40,
			100, 200, 300, 400,
		}

		dHidden, err := d.Alloc(int64(len(hidden) * 4))
		require.NoError(t, err)
		defer d.Free(dHidden)
		require.NoError(t, d.MemcpyH2D(dHidden, f32ToBytes(hidden)))

		dOut, err := d.Alloc(int64(hiddenDim * 4))
		require.NoError(t, err)
		defer d.Free(dOut)

		require.NoError(t, SelectCLS(ctx, dHidden, dOut, hiddenDim))

		outBytes := make([]byte, hiddenDim*4)
		require.NoError(t, d.MemcpyD2H(outBytes, dOut))
		assert.Equal(t, []float32{1, 2, 3, 4}, bytesToF32(outBytes, hiddenDim))
	})

	t.Run("a nil driver in the context errors", func(t *testing.T) {
		err := SelectCLS(backend.DriverContext{}, nil, nil, 4)
		assert.ErrorContains(t, err, "nil driver")
	})
}
