package formats

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQuantizeQ6_K(t *testing.T) {
	roundTrip := func(t *testing.T, src []float32) []float32 {
		t.Helper()
		q, out := make([]byte, len(src)/256*210), make([]float32, len(src))
		QuantizeQ6_K(src, q)
		require.NoError(t, DequantizeQ6_KToF32Bytes(q, Float32SliceToBytes(out)))
		return out
	}
	for name, c := range map[string]struct {
		value func(r *rand.Rand, i int) float32
		tol   float64
	}{
		"weights of a model":        {func(r *rand.Rand, _ int) float32 { return float32(r.NormFloat64() * 0.02) }, 0.022},
		"positive":                  {func(_ *rand.Rand, i int) float32 { return float32(i%97)*0.01 + 0.5 }, 0.015},
		"negative":                  {func(_ *rand.Rand, i int) float32 { return -float32(i%97)*0.01 - 0.5 }, 0.015},
		"groups of different sizes": {func(r *rand.Rand, i int) float32 { return float32(1+i/16%16) * float32(r.NormFloat64()) }, 0.03},
		"zeros":                     {func(*rand.Rand, int) float32 { return 0 }, 0},
	} {
		t.Run(name, func(t *testing.T) {
			r, src := rand.New(rand.NewSource(1)), make([]float32, 256*7)
			for i := range src {
				src[i] = c.value(r, i)
			}
			assert.LessOrEqual(t, relErr(t, roundTrip(t, src), src), c.tol)
		})
	}
	t.Run("a zero group and a zero block next to others", func(t *testing.T) {
		src := make([]float32, 512)
		for i := range src[:16] {
			src[i] = float32(i)
		}
		got := roundTrip(t, src)
		assert.InDeltaSlice(t, src[:16], got[:16], 0.3)
		assert.Equal(t, src[16:], got[16:])
	})
}

func TestCode6(t *testing.T) {
	t.Run("rounds and stays in range", func(t *testing.T) {
		assert.Equal(t, []int{2, -32, 31, 0}, []int{code6(1.1, 0.5), code6(-100, 1), code6(100, 1), code6(1, 0)})
	})
}

func TestBestScale6(t *testing.T) {
	t.Run("exact codes", func(t *testing.T) { assert.InDelta(t, 0.25, bestScale6([]float32{-8, 4, 0.25, 0}), 1e-6) })
	t.Run("the furthest value is positive", func(t *testing.T) { assert.InDelta(t, -0.25, bestScale6([]float32{8, -4}), 1e-6) })
	t.Run("zeros", func(t *testing.T) { assert.Zero(t, bestScale6(make([]float32, 16))) })
}
