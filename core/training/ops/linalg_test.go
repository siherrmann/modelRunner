package ops_test

import (
	"sync/atomic"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
)

func TestParallelFor(t *testing.T) {
	for _, n := range []int{0, 1, 5, 1000} {
		t.Run(map[int]string{0: "runs nothing for an empty range", 1: "runs a single item", 5: "covers a short range once", 1000: "covers a long range once"}[n], func(t *testing.T) {
			hits := make([]int32, n)
			ops.ParallelFor(n, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					atomic.AddInt32(&hits[i], 1)
				}
			})
			for i, h := range hits {
				assert.Equal(t, int32(1), h, "item %d", i)
			}
		})
	}
}

func TestGemmNT(t *testing.T) {
	a, b := []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8} // both 2x2
	t.Run("overwrites", func(t *testing.T) {
		c := []float32{9, 9, 9, 9}
		ops.GemmNT(c, a, b, 2, 2, 2, false)
		assert.Equal(t, []float32{17, 23, 39, 53}, c)
	})
	t.Run("accumulates", func(t *testing.T) {
		c := []float32{1, 1, 1, 1}
		ops.GemmNT(c, a, b, 2, 2, 2, true)
		assert.Equal(t, []float32{18, 24, 40, 54}, c)
	})
}
