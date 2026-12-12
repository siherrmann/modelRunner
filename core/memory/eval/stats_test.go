package eval

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestWilson(t *testing.T) {
	t.Run("an interval around the rate", func(t *testing.T) {
		lo, hi := Wilson(8, 16)
		assert.Less(t, lo, 0.5)
		assert.Greater(t, hi, 0.5)
	})
	t.Run("no trials", func(t *testing.T) {
		lo, hi := Wilson(0, 0)
		assert.Equal(t, [2]float64{0, 1}, [2]float64{lo, hi})
	})
}

func TestPaired(t *testing.T) {
	t.Run("the discordant items", func(t *testing.T) {
		p := Paired([]bool{true, false, true}, []bool{false, false, true})
		assert.Equal(t, 3, p.N)
		assert.Equal(t, 1, p.OnlyA)
		assert.Equal(t, 0, p.OnlyB)
	})
}

func TestMedian(t *testing.T) {
	t.Run("the upper middle element", func(t *testing.T) {
		xs := []float64{4, 1, 3, 2}
		assert.Equal(t, 3.0, Median(xs))
		assert.Equal(t, []float64{4, 1, 3, 2}, xs, "the input is not modified")
	})
	t.Run("empty", func(t *testing.T) {
		assert.Equal(t, 0.0, Median(nil))
	})
}

func TestPercentile(t *testing.T) {
	t.Run("the index rule", func(t *testing.T) {
		assert.Equal(t, 1.0, Percentile([]float64{3, 1, 2}, 0))
		assert.Equal(t, 3.0, Percentile([]float64{3, 1, 2}, 1))
	})
	t.Run("empty", func(t *testing.T) {
		assert.Equal(t, 0.0, Percentile(nil, 0.5))
	})
}

func TestRate(t *testing.T) {
	t.Run("a proportion with its interval", func(t *testing.T) {
		m := Rate("x", 1, 4)
		assert.Equal(t, 0.25, m.Value)
		assert.Equal(t, "rate", m.Unit)
		assert.Less(t, m.Lo, 0.25)
		assert.Greater(t, m.Hi, 0.25)
	})
	t.Run("no items", func(t *testing.T) {
		m := Rate("x", 0, 0)
		assert.Equal(t, 0.0, m.Value)
		assert.Equal(t, 1.0, m.Hi)
	})
}

func TestSeeds(t *testing.T) {
	t.Run("consecutive seeds", func(t *testing.T) {
		assert.Equal(t, []int64{7, 8, 9}, Seeds(7, 3))
		assert.Empty(t, Seeds(7, 0))
	})
}
