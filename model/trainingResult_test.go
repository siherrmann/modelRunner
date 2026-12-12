package model

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestEvalResult_Perplexity(t *testing.T) {
	t.Run("is exp of the loss", func(t *testing.T) {
		assert.InDelta(t, math.E, EvalResult{Loss: 1}.Perplexity(), 1e-12)
	})
}

func TestChoice_Best(t *testing.T) {
	t.Run("returns the most likely option", func(t *testing.T) {
		i, p := Choice{Options: []string{"a", "b", "c"}, P: []float64{0.2, 0.7, 0.1}}.Best()
		assert.Equal(t, 1, i)
		assert.Equal(t, 0.7, p)
	})

	t.Run("a choice without options has none", func(t *testing.T) {
		i, p := Choice{}.Best()
		assert.Equal(t, -1, i)
		assert.Zero(t, p)
	})
}
