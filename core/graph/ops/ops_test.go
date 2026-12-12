package ops

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core"
)

func TestMathEngine(t *testing.T) {
	for _, useWM := range []bool{false, true} {
		name := "ModelLoader"
		if useWM {
			name = "WeightManager"
		}
		t.Run(name+" resolves an engine", func(t *testing.T) {
			ctx, done := newCtx(t, useWM)
			defer done()
			assert.NotNil(t, MathEngine(ctx))
		})
	}

	t.Run("a context with no weight holder resolves to nil", func(t *testing.T) {
		assert.Nil(t, MathEngine(core.GPUContext{}))
	})

	t.Run("a nil-valued holder resolves to nil rather than panicking", func(t *testing.T) {
		assert.Nil(t, MathEngine(core.GPUContext{Weights: (*core.ModelLoader)(nil)}))
		assert.Nil(t, MathEngine(core.GPUContext{Weights: &core.ModelLoader{}}))
		assert.Nil(t, MathEngine(core.GPUContext{Weights: (*core.WeightManager)(nil)}))
	})
}

func TestAttentionScale(t *testing.T) {
	assert.InDelta(t, 0.125, float64(AttentionScale(64)), 1e-6)
	assert.InDelta(t, 1.0/16.0, float64(AttentionScale(256)), 1e-6)
	assert.Equal(t, float32(1.0), AttentionScale(0))
	assert.Equal(t, float32(1.0), AttentionScale(-8))
}
