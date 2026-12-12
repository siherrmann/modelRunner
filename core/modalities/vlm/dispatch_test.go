package vlm

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEngineResolver_GetGPUWeight(t *testing.T) {
	r := engineResolver{}
	assert.Nil(t, r.GetGPUWeight("any"))
	assert.Nil(t, r.GetGPUWeight(""))
}

func TestEngineResolver_HasWeight(t *testing.T) {
	r := engineResolver{}
	assert.False(t, r.HasWeight("any"))
	assert.False(t, r.HasWeight(""))
}

func TestEngineResolver_GetTensor(t *testing.T) {
	r := engineResolver{}
	data, err := r.GetTensor("w.weight")
	assert.Nil(t, data)
	require.Error(t, err)
	assert.ErrorContains(t, err, "w.weight")
}

func Test_withEngine(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("nil engine keeps context", func(t *testing.T) {
		ctx := core.GPUContext{Driver: env.G.Driver}
		out := withEngine(ctx, nil)
		assert.Nil(t, out.Weights)
	})
	t.Run("installs engine resolver when none present", func(t *testing.T) {
		ctx := core.GPUContext{Driver: env.G.Driver}
		out := withEngine(ctx, env.G.Engine)
		er, ok := out.Weights.(engineResolver)
		require.True(t, ok)
		assert.Equal(t, env.G.Engine, er.eng)
		assert.Equal(t, env.G.Engine, getMathEngine(out))
	})
	t.Run("keeps existing resolver engine", func(t *testing.T) {
		ctx := core.GPUContext{Driver: env.G.Driver, Weights: engineResolver{eng: env.G.Engine}}
		var other backend.MathEngine
		out := withEngine(ctx, other)
		er, ok := out.Weights.(engineResolver)
		require.True(t, ok)
		assert.Equal(t, env.G.Engine, er.eng)
	})
}

func Test_getMathEngine(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("empty context has no engine", func(t *testing.T) {
		assert.Nil(t, getMathEngine(core.GPUContext{}))
	})
	t.Run("engineResolver supplies engine", func(t *testing.T) {
		ctx := core.GPUContext{Weights: engineResolver{eng: env.G.Engine}}
		assert.Equal(t, env.G.Engine, getMathEngine(ctx))
	})
	t.Run("model loader supplies engine", func(t *testing.T) {
		assert.NotNil(t, getMathEngine(env.Ctx))
	})
}
