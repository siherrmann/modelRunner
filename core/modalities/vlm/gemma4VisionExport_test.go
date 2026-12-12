package vlm

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGemma4ResizeTarget(t *testing.T) {
	t.Run("matches the unexported implementation", func(t *testing.T) {
		th, tw := Gemma4ResizeTarget(533, 800, 16, 280, 3)
		eh, ew := gemma4ResizeTarget(533, 800, 16, 280, 3)
		assert.Equal(t, eh, th)
		assert.Equal(t, ew, tw)
		assert.Equal(t, 624, th)
		assert.Equal(t, 960, tw)
	})
}

func TestGemma4VisionEncoder_GPUContext(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	ctx := enc.GPUContext(env.Stream)
	assert.Equal(t, env.Stream, ctx.Stream)
	assert.Equal(t, env.G.Driver, ctx.Driver)
	assert.NotNil(t, getMathEngine(ctx))
}
