package diffusion

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
)

func sigmoid32(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func zeros(n int) []float32 { return make([]float32, n) }

func TestGenerateGaussianNoise(t *testing.T) {
	t.Run("length matches and zero length is empty", func(t *testing.T) {
		assert.Len(t, GenerateGaussianNoise(16, 1), 16)
		assert.Empty(t, GenerateGaussianNoise(0, 1))
	})

	t.Run("same seed reproduces, different seeds differ", func(t *testing.T) {
		a := GenerateGaussianNoise(64, 7)
		assert.Equal(t, a, GenerateGaussianNoise(64, 7))
		assert.NotEqual(t, a, GenerateGaussianNoise(64, 8))
	})

	t.Run("seed 0 falls back to seed 42", func(t *testing.T) {
		assert.Equal(t, GenerateGaussianNoise(32, 42), GenerateGaussianNoise(32, 0))
	})

	t.Run("samples are standard normal", func(t *testing.T) {
		n := 20000
		xs := GenerateGaussianNoise(n, 3)
		var sum, sq float64
		for _, v := range xs {
			sum += float64(v)
			sq += float64(v) * float64(v)
		}
		mean := sum / float64(n)
		assert.InDelta(t, 0, mean, 0.05)
		assert.InDelta(t, 1, sq/float64(n)-mean*mean, 0.05)
	})
}

func TestGetTimestepEmbeddingFloat(t *testing.T) {
	env := newCPUEnv(t)
	var e timestepEmbedder
	defer e.release()

	t.Run("layout is cos half then sin half", func(t *testing.T) {
		d, err := e.embed(env.ctx, []float64{0, 1}, 4)
		require.NoError(t, err)
		defer env.ctx.FreeBuf(d)
		got := env.down(t, d, 8)
		assert.Equal(t, []float32{1, 1, 0, 0}, got[:4])
		f1 := 0.01 // exp(-ln(10000)*1/2)
		want := []float64{math.Cos(1), math.Cos(f1), math.Sin(1), math.Sin(f1)}
		for i, w := range want {
			assert.InDelta(t, w, float64(got[4+i]), 1e-5, "idx %d", i)
		}
	})

	t.Run("fractional timesteps are honoured", func(t *testing.T) {
		d, err := e.embed(env.ctx, []float64{0.5}, 2)
		require.NoError(t, err)
		defer env.ctx.FreeBuf(d)
		got := env.down(t, d, 2)
		assert.InDelta(t, math.Cos(0.5), float64(got[0]), 1e-5)
		assert.InDelta(t, math.Sin(0.5), float64(got[1]), 1e-5)
	})

	t.Run("invalid arguments are rejected", func(t *testing.T) {
		_, err := e.embed(env.ctx, nil, 4)
		assert.Error(t, err)
		_, err = e.embed(core.GPUContext{}, []float64{1}, 4)
		assert.Error(t, err)
	})
}

func TestTimestepEmbedderReplaysOneProgramPerShape(t *testing.T) {
	env := newCPUEnv(t)
	var e timestepEmbedder
	defer e.release()
	for _, ts := range []float64{0, 1, 500} {
		d, err := e.embed(env.ctx, []float64{ts}, 8)
		require.NoError(t, err)
		got := env.down(t, d, 8)
		env.ctx.FreeBuf(d)
		for i := 0; i < 4; i++ {
			f := math.Pow(10000, -float64(i)/4)
			assert.InDelta(t, math.Cos(ts*f), float64(got[i]), 1e-5)
			assert.InDelta(t, math.Sin(ts*f), float64(got[4+i]), 1e-5)
		}
	}
	assert.Equal(t, 1, e.progs.Builds, "one compiled program serves every step of that shape")
}
