package diffusion

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// tinyFluxRun is a tiny FLUX checkpoint loaded into a denoiser on the shared device.
type tinyFluxRun struct {
	env *graphTestEnv
	ft  *fluxTiny
	d   *MMDiTDenoiser
	// inputs of a step
	latents, txt, pooled []float32
	gridH, gridW         int
}

const tinyTxtN = 8

// newTinyFluxRun builds the tiny checkpoint and a denoiser over it, with random
// inputs for a 4x4 token grid and tinyTxtN text tokens.
func newTinyFluxRun(t *testing.T) *tinyFluxRun {
	t.Helper()
	env := newGraphTestEnv(t)
	cfg := tinyFluxConfig()
	ft := newFluxTiny(t, cfg, 1, nil)
	d := NewMMDiTDenoiser(env.bmr, ft.reader, cfg)
	t.Cleanup(func() { _ = d.Close() })
	rng := rand.New(rand.NewSource(7))
	const gridH, gridW = 4, 4
	return &tinyFluxRun{
		env: env, ft: ft, d: d, gridH: gridH, gridW: gridW,
		latents: gaussVals(rng, gridH*gridW*cfg.Spec.InChannels, 1, 0),
		txt:     gaussVals(rng, tinyTxtN*cfg.Spec.JointDim, 1, 0),
		pooled:  gaussVals(rng, cfg.Spec.PooledDim, 1, 0),
	}
}

// prepare builds the compiled step, skipping the test where the backend cannot replay compiled programs.
func (r *tinyFluxRun) prepare(t *testing.T) {
	t.Helper()
	err := r.d.Prepare(r.gridH, r.gridW, tinyTxtN)
	skipIfNoCompiledPath(t, err)
	require.NoError(t, err)
}

// stage uploads the conditioning and the latents.
func (r *tinyFluxRun) stage(t *testing.T) {
	t.Helper()
	require.NoError(t, r.d.SetConditioning(r.env.upload(t, r.txt), r.env.upload(t, r.pooled)))
	require.NoError(t, r.d.SetLatents(r.env.upload(t, r.latents)))
}

func TestNewMMDiTDenoiser(t *testing.T) {
	t.Run("a CPU base wires the device handles", func(t *testing.T) {
		d := NewMMDiTDenoiser(newCPUBase(t), nil, DefaultFluxConfig())
		assert.NotNil(t, d.Driver)
		assert.NotNil(t, d.Engine)
		assert.Equal(t, 24, d.Config.Spec.Heads)
	})

	t.Run("a nil base leaves the device handles empty", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, DefaultFluxConfig())
		assert.Nil(t, d.Driver)
		assert.Nil(t, d.Engine)
	})
}

func Test_fillTensor(t *testing.T) {
	env := newGraphTestEnv(t)
	build := func(t *testing.T, floats int) (*ggraph.Graph, ggraph.TensorID) {
		g := ggraph.NewGraph(&ggraph.PlannedExecutor{Driver: env.g.Driver}, nil)
		var id ggraph.TensorID
		_, err := graphs.BuildProgram(g, func(bg *graphs.Builder) error {
			id = bg.P.Pinned("fill", floats)
			dst := bg.P.Tensor("copy", floats)
			bg.CopyInto("copy", id, dst, floats)
			return nil
		})
		require.NoError(t, err)
		require.NoError(t, g.Materialize(env.g.Driver, gcompile.PlannedBuffers{}))
		t.Cleanup(func() { g.ReleasePools(env.g.Driver) })
		return g, id
	}

	t.Run("fills a tensor smaller than one chunk", func(t *testing.T) {
		g, id := build(t, 100)
		require.NoError(t, fillTensor(env.g.Driver, g, id, 100, 2.5))
		got := env.download(t, g.View(id, 100), 100)
		for i, v := range got {
			require.Equal(t, float32(2.5), v, "element %d", i)
		}
	})

	t.Run("fills a tensor of several chunks including the ragged tail", func(t *testing.T) {
		const n = (1 << 20) + (1 << 20) + 37
		g, id := build(t, n)
		require.NoError(t, fillTensor(env.g.Driver, g, id, n, 1))
		got := env.download(t, g.View(id, n), n)
		assert.Equal(t, float32(1), got[0])
		assert.Equal(t, float32(1), got[1<<20])
		assert.Equal(t, float32(1), got[n-1])
	})

	t.Run("a graph that is not materialized has no tensor to fill", func(t *testing.T) {
		g := ggraph.NewGraph(&ggraph.PlannedExecutor{Driver: env.g.Driver}, nil)
		assert.ErrorContains(t, fillTensor(env.g.Driver, g, 0, 4, 1), "not materialized")
	})
}

func TestMMDiTDenoiser_Prepare(t *testing.T) {
	t.Run("a denoiser without a device is rejected", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, tinyFluxConfig())
		assert.ErrorContains(t, d.Prepare(4, 4, tinyTxtN), "GPU driver")
	})

	t.Run("a math engine without a module cannot host the graph", func(t *testing.T) {
		d := NewMMDiTDenoiser(newCPUBase(t), nil, tinyFluxConfig())
		d.Engine = nil
		assert.Error(t, d.Prepare(4, 4, tinyTxtN))
	})

	t.Run("empty token counts are rejected", func(t *testing.T) {
		r := newTinyFluxRun(t)
		assert.ErrorContains(t, r.d.Prepare(0, 4, tinyTxtN), "image tokens")
		assert.ErrorContains(t, r.d.Prepare(4, 4, 0), "text tokens")
	})

	t.Run("a checkpoint without a tensor names it", func(t *testing.T) {
		env := newGraphTestEnv(t)
		cfg := tinyFluxConfig()
		ft := newFluxTiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			delete(ts, "double_blocks.1.img_attn.qkv.weight")
			delete(ts, "single_blocks.0.linear2.bias")
		})
		d := NewMMDiTDenoiser(env.bmr, ft.reader, cfg)
		defer d.Close()
		err := d.Prepare(4, 4, tinyTxtN)
		require.Error(t, err)
		assert.ErrorContains(t, err, "double_blocks.1.img_attn.qkv.weight")
		assert.ErrorContains(t, err, "single_blocks.0.linear2.bias")
	})

	t.Run("a second call for the same shape keeps the compiled step, a new shape rebuilds it", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		first := r.d.graph
		require.NoError(t, r.d.Prepare(r.gridH, r.gridW, tinyTxtN))
		assert.Same(t, first, r.d.graph)
		require.NoError(t, r.d.Prepare(2, 2, tinyTxtN))
		assert.NotSame(t, first, r.d.graph)
		assert.Equal(t, fluxGraphKey{2, 2, tinyTxtN}, r.d.graph.key)
	})
}

func TestMMDiTDenoiser_current(t *testing.T) {
	t.Run("before Prepare there is no compiled step", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, tinyFluxConfig())
		_, err := d.current()
		assert.ErrorContains(t, err, "Prepare")
	})

	t.Run("after Prepare it returns the step", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		c, err := r.d.current()
		require.NoError(t, err)
		assert.Equal(t, r.gridH*r.gridW, c.imgN)
	})
}

func TestMMDiTDenoiser_SetConditioning(t *testing.T) {
	r := newTinyFluxRun(t)
	t.Run("before Prepare it is an error", func(t *testing.T) {
		assert.ErrorContains(t, r.d.SetConditioning(nil, nil), "Prepare")
	})

	r.prepare(t)
	t.Run("a text embedding that is too small is rejected", func(t *testing.T) {
		err := r.d.SetConditioning(r.env.upload(t, r.txt[:10]), r.env.upload(t, r.pooled))
		assert.ErrorContains(t, err, "text embedding must hold")
		assert.Error(t, r.d.SetConditioning(nil, r.env.upload(t, r.pooled)))
	})
	t.Run("a pooled vector that is too small is rejected", func(t *testing.T) {
		err := r.d.SetConditioning(r.env.upload(t, r.txt), r.env.upload(t, r.pooled[:3]))
		assert.ErrorContains(t, err, "pooled vector must hold")
		assert.Error(t, r.d.SetConditioning(r.env.upload(t, r.txt), nil))
	})
	t.Run("valid buffers are staged", func(t *testing.T) {
		assert.NoError(t, r.d.SetConditioning(r.env.upload(t, r.txt), r.env.upload(t, r.pooled)))
	})
}

func TestMMDiTDenoiser_SetLatents(t *testing.T) {
	r := newTinyFluxRun(t)
	t.Run("before Prepare it is an error", func(t *testing.T) {
		assert.ErrorContains(t, r.d.SetLatents(nil), "Prepare")
	})

	r.prepare(t)
	t.Run("latents that are too small are rejected", func(t *testing.T) {
		assert.ErrorContains(t, r.d.SetLatents(r.env.upload(t, r.latents[:5])), "latents must hold")
		assert.Error(t, r.d.SetLatents(nil))
	})
	t.Run("the staged latents come back unchanged", func(t *testing.T) {
		require.NoError(t, r.d.SetLatents(r.env.upload(t, r.latents)))
		out, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(out)
		assert.Equal(t, r.latents, r.env.download(t, out, len(r.latents)))
	})
}

func TestMMDiTDenoiser_Step(t *testing.T) {
	t.Run("before Prepare it is an error", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, tinyFluxConfig())
		assert.ErrorContains(t, d.Step(1, -0.25), "Prepare")
	})

	r := newTinyFluxRun(t)
	r.prepare(t)
	r.stage(t)
	cfg := r.ft.cfg
	const sigma, dt = 0.8, -0.25
	require.NoError(t, r.d.Step(sigma, dt))
	n := r.gridH * r.gridW * cfg.Spec.InChannels

	want := refFluxVelocity(r.ft, r.latents, r.txt, r.pooled, sigma, r.gridH, r.gridW, tinyTxtN)
	vel, err := r.d.Velocity()
	require.NoError(t, err)
	defer r.env.g.Driver.Free(vel)
	gotVel := r.env.download(t, vel, n)

	t.Run("the velocity matches a float64 forward pass of the whole transformer", func(t *testing.T) {
		require.True(t, allFinite(gotVel))
		relClose(t, want, gotVel, 0.01, "velocity")
	})

	t.Run("the latents advance by dt times the velocity (Euler step)", func(t *testing.T) {
		wantLat := make([]float64, n)
		for i := range wantLat {
			wantLat[i] = float64(r.latents[i]) + dt*want[i]
		}
		lat, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(lat)
		relClose(t, wantLat, r.env.download(t, lat, n), 0.03, "latents")
	})

	t.Run("the unpacked image is the latents in the VAE layout", func(t *testing.T) {
		lat, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(lat)
		img, err := r.d.Image()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(img)
		packed := r.env.download(t, lat, n)
		want := refUnpack(f64s(packed), r.gridH, r.gridW, cfg.LatentChannels)
		assert.Equal(t, f32s(want), r.env.download(t, img, n), "unpacking only moves values")
	})

	t.Run("a second step continues from the updated latents", func(t *testing.T) {
		before, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(before)
		prev := append([]float32(nil), r.env.download(t, before, n)...)
		require.NoError(t, r.d.Step(0.55, -0.3))
		after, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(after)
		assert.NotEqual(t, prev, r.env.download(t, after, n))
	})

	t.Run("a step size of zero leaves the latents unchanged", func(t *testing.T) {
		cur, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(cur)
		prev := append([]float32(nil), r.env.download(t, cur, n)...)
		require.NoError(t, r.d.Step(0.3, 0))
		next, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(next)
		assert.Equal(t, prev, r.env.download(t, next, n))
	})
}

func TestMMDiTDenoiser_Latents(t *testing.T) {
	t.Run("before Prepare it is an error", func(t *testing.T) {
		_, err := NewMMDiTDenoiser(nil, nil, tinyFluxConfig()).Latents()
		assert.ErrorContains(t, err, "Prepare")
	})

	t.Run("it returns a buffer of the packed latent size", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		r.stage(t)
		a, err := r.d.Latents()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(a)
		assert.EqualValues(t, int64(len(r.latents))*4, a.Size())
	})
}

func TestMMDiTDenoiser_Image(t *testing.T) {
	t.Run("before Prepare it is an error", func(t *testing.T) {
		_, err := NewMMDiTDenoiser(nil, nil, tinyFluxConfig()).Image()
		assert.ErrorContains(t, err, "Prepare")
	})

	t.Run("it returns a buffer of the latent size", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		r.stage(t)
		require.NoError(t, r.d.Step(1, 0))
		img, err := r.d.Image()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(img)
		assert.EqualValues(t, int64(len(r.latents))*4, img.Size())
	})
}

func TestMMDiTDenoiser_Velocity(t *testing.T) {
	t.Run("before Prepare it is an error", func(t *testing.T) {
		_, err := NewMMDiTDenoiser(nil, nil, tinyFluxConfig()).Velocity()
		assert.ErrorContains(t, err, "Prepare")
	})

	t.Run("it returns a finite buffer of the latent size", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		r.stage(t)
		require.NoError(t, r.d.Step(1, 0))
		vel, err := r.d.Velocity()
		require.NoError(t, err)
		defer r.env.g.Driver.Free(vel)
		assert.EqualValues(t, int64(len(r.latents))*4, vel.Size())
		assert.True(t, allFinite(r.env.download(t, vel, len(r.latents))))
	})
}

func TestMMDiTDenoiser_readTensor(t *testing.T) {
	t.Run("before Prepare it is an error", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, tinyFluxConfig())
		_, err := d.readTensor(func(c *compiledFlux) (ggraph.TensorID, int) { return c.h.Latents, 1 })
		assert.ErrorContains(t, err, "Prepare")
	})

	t.Run("it copies the tensor the selector names", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		r.stage(t)
		out, err := r.d.readTensor(func(c *compiledFlux) (ggraph.TensorID, int) { return c.h.Latents, 4 })
		require.NoError(t, err)
		defer r.env.g.Driver.Free(out)
		assert.Equal(t, r.latents[:4], r.env.download(t, out, 4))
	})
}

func TestMMDiTDenoiser_releaseLocked(t *testing.T) {
	t.Run("an unprepared denoiser has nothing to release", func(t *testing.T) {
		d := NewMMDiTDenoiser(nil, nil, tinyFluxConfig())
		assert.NotPanics(t, d.releaseLocked)
	})

	t.Run("a prepared denoiser drops its step", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		r.d.mu.Lock()
		r.d.releaseLocked()
		r.d.mu.Unlock()
		assert.Nil(t, r.d.graph)
	})
}

func TestMMDiTDenoiser_Release(t *testing.T) {
	r := newTinyFluxRun(t)
	r.prepare(t)
	r.d.Release()
	assert.Nil(t, r.d.graph)
	assert.NotPanics(t, r.d.Release, "releasing twice is harmless")
	_, err := r.d.current()
	assert.Error(t, err)
}

func TestMMDiTDenoiser_Close(t *testing.T) {
	t.Run("it releases the step and is repeatable", func(t *testing.T) {
		r := newTinyFluxRun(t)
		r.prepare(t)
		assert.NoError(t, r.d.Close())
		assert.NoError(t, r.d.Close())
		assert.Nil(t, r.d.graph)
	})

	t.Run("an empty denoiser closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&MMDiTDenoiser{}).Close())
	})
}
