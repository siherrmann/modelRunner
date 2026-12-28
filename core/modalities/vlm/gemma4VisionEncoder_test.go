package vlm

import (
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

func TestNewGemma4VisionEncoder(t *testing.T) {
	env := newCPUEnv(t)

	t.Run("builds from synthetic checkpoint", func(t *testing.T) {
		enc := newTinyGemma4Encoder(t, env)
		defer enc.Close()
		assert.Equal(t, 8, enc.HiddenDim)
		assert.Equal(t, 6, enc.LLMHiddenDim)
		assert.Equal(t, 2, enc.PoolingKernelSize)
		require.Len(t, enc.Weights.Layers, 1)
		assert.NotNil(t, enc.Weights.Layers[0].Wq)
		assert.NotNil(t, enc.onesHidden)
		assert.NotNil(t, enc.onesHead)
		assert.NotNil(t, enc.weightMgr)
		assert.EqualValues(t, -5, enc.Weights.Layers[0].QClip.InMin)
		assert.EqualValues(t, 5, enc.Weights.Layers[0].QClip.InMax)
	})
	t.Run("rejects provider without vision tensors", func(t *testing.T) {
		enc, err := NewGemma4VisionEncoder(env.G.Driver, env.G.Engine, env.Stream, &mockTensorProvider{tensors: map[string][]float32{}}, tinyGemma4Spec())
		assert.Nil(t, enc)
		require.Error(t, err)
		assert.ErrorContains(t, err, "patch_embedder")
	})
}

func Test_onesFloat32(t *testing.T) {
	t.Run("zero length", func(t *testing.T) {
		assert.Empty(t, onesFloat32(0))
	})
	t.Run("all ones", func(t *testing.T) {
		assert.Equal(t, []float32{1, 1, 1}, onesFloat32(3))
	})
}

func TestGemma4VisionEncoder_Close(t *testing.T) {
	env := newCPUEnv(t)
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var enc *Gemma4VisionEncoder
		assert.NotPanics(t, enc.Close)
	})
	t.Run("releases a real encoder", func(t *testing.T) {
		enc := newTinyGemma4Encoder(t, env)
		assert.NotPanics(t, enc.Close)
	})
}

func TestGemma4VisionEncoder_gpuCtx(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	ctx := enc.gpuCtx(env.Stream)
	assert.Equal(t, env.G.Driver, ctx.Driver)
	assert.Equal(t, env.Stream, ctx.Stream)
	assert.NotNil(t, ctx.Weights, "weight manager must be wired so the math engine resolves")
	assert.NotNil(t, getMathEngine(ctx))
}

func TestGemma4VisionEncoder_EncodeRaw(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	ctx := enc.gpuCtx(env.Stream)
	patches, xPos, yPos, gh, gw := tinyGemma4Patches()

	t.Run("pools patches into tokens", func(t *testing.T) {
		d, n, err := enc.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		require.NotNil(t, d)
		defer env.Ctx.FreeBuf(d)
		assert.Equal(t, 4, n)
		out := downloadF32(t, env.G.Driver, d, n*enc.HiddenDim)
		requireFinite(t, out)
		var nonZero bool
		for _, v := range out {
			if v != 0 {
				nonZero = true
			}
		}
		assert.True(t, nonZero, "encoder output must not be all zero")
	})
	t.Run("deterministic", func(t *testing.T) {
		d1, n, err := enc.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		d2, _, err := enc.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		assert.Equal(t, downloadF32(t, env.G.Driver, d1, n*enc.HiddenDim), downloadF32(t, env.G.Driver, d2, n*enc.HiddenDim))
		env.Ctx.FreeBuf(d1)
		env.Ctx.FreeBuf(d2)
	})
	t.Run("rejects wrong patch length", func(t *testing.T) {
		_, _, err := enc.EncodeRaw(ctx, patches[:10], xPos, yPos, gh, gw)
		require.Error(t, err)
		assert.ErrorContains(t, err, "patches length")
	})
	t.Run("rejects missing engine", func(t *testing.T) {
		bare := &Gemma4VisionEncoder{}
		_, _, err := bare.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no GPU driver/engine")
	})
	t.Run("standardize checkpoints are rejected", func(t *testing.T) {
		std := newTinyGemma4Encoder(t, env)
		defer std.Close()
		std.Weights.StdBias = std.onesHidden
		std.Weights.StdScale = std.onesHidden
		_, _, err := std.EncodeRaw(std.gpuCtx(env.Stream), patches, xPos, yPos, gh, gw)
		require.Error(t, err)
		assert.ErrorContains(t, err, "standardize")
		std.Weights.StdBias, std.Weights.StdScale = nil, nil
	})
	t.Run("encodes and projects an image on the real checkpoint", func(t *testing.T) {
		requireE2E(t)
		provider := requireGemma4VisionCheckpoint(t)
		const imgPath = "../../../.cache/test_mountain.jpg"
		base, err := core.NewBaseModelRunner(gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, true)
		require.NoError(t, err)
		defer base.Close()
		stream, err := base.Gpuer.Driver.CreateStream()
		require.NoError(t, err)
		defer base.Gpuer.Driver.DestroyStream(stream)
		spec, err := Gemma4VisionSpecFromConfigJSON(filepath.Join(filepath.Dir(GEMMA_4_VISION_CHECKPOINT_PATH), "config.json"))
		require.NoError(t, err)
		enc, err := NewGemma4VisionEncoder(base.Gpuer.Driver, base.Gpuer.Engine, stream, provider, spec)
		require.NoError(t, err)
		defer enc.Close()
		img, err := mediaimage.LoadImage(imgPath)
		require.NoError(t, err)
		p, xp, yp, gH, gW := gemma4Patchify(img, enc.PatchSize, enc.MaxSoftTokens, enc.PoolingKernelSize)
		gctx := enc.gpuCtx(stream)
		dRaw, numTokens, err := enc.EncodeRaw(gctx, p, xp, yp, gH, gW)
		require.NoError(t, err)
		dProjected, err := enc.Project(gctx, dRaw, numTokens)
		require.NoError(t, err)
		base.Gpuer.Driver.Free(dProjected)
	})
}

func TestGemma4VisionEncoder_Project(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	ctx := enc.gpuCtx(env.Stream)
	patches, xPos, yPos, gh, gw := tinyGemma4Patches()

	t.Run("projects into LLM hidden space", func(t *testing.T) {
		dRaw, n, err := enc.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		dProj, err := enc.Project(ctx, dRaw, n)
		require.NoError(t, err)
		defer env.Ctx.FreeBuf(dProj)
		out := downloadF32(t, env.G.Driver, dProj, n*enc.LLMHiddenDim)
		requireFinite(t, out)
		var nonZero bool
		for _, v := range out {
			if v != 0 {
				nonZero = true
			}
		}
		assert.True(t, nonZero)
	})
	t.Run("RMS normalises rows before projecting", func(t *testing.T) {
		// Identity-like check: scaling the input by a constant must not change the output.
		base := detVals(2*enc.HiddenDim, 21)
		scaled := make([]float32, len(base))
		for i, v := range base {
			scaled[i] = v * 10
		}
		d1 := uploadF32(t, env.G.Driver, base)
		d2 := uploadF32(t, env.G.Driver, scaled)
		o1, err := enc.Project(ctx, d1, 2)
		require.NoError(t, err)
		o2, err := enc.Project(ctx, d2, 2)
		require.NoError(t, err)
		a := downloadF32(t, env.G.Driver, o1, 2*enc.LLMHiddenDim)
		b := downloadF32(t, env.G.Driver, o2, 2*enc.LLMHiddenDim)
		for i := range a {
			assert.InDelta(t, a[i], b[i], 1e-3)
		}
		env.Ctx.FreeBuf(o1)
		env.Ctx.FreeBuf(o2)
	})
}

func TestGemma4VisionEncoder_Forward(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	ctx := enc.gpuCtx(env.Stream)
	patches, xPos, yPos, gh, gw := tinyGemma4Patches()

	t.Run("matches EncodeRaw then Project", func(t *testing.T) {
		dF, n, err := enc.Forward(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		assert.Equal(t, 4, n)
		dRaw, n2, err := enc.EncodeRaw(ctx, patches, xPos, yPos, gh, gw)
		require.NoError(t, err)
		dP, err := enc.Project(ctx, dRaw, n2)
		require.NoError(t, err)
		assert.Equal(t, downloadF32(t, env.G.Driver, dF, n*enc.LLMHiddenDim), downloadF32(t, env.G.Driver, dP, n*enc.LLMHiddenDim))
		env.Ctx.FreeBuf(dF)
		env.Ctx.FreeBuf(dP)
	})
	t.Run("propagates EncodeRaw errors", func(t *testing.T) {
		d, n, err := enc.Forward(ctx, patches[:3], xPos, yPos, gh, gw)
		assert.Nil(t, d)
		assert.Zero(t, n)
		assert.Error(t, err)
	})
}

func TestGemma4VisionEncoder_patchEmbed(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	prov := tinyGemma4Provider()
	h := enc.HiddenDim
	patchDim := 3 * enc.PatchSize * enc.PatchSize

	pixels := detVals(2*patchDim, 31)
	xs, ys := []int32{1, 3}, []int32{2, 0}
	dPix := uploadF32(t, env.G.Driver, pixels)
	dX := uploadF32Int(t, env.G.Driver, xs)
	dY := uploadF32Int(t, env.G.Driver, ys)

	got := recOnce(t, env, enc, 2*h, func(p *prog.Plan) backend.DevicePtr { return enc.recPatchEmbed(p, dPix, dX, dY, 2) })

	w := prov.tensors["model.vision_tower.patch_embedder.input_proj.weight"]
	table := prov.tensors["model.vision_tower.patch_embedder.position_embedding_table"]
	stride := enc.PositionEmbeddingSize * h
	for p := 0; p < 2; p++ {
		for j := 0; j < h; j++ {
			var want float32
			for k := 0; k < patchDim; k++ {
				want += pixels[p*patchDim+k] * w[j*patchDim+k]
			}
			want += table[int(xs[p])*h+j] + table[stride+int(ys[p])*h+j]
			assert.InDelta(t, want, got[p*h+j], 1e-4, "patch %d dim %d", p, j)
		}
	}
}

func TestGemma4VisionEncoder_permuteHeads(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()

	seq := 3
	src := make([]float32, seq*enc.NumHeads*enc.HeadDim)
	for i := range src {
		src[i] = float32(i)
	}
	d := uploadF32(t, env.G.Driver, src)
	got := recOnce(t, env, enc, len(src), func(p *prog.Plan) backend.DevicePtr { return enc.recPermute(p, d, seq, []int{1, 0, 2}) })
	// [seq, heads, hd] -> [heads, seq, hd]
	for s := 0; s < seq; s++ {
		for h := 0; h < enc.NumHeads; h++ {
			for e := 0; e < enc.HeadDim; e++ {
				want := src[(s*enc.NumHeads+h)*enc.HeadDim+e]
				assert.Equal(t, want, got[(h*seq+s)*enc.HeadDim+e])
			}
		}
	}
}

func TestGemma4VisionEncoder_permuteHeadsK(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()

	seq := 3
	src := make([]float32, seq*enc.NumHeads*enc.HeadDim)
	for i := range src {
		src[i] = float32(i)
	}
	d := uploadF32(t, env.G.Driver, src)
	got := recOnce(t, env, enc, len(src), func(p *prog.Plan) backend.DevicePtr { return enc.recPermute(p, d, seq, []int{1, 2, 0}) })
	// [seq, heads, hd] -> [heads, hd, seq]
	for s := 0; s < seq; s++ {
		for h := 0; h < enc.NumHeads; h++ {
			for e := 0; e < enc.HeadDim; e++ {
				want := src[(s*enc.NumHeads+h)*enc.HeadDim+e]
				assert.Equal(t, want, got[(h*enc.HeadDim+e)*seq+s])
			}
		}
	}
}

func TestGemma4VisionEncoder_clippedMatMul(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	d := env.G.Driver

	run := func(t *testing.T, in, w []float32, m, n, k int, clip Gemma4ClipBounds) []float32 {
		dIn, dW := uploadF32(t, d, in), uploadF32(t, d, w)
		return recOnce(t, env, enc, m*n, func(p *prog.Plan) backend.DevicePtr { return enc.recClippedMatMul(p, dIn, dW, m, n, k, clip) })
	}
	inf := float32(1e30)
	t.Run("no clipping is a plain matmul with transposed weight", func(t *testing.T) {
		got := run(t, []float32{1, 2}, []float32{3, 4, 5, 6}, 1, 2, 2, Gemma4ClipBounds{InMin: -inf, InMax: inf, OutMin: -inf, OutMax: inf})
		assert.Equal(t, []float32{11, 17}, got)
	})
	t.Run("clamps the input before the matmul", func(t *testing.T) {
		got := run(t, []float32{10, -10}, []float32{1, 1}, 1, 1, 2, Gemma4ClipBounds{InMin: -1, InMax: 2, OutMin: -inf, OutMax: inf})
		assert.Equal(t, []float32{2 - 1}, got)
	})
	t.Run("clamps the output after the matmul", func(t *testing.T) {
		got := run(t, []float32{3, 3}, []float32{1, 1}, 1, 1, 2, Gemma4ClipBounds{InMin: -inf, InMax: inf, OutMin: -1, OutMax: 4})
		assert.Equal(t, []float32{4}, got)
	})
}

func TestGemma4VisionEncoder_encoderLayer(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	d := env.G.Driver
	_, xPos, yPos, _, _ := tinyGemma4Patches()
	np := len(xPos)

	in := detVals(np*enc.HiddenDim, 41)
	dIn := uploadF32(t, d, in)
	dX := uploadF32Int(t, d, xPos)
	dY := uploadF32Int(t, d, yPos)

	t.Run("residual block changes activations and stays finite", func(t *testing.T) {
		got := recOnce(t, env, enc, len(in), func(p *prog.Plan) backend.DevicePtr {
			return enc.recEncoderLayer(p, dIn, &enc.Weights.Layers[0], dX, dY, np)
		})
		requireFinite(t, got)
		assert.NotEqual(t, in, got)
	})
}

func TestGemma4VisionEncoder_spatialPool(t *testing.T) {
	env := newCPUEnv(t)
	enc := newTinyGemma4Encoder(t, env)
	defer enc.Close()
	d := env.G.Driver
	_, xPos, yPos, gh, gw := tinyGemma4Patches()
	h := enc.HiddenDim

	hidden := detVals(gh*gw*h, 51)
	dH := uploadF32(t, d, hidden)
	got := recOnce(t, env, enc, 4*h, func(p *prog.Plan) backend.DevicePtr { return enc.recSpatialPool(p, dH, xPos, yPos, gh, gw, 4) })
	for ry := 0; ry < 2; ry++ {
		for rx := 0; rx < 2; rx++ {
			for j := 0; j < h; j++ {
				var sum float32
				for dy := 0; dy < 2; dy++ {
					for dx := 0; dx < 2; dx++ {
						p := (ry*2+dy)*gw + rx*2 + dx
						sum += hidden[p*h+j]
					}
				}
				assert.InDelta(t, sum/4, got[(ry*2+rx)*h+j], 1e-5)
			}
		}
	}
}

// recOnce records fn on a plan over the encoder's engine, runs it once and returns the n floats of the buffer fn returns.
func recOnce(t *testing.T, env *cpuEnv, enc *Gemma4VisionEncoder, n int, fn func(p *prog.Plan) backend.DevicePtr) []float32 {
	t.Helper()
	p := prog.NewPlan(enc.Engine, backend.DriverContext{Driver: env.G.Driver, Stream: env.Stream})
	out := fn(p)
	res := p.Input(int64(n) * 4)
	p.Copy(out, res, int64(n)*4)
	c, err := p.Build()
	require.NoError(t, err)
	defer c.Release()
	require.NoError(t, c.Run())
	return downloadF32(t, env.G.Driver, c.Ptr(res), n)
}
