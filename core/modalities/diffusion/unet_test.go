package diffusion

import (
	"io"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/model"
)

// captureStdout runs fn and returns what it printed to os.Stdout.
func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	old := os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stdout = w
	done := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		done <- string(b)
	}()
	func() {
		defer func() { os.Stdout = old }()
		fn()
	}()
	require.NoError(t, w.Close())
	return <-done
}

// tinyWM builds a WeightManager whose tensors have the given lengths.
func tinyWM(t *testing.T, lens map[string]int) *core.WeightManager {
	t.Helper()
	prov := &mockTensorProvider{tensors: map[string][]float32{}}
	for name, n := range lens {
		prov.names = append(prov.names, name)
		prov.tensors[name] = fill(n, 1)
	}
	wm := core.NewWeightManagerWithProvider(newCPUBase(t), prov, nil)
	t.Cleanup(wm.Free)
	return wm
}

func upload(t *testing.T, u *UNetDenoisingRunner, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := u.AllocBufForTest(int64(len(vals)) * 4)
	require.NoError(t, err)
	devWrite(t, u.Driver, p, vals)
	t.Cleanup(func() { u.FreeBufForTest(p) })
	return p
}

func Test_attnHeadDim(t *testing.T) {
	tests := []struct {
		name                         string
		innerDim, channels, numHeads int
		want                         int
	}{
		{"inner dim divisible by the heads", 320, 640, 8, 40},
		{"inner dim not divisible falls back to channels", 321, 640, 8, 80},
		{"unknown inner dim falls back to channels", 0, 640, 8, 80},
		{"non-positive heads are treated as one", 320, 640, 0, 320},
		{"negative heads are treated as one", 0, 640, -3, 640},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, attnHeadDim(tc.innerDim, tc.channels, tc.numHeads))
		})
	}
}

func Test_wmChannelsOf(t *testing.T) {
	t.Run("nil weight manager yields zero", func(t *testing.T) {
		assert.Equal(t, 0, wmChannelsOf(nil, "x"))
	})

	t.Run("an existing tensor yields its length", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"bias": 7})
		assert.Equal(t, 7, wmChannelsOf(wm, "bias"))
	})

	t.Run("a missing tensor yields zero", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"bias": 7})
		assert.Equal(t, 0, wmChannelsOf(wm, "absent"))
	})
}

func Test_discoverInputBlocks(t *testing.T) {
	t.Run("a nil weight manager yields the SD1.5 defaults", func(t *testing.T) {
		assert.Equal(t, defaultInputBlocks, discoverInputBlocks(nil))
	})

	t.Run("no conv_in bias yields the defaults", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"unrelated": 3})
		assert.Equal(t, defaultInputBlocks, discoverInputBlocks(wm))
	})

	t.Run("a conv_in without any block yields the defaults", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"input_blocks.0.0.bias": 4})
		assert.Equal(t, defaultInputBlocks, discoverInputBlocks(wm))
	})

	t.Run("resnet, downsample and transformer blocks are discovered from the weights", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{
			"input_blocks.0.0.bias":                4,
			"input_blocks.1.0.in_layers.0.weight":  4,
			"input_blocks.1.0.out_layers.0.weight": 8,
			"input_blocks.1.1.proj_in.weight":      8,
			"input_blocks.2.0.op.weight":           8,
			"input_blocks.2.0.op.bias":             8,
			"input_blocks.4.0.in_layers.0.weight":  8,
		})
		got := discoverInputBlocks(wm)
		require.Len(t, got, 3, "index 3 is absent and skipped")
		assert.Equal(t, 1, got[0].Index)
		assert.Equal(t, 4, got[0].InChannels)
		assert.Equal(t, 8, got[0].OutChannels)
		assert.True(t, got[0].HasTransformer)
		assert.False(t, got[0].IsDownsample)

		assert.Equal(t, 2, got[1].Index)
		assert.True(t, got[1].IsDownsample)
		assert.Equal(t, 8, got[1].InChannels)
		assert.Equal(t, 8, got[1].OutChannels)

		assert.Equal(t, 4, got[2].Index)
		assert.Equal(t, 8, got[2].InChannels)
		assert.Equal(t, 8, got[2].OutChannels, "a missing out_layers weight keeps the channel count")
		assert.False(t, got[2].HasTransformer)
	})

	t.Run("a downsample without bias keeps the incoming channel count", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{
			"input_blocks.0.0.bias":      6,
			"input_blocks.1.0.op.weight": 9,
		})
		got := discoverInputBlocks(wm)
		require.Len(t, got, 1)
		assert.True(t, got[0].IsDownsample)
		assert.Equal(t, 6, got[0].OutChannels)
	})
}

func Test_discoverOutputBlocks(t *testing.T) {
	t.Run("a nil weight manager yields the SD1.5 defaults", func(t *testing.T) {
		assert.Equal(t, defaultOutputBlocks, discoverOutputBlocks(nil, nil, true))
	})

	t.Run("no conv_in bias yields the defaults", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"x": 1})
		assert.Equal(t, defaultOutputBlocks, discoverOutputBlocks(wm, defaultInputBlocks, true))
	})

	t.Run("no output blocks yields the defaults", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{"input_blocks.0.0.bias": 4})
		assert.Equal(t, defaultOutputBlocks, discoverOutputBlocks(wm, nil, true))
	})

	t.Run("skip connections are popped in reverse order and channels tracked", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{
			"input_blocks.0.0.bias":                 4,
			"output_blocks.0.0.in_layers.0.weight":  1,
			"output_blocks.0.0.out_layers.0.weight": 8,
			"output_blocks.0.1.proj_in.weight":      8,
			"output_blocks.1.0.in_layers.0.weight":  1,
			"output_blocks.1.0.out_layers.0.weight": 4,
			"output_blocks.1.1.conv.weight":         4,
			"output_blocks.2.0.in_layers.0.weight":  1,
			"output_blocks.5.1.proj_in.weight":      4,
		})
		in := []unetInputBlockConfig{
			{Index: 1, InChannels: 4, OutChannels: 8},
			{Index: 2, InChannels: 8, OutChannels: 16},
		}
		got := discoverOutputBlocks(wm, in, true)
		require.Len(t, got, 4, "indices 3 and 4 hold nothing and are skipped")

		// pushed = [4, 8, 16]; the last (16) is popped first.
		assert.Equal(t, 0, got[0].Index)
		assert.Equal(t, 16, got[0].InChannels, "first input is the last stored channel count")
		assert.Equal(t, 16, got[0].SkipChannels)
		assert.Equal(t, 8, got[0].OutChannels)
		assert.True(t, got[0].HasResBlock)
		assert.True(t, got[0].HasTransformer)
		assert.Equal(t, "output_blocks.0.1", got[0].TransformerPrefix)

		assert.Equal(t, 8, got[1].InChannels)
		assert.Equal(t, 8, got[1].SkipChannels)
		assert.Equal(t, 4, got[1].OutChannels)
		assert.True(t, got[1].IsUpsample)
		assert.Equal(t, 1, got[1].UpsampleSubIndex)

		assert.Equal(t, 4, got[2].SkipChannels)
		assert.Equal(t, 4, got[2].OutChannels, "a missing out_layers weight keeps the channel count")

		assert.Equal(t, 5, got[3].Index)
		assert.False(t, got[3].HasResBlock)
		assert.True(t, got[3].HasTransformer)
		assert.Equal(t, 4, got[3].InChannels)
		assert.Equal(t, 4, got[3].OutChannels)
	})

	t.Run("a diffusers-style transformer is found through the up_blocks alias", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{
			"input_blocks.0.0.bias":                   4,
			"output_blocks.0.0.in_layers.0.weight":    1,
			"output_blocks.0.0.out_layers.0.weight":   8,
			"up_blocks.0.attentions.0.proj_in.weight": 8,
		})
		got := discoverOutputBlocks(wm, []unetInputBlockConfig{{Index: 1, InChannels: 4, OutChannels: 8}}, true)
		require.Len(t, got, 1)
		assert.True(t, got[0].HasTransformer)
		assert.Equal(t, "up_blocks.0.attentions.0", got[0].TransformerPrefix)
	})

	t.Run("more resnet blocks than stored skips stops the discovery", func(t *testing.T) {
		wm := tinyWM(t, map[string]int{
			"input_blocks.0.0.bias":                4,
			"output_blocks.0.0.in_layers.0.weight": 1,
			"output_blocks.1.0.in_layers.0.weight": 1,
			"output_blocks.2.0.in_layers.0.weight": 1,
		})
		got := discoverOutputBlocks(wm, nil, true)
		assert.Len(t, got, 1, "only the conv_in skip is available")
	})
}

func TestNewUNetDenoisingRunner(t *testing.T) {
	t.Run("a CPU base wires driver, engine, pool, stream and the SD1.5 spec", func(t *testing.T) {
		u := freshUNetRunner(t)
		assert.NotNil(t, u.Driver)
		assert.NotNil(t, u.Engine)
		assert.NotNil(t, u.BufferPool)
		assert.NotNil(t, u.Weights)
		assert.NotNil(t, u.Spec)
	})

	t.Run("a reader is kept", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a": {1}})
		u := NewUNetDenoisingRunner(newCPUBase(t), reader)
		defer u.Close()
		assert.Same(t, reader, u.GGUFReader)
		assert.NotNil(t, u.Resolver)
	})

	t.Run("a nil base leaves the device handles empty", func(t *testing.T) {
		u := NewUNetDenoisingRunner(nil, nil)
		require.NotNil(t, u)
		assert.Nil(t, u.Driver)
		assert.Nil(t, u.Stream)
	})
}

func TestNewUNetDenoisingRunnerWithProvider(t *testing.T) {
	t.Run("a non-GGUF provider yields a resolver without a reader", func(t *testing.T) {
		prov := &mockTensorProvider{names: []string{"x"}, tensors: map[string][]float32{"x": {1}}}
		u := NewUNetDenoisingRunnerWithProvider(newCPUBase(t), prov)
		defer u.Close()
		assert.NotNil(t, u.Resolver)
		assert.Nil(t, u.GGUFReader)
	})

	t.Run("a nil provider has no resolver", func(t *testing.T) {
		u := NewUNetDenoisingRunnerWithProvider(newCPUBase(t), nil)
		defer u.Close()
		assert.Nil(t, u.Resolver)
	})
}

func TestUNetDenoisingRunner_initPreResolved(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("without weights the default block tables are used and the result is cached", func(t *testing.T) {
		r := u.initPreResolved()
		require.NotNil(t, r)
		assert.Equal(t, defaultInputBlocks, r.InputBlocks)
		assert.Equal(t, defaultOutputBlocks, r.OutputBlocks)
		assert.Len(t, r.InputResBlocks, len(defaultInputBlocks))
		assert.Len(t, r.OutputResBlocks, len(defaultOutputBlocks))
		assert.Equal(t, 1280, r.MidResBlock0.EmbDim)
		assert.Equal(t, "middle_block.1", r.MidSTBlock1.Prefix)
		assert.Same(t, r, u.initPreResolved())
	})

	t.Run("transformer blocks carry the context width and a head dim", func(t *testing.T) {
		r := u.initPreResolved()
		for i, blk := range r.InputBlocks {
			if blk.HasTransformer {
				assert.Equal(t, 768, r.InputSTBlocks[i].ContextDim)
				assert.Positive(t, r.InputSTBlocks[i].HeadDim)
				assert.Equal(t, blk.OutChannels, r.InputSTBlocks[i].Channels)
			}
		}
	})

	t.Run("a spec without UNet info falls back to 8 heads", func(t *testing.T) {
		u2 := freshUNetRunner(t)
		u2.Spec = nil
		r := u2.initPreResolved()
		assert.Equal(t, 8, r.MidSTBlock1.NumHeads)
	})
}

func TestUNetDenoisingRunner_gpuCtx(t *testing.T) {
	u := freshUNetRunner(t)
	ctx := u.gpuCtx()
	assert.Equal(t, u.Driver, ctx.Driver)
	assert.Equal(t, u.Weights, ctx.Weights)
	assert.Nil(t, ctx.BufferPool)
}

func TestUNetDenoisingRunner_GPUContextForTest(t *testing.T) {
	u := freshUNetRunner(t)
	assert.Equal(t, u.gpuCtx(), u.GPUContextForTest())
}

func TestUNetDenoisingRunner_GetGPUContextForTest(t *testing.T) {
	u := freshUNetRunner(t)
	assert.Equal(t, u.gpuCtx(), u.GetGPUContextForTest())
}

func TestUNetDenoisingRunner_allocBuf(t *testing.T) {
	u := freshUNetRunner(t)
	p, err := u.allocBuf(256)
	require.NoError(t, err)
	require.NotNil(t, p)
	assert.GreaterOrEqual(t, p.Size(), int64(256))
	u.freeBuf(p)
}

func TestUNetDenoisingRunner_freeBuf(t *testing.T) {
	u := freshUNetRunner(t)
	p, err := u.allocBuf(64)
	require.NoError(t, err)
	assert.NotPanics(t, func() { u.freeBuf(p) })
}

func TestUNetDenoisingRunner_AllocBufForTest(t *testing.T) {
	u := freshUNetRunner(t)
	p, err := u.AllocBufForTest(128)
	require.NoError(t, err)
	require.NotNil(t, p)
	defer u.FreeBufForTest(p)
	devWrite(t, u.Driver, p, seq(32, 1, 1))
	assert.Equal(t, seq(32, 1, 1), devRead(t, u.Driver, p, 32))
}

func TestUNetDenoisingRunner_FreeBufForTest(t *testing.T) {
	u := freshUNetRunner(t)
	p, err := u.AllocBufForTest(64)
	require.NoError(t, err)
	assert.NotPanics(t, func() { u.FreeBufForTest(p) })
}

func TestDefaultInputBlocksForTest(t *testing.T) {
	blocks := DefaultInputBlocksForTest()
	require.Len(t, blocks, 11)
	assert.Equal(t, defaultInputBlocks, blocks)
	for i, b := range blocks {
		assert.Equal(t, i+1, b.Index)
	}
	assert.True(t, blocks[2].IsDownsample)
	assert.False(t, blocks[9].HasTransformer, "the 1280-channel tail blocks have no attention")
}

func TestDefaultOutputBlocksForTest(t *testing.T) {
	blocks := DefaultOutputBlocksForTest()
	require.Len(t, blocks, 12)
	assert.Equal(t, defaultOutputBlocks, blocks)
	for i, b := range blocks {
		assert.Equal(t, i, b.Index)
		assert.True(t, b.HasResBlock)
		assert.Equal(t, 11-i, b.SkipIndex, "skips are consumed in reverse order")
		if b.IsUpsample && b.HasTransformer {
			assert.Equal(t, 2, b.UpsampleSubIndex)
		}
		if b.IsUpsample && !b.HasTransformer {
			assert.Equal(t, 1, b.UpsampleSubIndex)
		}
	}
}

func TestUNetDenoisingRunner_GetResolvedForTest(t *testing.T) {
	u := freshUNetRunner(t)
	assert.Same(t, u.initPreResolved(), u.GetResolvedForTest())
}

func TestUNetDenoisingRunner_GetPreResolvedForTest(t *testing.T) {
	u := freshUNetRunner(t)
	assert.Same(t, u.initPreResolved(), u.GetPreResolvedForTest())
}

func TestUNetDenoisingRunner_PredictNoiseDevFloat(t *testing.T) {
	u := freshUNetRunner(t)
	h, w := 8, 8
	n := 4 * h * w

	t.Run("nil latents or an uninitialised runner are rejected", func(t *testing.T) {
		_, err := u.PredictNoiseDevFloat(nil, 500.0, nil, nil, 4, h, w)
		assert.ErrorContains(t, err, "not initialised")

		_, err = NewUNetDenoisingRunner(nil, nil).PredictNoiseDevFloat(nil, 1, nil, nil, 4, h, w)
		assert.Error(t, err)
	})

	t.Run("a tiny latent produces a same-sized finite prediction", func(t *testing.T) {
		dLatents := upload(t, u, seq(n, -1, 0.02))
		dText := upload(t, u, fill(77*768, 0.01))
		dOut, err := u.PredictNoiseDevFloat(dLatents, 500.0, dText, nil, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, dOut)
		defer u.FreeBufForTest(dOut)
		assert.Equal(t, int64(n*4), dOut.Size())
		assert.True(t, allFinite(devRead(t, u.Driver, dOut, n)))
	})

	t.Run("fractional timesteps are accepted", func(t *testing.T) {
		dLatents := upload(t, u, fill(n, 0.1))
		dText := upload(t, u, fill(77*768, 0.01))
		dOut, err := u.PredictNoiseDevFloat(dLatents, 499.5, dText, nil, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		u.FreeBufForTest(dOut)
	})
}

func TestUNetDenoisingRunner_PredictNoiseDev(t *testing.T) {
	u := freshUNetRunner(t)
	h, w := 8, 8
	n := 4 * h * w
	dLatents := upload(t, u, seq(n, -1, 0.02))
	dText := upload(t, u, fill(77*768, 0.01))

	t.Run("an integer timestep equals the float form", func(t *testing.T) {
		a, err := u.PredictNoiseDev(dLatents, 500, dText, nil, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(a)
		b, err := u.PredictNoiseDevFloat(dLatents, 500.0, dText, nil, 4, h, w)
		require.NoError(t, err)
		defer u.FreeBufForTest(b)
		assert.Equal(t, devRead(t, u.Driver, b, n), devRead(t, u.Driver, a, n))
	})

	t.Run("nil latents are rejected", func(t *testing.T) {
		_, err := u.PredictNoiseDev(nil, 1, nil, nil, 4, h, w)
		assert.Error(t, err)
	})
}

func TestUNetDenoisingRunner_PredictNoise(t *testing.T) {
	u := freshUNetRunner(t)
	h, w := 8, 8
	n := 4 * h * w

	t.Run("returns a prediction of the latent size without error", func(t *testing.T) {
		out, err := u.PredictNoise(seq(n, 0, 0.01), 500, fill(77*768, 0.01), 4, h, w)
		require.NoError(t, err)
		assert.Len(t, out, n)
		assert.True(t, allFinite(out))
	})

	t.Run("a runner without a device returns zeros", func(t *testing.T) {
		out, err := NewUNetDenoisingRunner(nil, nil).PredictNoise(make([]float32, n), 1, nil, 4, h, w)
		require.NoError(t, err)
		assert.Equal(t, make([]float32, n), out)
	})
}

func TestUNetDenoisingRunner_PredictNoiseWithTimeEmb(t *testing.T) {
	u := freshUNetRunner(t)
	h, w := 8, 8
	n := 4 * h * w

	t.Run("matches the device prediction", func(t *testing.T) {
		latents := seq(n, -1, 0.02)
		text := fill(77*768, 0.01)
		got := u.PredictNoiseWithTimeEmb(latents, 500, text, nil, 4, h, w)
		require.Len(t, got, n)

		dOut, err := u.PredictNoiseDev(upload(t, u, latents), 500, upload(t, u, text), nil, 4, h, w)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(dOut)
		assert.Equal(t, devRead(t, u.Driver, dOut, n), got)
	})

	t.Run("a custom 320-wide time embedding selects its own region", func(t *testing.T) {
		out := u.PredictNoiseWithTimeEmb(fill(n, 0.1), 0, fill(77*768, 0.01), fill(320, 0.1), 4, h, w)
		assert.Len(t, out, n)
		assert.True(t, allFinite(out))
	})

	t.Run("missing text embeddings are tolerated", func(t *testing.T) {
		out := u.PredictNoiseWithTimeEmb(fill(n, 0.1), 10, nil, nil, 4, h, w)
		assert.Len(t, out, n)
	})

	t.Run("a runner without a device returns zeros", func(t *testing.T) {
		out := NewUNetDenoisingRunner(nil, nil).PredictNoiseWithTimeEmb(fill(n, 1), 1, nil, nil, 4, h, w)
		assert.Equal(t, make([]float32, n), out)
	})
}

func TestUNetDenoisingRunner_ApplyCFG(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("computes uncond + scale * (cond - uncond)", func(t *testing.T) {
		cond := upload(t, u, []float32{3, 5, 7, 9})
		uncond := upload(t, u, []float32{1, 1, 1, 1})
		out, err := u.ApplyCFG(cond, uncond, 4, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(out)
		assert.InDeltaSlice(t, []float32{5, 9, 13, 17}, devRead(t, u.Driver, out, 4), 1e-4)
	})

	t.Run("scale 1 returns the conditional prediction", func(t *testing.T) {
		cond := upload(t, u, []float32{3, 5, 7, 9})
		uncond := upload(t, u, []float32{1, 2, 3, 4})
		out, err := u.ApplyCFG(cond, uncond, 4, 1)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(out)
		assert.InDeltaSlice(t, []float32{3, 5, 7, 9}, devRead(t, u.Driver, out, 4), 1e-4)
	})

	t.Run("nil operands are rejected", func(t *testing.T) {
		_, err := u.ApplyCFG(nil, nil, 4, 2)
		assert.Error(t, err)
	})

	t.Run("the internal form with a zero rescale factor is plain guidance", func(t *testing.T) {
		cond := upload(t, u, []float32{2, 2, 2, 2})
		uncond := upload(t, u, []float32{1, 1, 1, 1})
		out, err := u.applyCFG(cond, uncond, 4, 3, 0)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(out)
		assert.InDeltaSlice(t, []float32{4, 4, 4, 4}, devRead(t, u.Driver, out, 4), 1e-4)
	})

	t.Run("a runner without a driver or module reports an error from the internal form", func(t *testing.T) {
		bare := NewUNetDenoisingRunner(nil, nil)
		_, err := bare.applyCFG(nil, nil, 4, 1, 0)
		assert.Error(t, err)
	})

	t.Run("nil operands are rejected without leaking the output buffer", func(t *testing.T) {
		_, err := u.applyCFG(nil, nil, 4, 1, 0)
		assert.Error(t, err)
	})
}

func TestUNetDenoisingRunner_ApplyCFGGuidanceRescaled(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("a zero factor equals plain CFG", func(t *testing.T) {
		cond := upload(t, u, []float32{1, 2, 3, 4})
		uncond := upload(t, u, []float32{4, 3, 2, 1})
		plain, err := u.ApplyCFG(cond, uncond, 4, 5)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(plain)
		resc, err := u.ApplyCFGGuidanceRescaled(cond, uncond, 4, 5, 0)
		require.NoError(t, err)
		defer u.FreeBufForTest(resc)
		assert.Equal(t, devRead(t, u.Driver, plain, 4), devRead(t, u.Driver, resc, 4))
	})

	t.Run("rescaling pulls the spread toward the conditional branch", func(t *testing.T) {
		cond := upload(t, u, []float32{1, 2, 3, 4})
		uncond := upload(t, u, []float32{4, 3, 2, 1})
		plain, err := u.ApplyCFG(cond, uncond, 4, 7.5)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer u.FreeBufForTest(plain)
		resc, err := u.ApplyCFGGuidanceRescaled(cond, uncond, 4, 7.5, 0.7)
		require.NoError(t, err)
		defer u.FreeBufForTest(resc)
		a, b := devRead(t, u.Driver, plain, 4), devRead(t, u.Driver, resc, 4)
		assert.True(t, allFinite(b))
		assert.NotEqual(t, a, b)
	})
}

func TestUNetDenoisingRunner_ApplyCFGGuidance(t *testing.T) {
	u := &UNetDenoisingRunner{}

	t.Run("applies the guidance formula element-wise", func(t *testing.T) {
		got := u.ApplyCFGGuidance([]float32{3, 5}, []float32{1, 1}, 2)
		assert.Equal(t, []float32{5, 9}, got)
	})

	t.Run("scale 0 returns the unconditional and scale 1 the conditional", func(t *testing.T) {
		cond, uncond := []float32{3, 5}, []float32{1, 2}
		assert.Equal(t, uncond, u.ApplyCFGGuidance(cond, uncond, 0))
		assert.Equal(t, cond, u.ApplyCFGGuidance(cond, uncond, 1))
	})

	t.Run("empty input gives empty output", func(t *testing.T) {
		assert.Empty(t, u.ApplyCFGGuidance(nil, nil, 7.5))
	})

	t.Run("inputs are not modified", func(t *testing.T) {
		cond, uncond := []float32{3}, []float32{1}
		u.ApplyCFGGuidance(cond, uncond, 4)
		assert.Equal(t, []float32{3}, cond)
		assert.Equal(t, []float32{1}, uncond)
	})
}

func TestUNetDenoisingRunner_ApplyCFGGuidanceDev(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("writes the guided result into the output buffer", func(t *testing.T) {
		cond := upload(t, u, []float32{2, 4, 6, 8})
		uncond := upload(t, u, []float32{1, 1, 1, 1})
		out := upload(t, u, make([]float32, 4))
		err := u.ApplyCFGGuidanceDev(cond, uncond, out, 4, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{3, 7, 11, 15}, devRead(t, u.Driver, out, 4), 1e-4)
	})

	t.Run("nil operands are rejected", func(t *testing.T) {
		assert.Error(t, u.ApplyCFGGuidanceDev(nil, nil, nil, 4, 2))
	})
}

func TestUNetDenoisingRunner_computeTimeEmbeddingFloat(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("without time-embedding weights it is the 1280-wide sinusoid", func(t *testing.T) {
		d := u.computeTimeEmbeddingFloat(u.gpuCtx(), 0)
		require.NotNil(t, d)
		defer u.FreeBufForTest(d)
		got := devRead(t, u.Driver, d, 1280)
		assert.Equal(t, fill(640, 1), got[:640], "cos(0)")
		assert.Equal(t, fill(640, 0), got[640:], "sin(0)")
	})

	t.Run("a non-zero timestep rotates the lowest frequency by t radians", func(t *testing.T) {
		d := u.computeTimeEmbeddingFloat(u.gpuCtx(), 1.0)
		require.NotNil(t, d)
		defer u.FreeBufForTest(d)
		got := devRead(t, u.Driver, d, 1280)
		assert.InDelta(t, 0.5403023, got[0], 1e-5)
		assert.InDelta(t, 0.8414710, got[640], 1e-5)
	})
}

func TestUNetDenoisingRunner_ComputeTimeEmbeddingFloatForTest(t *testing.T) {
	u := freshUNetRunner(t)
	d := u.ComputeTimeEmbeddingFloatForTest(u.gpuCtx(), 0)
	require.NotNil(t, d)
	defer u.FreeBufForTest(d)
	assert.Equal(t, int64(1280*4), d.Size())
}

func TestUNetDenoisingRunner_GetTimeEmbeddingForTest(t *testing.T) {
	u := freshUNetRunner(t)
	want := u.computeTimeEmbeddingFloat(u.gpuCtx(), 500)
	got := u.GetTimeEmbeddingForTest(u.gpuCtx(), 500)
	require.NotNil(t, want)
	require.NotNil(t, got)
	defer u.FreeBufForTest(want)
	defer u.FreeBufForTest(got)
	assert.Equal(t, devRead(t, u.Driver, want, 1280), devRead(t, u.Driver, got, 1280))
}

func TestUNetDenoisingRunner_Close(t *testing.T) {
	t.Run("releases the caches and weights and is repeatable", func(t *testing.T) {
		u := NewUNetDenoisingRunner(newCPUBase(t), nil)
		dLatents := upload(t, u, fill(4*8*8, 0.1))
		dText := upload(t, u, fill(77*768, 0.01))
		d, err := u.PredictNoiseDev(dLatents, 1, dText, nil, 4, 8, 8)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		u.FreeBufForTest(d)
		require.NotEmpty(t, u.graphCache.entries)

		assert.NoError(t, u.Close())
		assert.Empty(t, u.graphCache.entries)
		assert.Nil(t, u.tembGraph)
		assert.NoError(t, u.Close())
	})

	t.Run("a bare runner closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&UNetDenoisingRunner{}).Close())
	})
}

func TestUNetDenoisingRunner_SetControl(t *testing.T) {
	u := freshUNetRunner(t)
	cn := fakeResolvedControlNet(t, u)
	hint := upload(t, u, fill(3*64*64, 0.5))

	t.Run("an active configuration is remembered", func(t *testing.T) {
		u.SetControl(cn, 0.75, hint, 64, 64)
		c, scale, dHint, h, w := u.controlState()
		assert.Same(t, cn, c)
		assert.Equal(t, float32(0.75), scale)
		assert.Equal(t, hint, dHint)
		assert.Equal(t, [2]int{64, 64}, [2]int{h, w})
	})

	t.Run("a nil ControlNet, scale 0 or a missing image turn it off", func(t *testing.T) {
		for name, set := range map[string]func(){
			"nil controlnet": func() { u.SetControl(nil, 1, hint, 64, 64) },
			"scale zero":     func() { u.SetControl(cn, 0, hint, 64, 64) },
			"no image":       func() { u.SetControl(cn, 1, nil, 64, 64) },
		} {
			u.SetControl(cn, 1, hint, 64, 64)
			set()
			c, scale, dHint, h, w := u.controlState()
			assert.Nil(t, c, name)
			assert.Zero(t, scale, name)
			assert.Nil(t, dHint, name)
			assert.Zero(t, h+w, name)
		}
	})

	t.Run("switching the ControlNet or scale releases the stale compiled programs", func(t *testing.T) {
		keyPlain := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
		keyCtrl := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV, ctrl: cn, ctrlScale: 1, hintH: 64, hintW: 64}
		u.graphCache.entries = map[unetGraphKey]*compiledUNetGraph{}
		for _, k := range []unetGraphKey{keyPlain, keyCtrl} {
			e, err := u.buildCompiledUNet(k)
			require.NoError(t, err)
			u.graphCache.entries[k] = e
		}
		u.SetControl(cn, 0.5, hint, 64, 64)
		_, hasPlain := u.graphCache.entries[keyPlain]
		_, hasCtrl := u.graphCache.entries[keyCtrl]
		assert.True(t, hasPlain)
		assert.False(t, hasCtrl, "the scale-1 program is stale at scale 0.5")
		u.SetControl(nil, 0, nil, 0, 0)
	})

	t.Run("a runner without a driver just records the state", func(t *testing.T) {
		bare := &UNetDenoisingRunner{}
		bare.SetControl(cn, 1, hint, 8, 8)
		c, _, _, _, _ := bare.controlState()
		assert.Same(t, cn, c)
	})
}

func TestUNetDenoisingRunner_controlState(t *testing.T) {
	u := freshUNetRunner(t)

	t.Run("off by default", func(t *testing.T) {
		c, scale, hint, h, w := u.controlState()
		assert.Nil(t, c)
		assert.Zero(t, scale)
		assert.Nil(t, hint)
		assert.Zero(t, h+w)
	})

	t.Run("reports what SetControl stored", func(t *testing.T) {
		cn := fakeResolvedControlNet(t, u)
		hint := upload(t, u, fill(3*16*16, 0.1))
		u.SetControl(cn, 2, hint, 16, 16)
		c, scale, dHint, h, w := u.controlState()
		assert.Same(t, cn, c)
		assert.Equal(t, float32(2), scale)
		assert.Equal(t, hint, dHint)
		assert.Equal(t, [2]int{16, 16}, [2]int{h, w})
	})
}

func TestUNetDenoisingRunner_ReleaseCompiled(t *testing.T) {
	t.Run("a runner without a driver does nothing", func(t *testing.T) {
		assert.NotPanics(t, func() { (&UNetDenoisingRunner{}).ReleaseCompiled() })
	})

	t.Run("compiled programs and the time-embedding region are dropped", func(t *testing.T) {
		u := freshUNetRunner(t)
		key := unetGraphKey{latentChannels: 4, h: 8, w: 8, seqLenKV: UNET_GRAPH_SEQ_LEN_KV}
		e, err := u.buildCompiledUNet(key)
		require.NoError(t, err)
		u.graphCache.entries = map[unetGraphKey]*compiledUNetGraph{key: e}
		u.ReleaseCompiled()
		assert.Empty(t, u.graphCache.entries)
		assert.Nil(t, u.tembGraph)
	})
}

func TestUNetDenoisingRunner_contextDim(t *testing.T) {
	u := &UNetDenoisingRunner{}
	assert.Equal(t, 768, u.contextDim(), "the SD 1.5 default")
	u.Config.ContextDim = 2048
	assert.Equal(t, 2048, u.contextDim())
}

func TestUNetDenoisingRunner_headsFor(t *testing.T) {
	t.Run("SD 1.5: a fixed head count of 8", func(t *testing.T) {
		u := &UNetDenoisingRunner{}
		n, d := u.headsFor(640, 640)
		assert.Equal(t, 8, n)
		assert.Equal(t, 80, d)
	})
	t.Run("the head count comes from the spec when it has one", func(t *testing.T) {
		u := &UNetDenoisingRunner{Spec: model.PresetSD15()}
		u.Spec.UNet.NumHeads = 5
		n, d := u.headsFor(320, 320)
		assert.Equal(t, 5, n)
		assert.Equal(t, 64, d)
	})
	t.Run("SDXL: a fixed head width of 64 gives 5, 10 and 20 heads", func(t *testing.T) {
		u := &UNetDenoisingRunner{Config: UNetConfig{HeadDim: 64}}
		for ch, want := range map[int]int{320: 5, 640: 10, 1280: 20} {
			n, d := u.headsFor(ch, ch)
			assert.Equal(t, want, n, "channels %d", ch)
			assert.Equal(t, 64, d)
		}
	})
	t.Run("an unknown inner width falls back to the channel count", func(t *testing.T) {
		u := &UNetDenoisingRunner{Config: UNetConfig{HeadDim: 64}}
		n, _ := u.headsFor(0, 1280)
		assert.Equal(t, 20, n)
	})
}
