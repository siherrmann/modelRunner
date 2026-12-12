package diffusion

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestVAE(t *testing.T) *VAEDecoder2D {
	t.Helper()
	vae := NewVAEDecoder(newCPUBase(t))
	require.NotNil(t, vae)
	t.Cleanup(func() { _ = vae.Close() })
	return vae
}

func inUnit(vs []float32) bool {
	for _, v := range vs {
		if v < 0 || v > 1 {
			return false
		}
	}
	return true
}

func TestNewVAEDecoder(t *testing.T) {
	vae := newTestVAE(t)
	assert.NotNil(t, vae.Driver)
	assert.NotNil(t, vae.Engine)
	assert.NotNil(t, vae.Weights)
	assert.NotNil(t, vae.Spec)
	assert.NotNil(t, vae.dBias05, "the 0.5 output bias is uploaded on construction")
}

func TestNewVAEConvDecoder(t *testing.T) {
	t.Run("a CPU base wires the device handles", func(t *testing.T) {
		vae := NewVAEConvDecoder(newCPUBase(t), nil)
		defer vae.Close()
		assert.NotNil(t, vae.Driver)
		assert.NotNil(t, vae.BufferPool)
		assert.Nil(t, vae.GGUFReader)
	})

	t.Run("a reader is kept as the GGUF reader", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a": {1}})
		vae := NewVAEConvDecoder(newCPUBase(t), reader)
		defer vae.Close()
		assert.Same(t, reader, vae.GGUFReader)
		assert.NotNil(t, vae.Resolver)
	})

	t.Run("a nil base leaves the device handles empty", func(t *testing.T) {
		vae := NewVAEConvDecoder(nil, nil)
		require.NotNil(t, vae)
		assert.Nil(t, vae.Driver)
		assert.Nil(t, vae.dBias05)
	})
}

func TestNewVAEConvDecoderWithProvider(t *testing.T) {
	t.Run("a non-GGUF provider yields a resolver without a reader", func(t *testing.T) {
		prov := &mockTensorProvider{names: []string{"x"}, tensors: map[string][]float32{"x": {1}}}
		vae := NewVAEConvDecoderWithProvider(newCPUBase(t), prov)
		defer vae.Close()
		assert.NotNil(t, vae.Resolver)
		assert.Nil(t, vae.GGUFReader)
	})

	t.Run("a nil provider has no resolver", func(t *testing.T) {
		vae := NewVAEConvDecoderWithProvider(newCPUBase(t), nil)
		defer vae.Close()
		assert.Nil(t, vae.Resolver)
	})
}

func TestNewGPUVAEDecoder(t *testing.T) {
	vae := NewGPUVAEDecoder(newCPUBase(t), nil)
	require.NotNil(t, vae)
	defer vae.Close()
	assert.NotNil(t, vae.Driver)
	assert.NotNil(t, vae.Weights)
}

func TestVAEDecoder2D_gpuCtx(t *testing.T) {
	vae := newTestVAE(t)
	ctx := vae.gpuCtx()
	assert.Equal(t, vae.Driver, ctx.Driver)
	assert.Equal(t, vae.Weights, ctx.Weights)
	assert.Nil(t, ctx.BufferPool, "the decoder allocates straight from the driver")
}

func TestVAEDecoder2D_allocBuf(t *testing.T) {
	vae := newTestVAE(t)
	p, err := vae.allocBuf(128)
	require.NoError(t, err)
	require.NotNil(t, p)
	vae.freeBuf(p)
}

func TestVAEDecoder2D_freeBuf(t *testing.T) {
	vae := newTestVAE(t)
	p, err := vae.allocBuf(128)
	require.NoError(t, err)
	assert.NotPanics(t, func() { vae.freeBuf(p) })
}

func TestVAEDecoder2D_AllocBufForTest(t *testing.T) {
	vae := newTestVAE(t)
	p, err := vae.AllocBufForTest(256)
	require.NoError(t, err)
	require.NotNil(t, p)
	defer vae.FreeBufForTest(p)
	devWrite(t, vae.Driver, p, seq(64, 0, 1))
	assert.Equal(t, seq(64, 0, 1), devRead(t, vae.Driver, p, 64))
}

func TestVAEDecoder2D_FreeBufForTest(t *testing.T) {
	vae := newTestVAE(t)
	p, err := vae.AllocBufForTest(64)
	require.NoError(t, err)
	assert.NotPanics(t, func() { vae.FreeBufForTest(p) })
}

func TestVAEDecoder2D_initPreResolved(t *testing.T) {
	vae := newTestVAE(t)

	t.Run("four up stages are prepared and the result is cached", func(t *testing.T) {
		r := vae.initPreResolved()
		require.NotNil(t, r)
		assert.Len(t, r.UpResBlock0, 4)
		assert.Len(t, r.UpResBlock1, 4)
		assert.Len(t, r.UpResBlock2, 4)
		assert.Len(t, r.UpConvW, 4)
		assert.Equal(t, 512, r.MidResBlock1.InChannels)
		assert.Same(t, r, vae.initPreResolved())
	})

	t.Run("without weights nothing resolves", func(t *testing.T) {
		r := vae.initPreResolved()
		assert.Nil(t, r.ConvInW)
		assert.Nil(t, r.UpResBlock0[0].Weights.InConvWeight)
	})
}

func TestVAEDecoder2D_GetResolvedForTest(t *testing.T) {
	vae := newTestVAE(t)
	assert.Same(t, vae.initPreResolved(), vae.GetResolvedForTest())
}

func TestVAEDecoder2D_ensureBias05(t *testing.T) {
	t.Run("uploads three 0.5 values when missing", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.Driver.Free(vae.dBias05)
		vae.dBias05 = nil
		vae.ensureBias05()
		require.NotNil(t, vae.dBias05)
		assert.Equal(t, []float32{0.5, 0.5, 0.5}, devRead(t, vae.Driver, vae.dBias05, 3))
	})

	t.Run("an existing bias buffer is kept", func(t *testing.T) {
		vae := newTestVAE(t)
		before := vae.dBias05
		vae.ensureBias05()
		assert.Same(t, before, vae.dBias05)
	})

	t.Run("without a driver nothing happens", func(t *testing.T) {
		vae := &VAEDecoder2D{}
		assert.NotPanics(t, vae.ensureBias05)
		assert.Nil(t, vae.dBias05)
	})
}

func TestVAEDecoder2D_DecodeLatentsDev(t *testing.T) {
	vae := newTestVAE(t)

	t.Run("a nil latent tensor is rejected", func(t *testing.T) {
		_, err := vae.DecodeLatentsDev(context.Background(), nil, 8, 8)
		assert.Error(t, err)
	})

	t.Run("it returns the compiled decoder output", func(t *testing.T) {
		in, err := vae.AllocBufForTest(4 * 2 * 2 * 4)
		require.NoError(t, err)
		defer vae.FreeBufForTest(in)
		out, err := vae.DecodeLatentsDev(context.Background(), in, 2, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer vae.FreeBufForTest(out)
		assert.True(t, inUnit(devRead(t, vae.Driver, out, 3*16*16)))
	})
}

func TestVAEDecoder2D_Decode(t *testing.T) {
	vae := newTestVAE(t)

	t.Run("returns 3 x 8h x 8w values in [0,1]", func(t *testing.T) {
		res, err := vae.Decode(context.Background(), make([]float32, 4*8*8), 8, 8)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.Len(t, res, 3*64*64)
		assert.True(t, inUnit(res))
	})

	t.Run("a decoder without a device is rejected", func(t *testing.T) {
		_, err := NewVAEConvDecoder(nil, nil).Decode(context.Background(), nil, 8, 8)
		assert.ErrorContains(t, err, "requires")
	})

	t.Run("decoding is deterministic", func(t *testing.T) {
		lat := seq(4*2*2, -0.5, 0.1)
		a, err := vae.Decode(context.Background(), lat, 2, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := vae.Decode(context.Background(), lat, 2, 2)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})
}

func TestVAEDecoder2D_DecodeLatents(t *testing.T) {
	vae := newTestVAE(t)
	lat := seq(4*2*2, -0.5, 0.1)

	t.Run("equals Decode", func(t *testing.T) {
		a, err := vae.DecodeLatents(lat, 2, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		b, err := vae.Decode(context.Background(), lat, 2, 2)
		require.NoError(t, err)
		assert.Equal(t, b, a)
	})

	t.Run("a device-less decoder errors", func(t *testing.T) {
		_, err := NewVAEConvDecoder(nil, nil).DecodeLatents(lat, 2, 2)
		assert.Error(t, err)
	})
}

func TestVAEDecoder2D_DecodeLatent(t *testing.T) {
	vae := newTestVAE(t)

	t.Run("wraps the pixels into an 8x upscaled RGB tensor", func(t *testing.T) {
		img, err := vae.DecodeLatent(make([]float32, 4*8*8), 8, 8)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Height)
		assert.Equal(t, 64, img.Width)
		assert.Equal(t, 3, img.Channels)
		assert.Len(t, img.Data, 3*64*64)
	})

	t.Run("errors are propagated", func(t *testing.T) {
		img, err := NewVAEConvDecoder(nil, nil).DecodeLatent(nil, 8, 8)
		assert.Error(t, err)
		assert.Nil(t, img)
	})
}

func TestVAEDecoder2D_Close(t *testing.T) {
	t.Run("frees the bias buffer and is repeatable", func(t *testing.T) {
		vae := NewVAEDecoder(newCPUBase(t))
		require.NotNil(t, vae.dBias05)
		assert.NoError(t, vae.Close())
		assert.Nil(t, vae.dBias05)
		assert.NoError(t, vae.Close())
	})

	t.Run("frees the shift vector", func(t *testing.T) {
		vae := NewVAEDecoder(newCPUBase(t))
		vae.ShiftFactor = 0.25
		require.NoError(t, vae.ensureShift(&vaePreResolvedWeights{}, 4))
		require.NotNil(t, vae.dShift)
		assert.NoError(t, vae.Close())
		assert.Nil(t, vae.dShift)
	})

	t.Run("a bare decoder closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&VAEDecoder2D{}).Close())
	})
}

func TestVAEDecoder2D_ReleaseCompiled(t *testing.T) {
	t.Run("a decoder without compiled programs has nothing to release", func(t *testing.T) {
		vae := newTestVAE(t)
		assert.NotPanics(t, vae.ReleaseCompiled)
		assert.NotPanics(t, vae.ReleaseCompiled, "releasing twice is harmless")
	})

	t.Run("a bare decoder without a driver is harmless", func(t *testing.T) {
		assert.NotPanics(t, (&VAEDecoder2D{}).ReleaseCompiled)
	})
}
