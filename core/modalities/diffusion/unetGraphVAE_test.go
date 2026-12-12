package diffusion

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestVAEDecoder2D_buildCompiledVAE(t *testing.T) {
	key := vaeGraphKey{4, 2, 2}

	t.Run("sizes the region from the latent resolution", func(t *testing.T) {
		vae := newTestVAE(t)
		entry, err := vae.buildCompiledVAE(key)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, entry)
		defer entry.g.ReleasePools(vae.Driver)
		assert.Equal(t, 4*2*2, entry.inFloats)
		assert.Equal(t, 3*16*16, entry.outFloats)
		assert.NotEqual(t, entry.in, entry.out)
	})

	t.Run("a missing scale factor defaults to the SD value and ensures the bias", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.Driver.Free(vae.dBias05)
		vae.dBias05 = nil
		vae.ScaleFactor = 0
		entry, err := vae.buildCompiledVAE(key)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer entry.g.ReleasePools(vae.Driver)
		assert.NotNil(t, vae.dBias05)
	})

	t.Run("a missing math engine cannot host the graph", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.Engine = nil
		_, err := vae.buildCompiledVAE(key)
		assert.ErrorContains(t, err, "Module()")
	})
}

func TestVAEDecoder2D_DecodeLatentsDevICB(t *testing.T) {
	t.Run("an uninitialised decoder or nil latents are rejected", func(t *testing.T) {
		_, err := NewVAEConvDecoder(nil, nil).DecodeLatentsDevICB(context.Background(), nil, 2, 2)
		assert.ErrorContains(t, err, "not initialised")

		vae := newTestVAE(t)
		_, err = vae.DecodeLatentsDevICB(context.Background(), nil, 2, 2)
		assert.ErrorContains(t, err, "not initialised")
	})

	t.Run("the compiled region is cached per latent resolution", func(t *testing.T) {
		vae := newTestVAE(t)
		in, err := vae.AllocBufForTest(4 * 4 * 4)
		require.NoError(t, err)
		defer vae.FreeBufForTest(in)
		devWrite(t, vae.Driver, in, fill(16, 0.1))

		out, err := vae.DecodeLatentsDevICB(context.Background(), in, 2, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		vae.FreeBufForTest(out)
		assert.Len(t, vae.graphCache.entries, 1)

		out, err = vae.DecodeLatentsDevICB(context.Background(), in, 2, 2)
		require.NoError(t, err)
		vae.FreeBufForTest(out)
		assert.Len(t, vae.graphCache.entries, 1, "same resolution reuses the entry")

		in2, err := vae.AllocBufForTest(4 * 16 * 4)
		require.NoError(t, err)
		defer vae.FreeBufForTest(in2)
		out, err = vae.DecodeLatentsDevICB(context.Background(), in2, 4, 4)
		require.NoError(t, err)
		vae.FreeBufForTest(out)
		assert.Len(t, vae.graphCache.entries, 2, "a new resolution compiles a new entry")
	})

	t.Run("the output is a clamped RGB buffer that does not alias the region", func(t *testing.T) {
		vae := newTestVAE(t)
		in, err := vae.AllocBufForTest(4 * 4 * 4)
		require.NoError(t, err)
		defer vae.FreeBufForTest(in)
		devWrite(t, vae.Driver, in, seq(16, -2, 0.3))

		a, err := vae.DecodeLatentsDevICB(context.Background(), in, 2, 2)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		defer vae.FreeBufForTest(a)
		b, err := vae.DecodeLatentsDevICB(context.Background(), in, 2, 2)
		require.NoError(t, err)
		defer vae.FreeBufForTest(b)
		assert.NotSame(t, a, b)
		got := devRead(t, vae.Driver, a, 3*16*16)
		assert.True(t, inUnit(got))
		assert.Equal(t, got, devRead(t, vae.Driver, b, 3*16*16))
	})

	t.Run("a decoder without a math engine is rejected before anything is compiled", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.Engine = nil
		in, err := vae.AllocBufForTest(4 * 4 * 4)
		require.NoError(t, err)
		defer vae.FreeBufForTest(in)
		_, err = vae.DecodeLatentsDevICB(context.Background(), in, 2, 2)
		assert.Error(t, err)
		assert.Empty(t, vae.graphCache.entries)
	})

}

func Test_vaeGraphCache_release(t *testing.T) {
	t.Run("an empty cache releases as a no-op", func(t *testing.T) {
		vae := newTestVAE(t)
		assert.NotPanics(t, func() { vae.graphCache.release(vae.Driver) })
		assert.Empty(t, vae.graphCache.entries)
	})

	t.Run("populated entries are dropped", func(t *testing.T) {
		vae := newTestVAE(t)
		entry, err := vae.buildCompiledVAE(vaeGraphKey{4, 2, 2})
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		vae.graphCache.entries = map[vaeGraphKey]*compiledVAEGraph{{4, 2, 2}: entry}
		vae.graphCache.release(vae.Driver)
		assert.Empty(t, vae.graphCache.entries)
	})
}

func TestVAEDecoder2D_latentChannels(t *testing.T) {
	vae := newTestVAE(t)
	assert.Equal(t, 4, vae.latentChannels(), "SD and SDXL latents are 4 channels wide")
	vae.LatentChannels = 16
	assert.Equal(t, 16, vae.latentChannels(), "the FLUX VAE has 16")
	vae.LatentChannels = -3
	assert.Equal(t, 4, vae.latentChannels(), "a nonsensical width falls back to the default")
}

func TestVAEDecoder2D_ensureShift(t *testing.T) {
	t.Run("a decoder without a shift factor hands none to the graph", func(t *testing.T) {
		vae := newTestVAE(t)
		r := &vaePreResolvedWeights{LatentShift: vae.dBias05}
		require.NoError(t, vae.ensureShift(r, 16))
		assert.Nil(t, r.LatentShift)
		assert.Nil(t, vae.dShift)
	})

	t.Run("the shift factor is uploaded once per channel", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.ShiftFactor = 0.1159
		r := &vaePreResolvedWeights{}
		require.NoError(t, vae.ensureShift(r, 16))
		require.NotNil(t, r.LatentShift)
		assert.Same(t, vae.dShift, r.LatentShift)
		assert.EqualValues(t, 16*4, r.LatentShift.Size())
		got := devRead(t, vae.Driver, r.LatentShift, 16)
		for i, v := range got {
			assert.Equal(t, float32(0.1159), v, "channel %d", i)
		}

		first := vae.dShift
		require.NoError(t, vae.ensureShift(r, 16))
		assert.Equal(t, first, vae.dShift, "the same width keeps the buffer")
	})

	t.Run("a different latent width replaces the buffer", func(t *testing.T) {
		vae := newTestVAE(t)
		vae.ShiftFactor = 0.5
		r := &vaePreResolvedWeights{}
		require.NoError(t, vae.ensureShift(r, 4))
		require.NoError(t, vae.ensureShift(r, 8))
		assert.EqualValues(t, 8*4, vae.dShift.Size())
		assert.Same(t, vae.dShift, r.LatentShift)
	})
}
