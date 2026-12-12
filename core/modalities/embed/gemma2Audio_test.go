package embed

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// audioHarness opens the synthetic checkpoint's audio tower on the CPU platform.
type audioHarness struct {
	g  *gpuer.Gpuer
	ck *gemma2Checkpoint
	st backend.Stream
	a  *gemma2Audio
}

func newAudioHarness(t *testing.T, o synthOpts) *audioHarness {
	t.Helper()
	o.Audio = true
	ck, err := openGemma2Checkpoint(synthGemma2Dir(t, o))
	require.NoError(t, err)
	t.Cleanup(func() { _ = ck.Close() })
	g := newCPUGpuer(t)
	st, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.DestroyStream(st) })
	a, err := newGemma2Audio(ck, g.Driver, g.Engine, st)
	require.NoError(t, err)
	t.Cleanup(a.Close)
	return &audioHarness{g: g, ck: ck, st: st, a: a}
}

// encode runs the tower and downloads the [tokens, textDim] soft tokens.
func (h *audioHarness) encode(t *testing.T, pcm []float32, sr int) ([]float32, int) {
	t.Helper()
	d, n, err := h.a.Encode(pcm, sr)
	require.NoError(t, err)
	require.NotNil(t, d)
	out := downloadDevice(t, h.g, d, n*synthHidden)
	require.NoError(t, h.g.Driver.Free(d))
	return out, n
}

func TestNewGemma2Audio(t *testing.T) {
	t.Run("builds the tower from a synthetic checkpoint", func(t *testing.T) {
		h := newAudioHarness(t, synthOpts{})
		require.NotNil(t, h.a.enc)
		assert.Equal(t, synthHidden, h.a.enc.LLMHiddenDim())
	})

	t.Run("clipped linears are accepted", func(t *testing.T) {
		h := newAudioHarness(t, synthOpts{Clipped: true})
		assert.NotNil(t, h.a.enc)
	})

	t.Run("omitted rms_norm_eps still builds", func(t *testing.T) {
		h := newAudioHarness(t, synthOpts{Config: func(cfg map[string]any) {
			delete(cfg["audio_config"].(map[string]any), "rms_norm_eps")
		}})
		assert.NotNil(t, h.a.enc)
	})

	open := func(t *testing.T, o synthOpts) (*gemma2Checkpoint, *gpuer.Gpuer) {
		t.Helper()
		o.Audio = true
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, o))
		require.NoError(t, err)
		t.Cleanup(func() { _ = ck.Close() })
		return ck, newCPUGpuer(t)
	}

	t.Run("nil checkpoint errors", func(t *testing.T) {
		g := newCPUGpuer(t)
		_, err := newGemma2Audio(nil, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "no audio_config")
	})

	t.Run("checkpoint without audio config errors", func(t *testing.T) {
		ck, err := openGemma2Checkpoint(synthGemma2Dir(t, synthOpts{}))
		require.NoError(t, err)
		defer ck.Close()
		g := newCPUGpuer(t)
		_, err = newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "no audio_config")
	})

	t.Run("wrong number of subsampling channels errors", func(t *testing.T) {
		ck, g := open(t, synthOpts{Config: func(cfg map[string]any) {
			cfg["audio_config"].(map[string]any)["subsampling_conv_channels"] = []int{2}
		}})
		_, err := newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "subsampling channels")
	})

	t.Run("nonzero right attention context is unsupported", func(t *testing.T) {
		ck, g := open(t, synthOpts{Config: func(cfg map[string]any) {
			cfg["audio_config"].(map[string]any)["attention_context_right"] = 4
		}})
		_, err := newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "attention_context_right")
	})

	t.Run("missing weight errors", func(t *testing.T) {
		ck, g := open(t, synthOpts{Drop: []string{"audio_tower.output_proj.weight"}})
		_, err := newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "output_proj.weight")
	})

	t.Run("per_dim_scale of the wrong length errors", func(t *testing.T) {
		ck, g := open(t, synthOpts{Config: func(cfg map[string]any) {
			// head_dim becomes 8/1 = 8 but the tensor holds 4 values
			cfg["audio_config"].(map[string]any)["num_attention_heads"] = 1
		}})
		_, err := newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.ErrorContains(t, err, "per_dim_scale")
	})

	t.Run("zero attention heads is rejected with an error", func(t *testing.T) {
		ck, g := open(t, synthOpts{Config: func(cfg map[string]any) {
			cfg["audio_config"].(map[string]any)["num_attention_heads"] = 0
		}})
		_, err := newGemma2Audio(ck, g.Driver, g.Engine, nil)
		assert.Error(t, err)
	})
}

func TestGemma2Audio_Close(t *testing.T) {
	t.Run("nil tower is a no-op", func(t *testing.T) {
		var a *gemma2Audio
		assert.NotPanics(t, a.Close)
	})

	t.Run("closes a real tower", func(t *testing.T) {
		h := newAudioHarness(t, synthOpts{})
		assert.NotPanics(t, h.a.Close)
	})
}

func TestGemma2Audio_NumSoftTokens(t *testing.T) {
	h := newAudioHarness(t, synthOpts{})
	tests := []struct {
		name       string
		samples    int
		sampleRate int
		want       int
	}{
		{"empty clip", 0, 16000, 0},
		{"half a second", 8000, 16000, 13},
		{"one second", 16000, 16000, 25},
		{"8 kHz clip is scaled to 16 kHz", 4000, 8000, 13},
		{"clips over 30 s are capped", 600000, 16000, 750},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, h.a.NumSoftTokens(tc.samples, tc.sampleRate))
		})
	}

	t.Run("matches the HF reference on speech.wav", func(t *testing.T) {
		ref, pcm := loadGemma2AudioFixture(t)
		assert.Equal(t, ref.SoftTokens, h.a.NumSoftTokens(len(pcm), 16000))
		// the same clip at 8 kHz gives the same number of tokens (+-1)
		assert.Equal(t, ref.SoftTokens, h.a.NumSoftTokens(len(pcm)/2, 8000))
	})
}

func TestGemma2Audio_Encode(t *testing.T) {
	h := newAudioHarness(t, synthOpts{})

	t.Run("produces finite soft tokens of the text width", func(t *testing.T) {
		out, n := h.encode(t, synthPCM(8000), 16000)
		assert.Equal(t, 13, n)
		assert.Len(t, out, 13*synthHidden)
		assert.True(t, allFinite(out))
		assert.NotEqual(t, make([]float32, len(out)), out)
	})

	t.Run("token count agrees with NumSoftTokens", func(t *testing.T) {
		for _, n := range []int{400, 1600, 8000, 16000} {
			_, got := h.encode(t, synthPCM(n), 16000)
			assert.Equal(t, h.a.NumSoftTokens(n, 16000), got, "samples=%d", n)
		}
	})

	t.Run("a clip below one frame errors", func(t *testing.T) {
		d, n, err := h.a.Encode(synthPCM(100), 16000)
		assert.ErrorContains(t, err, "too short")
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

	t.Run("mel front end matches the HF feature extractor on speech.wav", func(t *testing.T) {
		ref, pcm := loadGemma2AudioFixture(t)
		feats, nf, err := h.a.enc.Mel(pcm, 16000)
		require.NoError(t, err)
		require.Equal(t, ref.MelFrames, nf)
		var maxd float64
		for i, fr := range []int{0, 1, 100, nf - 1} {
			for j, want := range ref.FeatureHead[i] {
				maxd = math.Max(maxd, math.Abs(float64(feats[fr*vlm.Gemma4AudioMelBins+j])-want))
			}
		}
		assert.LessOrEqual(t, maxd, 1e-3, "mel feature head max abs diff")
	})

	t.Run("matches the HF reference on the real checkpoint", func(t *testing.T) {
		requireRealGemma2(t)
		ref, pcm := loadGemma2AudioFixture(t)
		ck, err := openGemma2Checkpoint(gemma2AudioTestCkpt)
		require.NoError(t, err)
		defer ck.Close()
		g, err := gpuer.New(gpuer.PLATFORM_AUTO)
		require.NoError(t, err)
		defer g.Close()
		stream, err := g.Driver.CreateStream()
		require.NoError(t, err)
		defer g.Driver.DestroyStream(stream)
		a, err := newGemma2Audio(ck, g.Driver, g.Engine, stream)
		require.NoError(t, err)
		defer a.Close()

		require.Equal(t, ref.SoftTokens, a.NumSoftTokens(len(pcm), 16000))
		d, n, err := a.Encode(pcm, 16000)
		require.NoError(t, err)
		require.Equal(t, ref.SoftTokens, n)
		const dim = 512
		out := downloadDevice(t, g, d, n*dim)
		_ = g.Driver.Free(d)
		var maxd, sum float64
		for _, x := range out {
			require.False(t, math.IsNaN(float64(x)) || math.IsInf(float64(x), 0), "non-finite soft token value")
			sum += float64(x)
		}
		for i, tok := range []int{0, 1, n / 2, n - 1} {
			for j, want := range ref.SoftHead[i] {
				maxd = math.Max(maxd, math.Abs(float64(out[tok*dim+j])-want))
			}
		}
		assert.LessOrEqual(t, maxd, 2e-3, "soft head max abs diff")
		assert.InDelta(t, ref.SoftSum, sum, 0.01, "soft token sum")
	})
}
