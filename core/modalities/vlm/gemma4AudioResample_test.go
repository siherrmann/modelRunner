package vlm

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGemma4AudioEncoder_resample(t *testing.T) {
	h := newAudioHarness(t, false, nil)

	for _, rate := range []int{8000, 22050, 44100, 48000} {
		t.Run("matches the CPU reference", func(t *testing.T) {
			n := rate / 2
			pcm := make([]float32, n)
			for i := range pcm {
				pcm[i] = float32(0.5*math.Sin(2*math.Pi*440*float64(i)/float64(rate)) + 0.2*math.Sin(2*math.Pi*3000*float64(i)/float64(rate)))
			}
			want := resampleLinearRef(pcm, rate, 16000)
			got, err := h.enc.resample(pcm, rate)
			require.NoError(t, err)
			require.Len(t, got, len(want))
			for i := range want {
				require.InDelta(t, want[i], got[i], 1e-4, "rate=%d i=%d", rate, i)
			}
		})
	}

	t.Run("empty and tiny input", func(t *testing.T) {
		got, err := h.enc.resample(nil, 44100)
		require.NoError(t, err)
		assert.Empty(t, got)
		got, err = h.enc.resample([]float32{1}, 44100)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("unsupported rate pair errors", func(t *testing.T) {
		_, err := h.enc.resample(synthPCM(1000), 44101)
		assert.Error(t, err)
	})
}

func TestGemma4AudioEncoder_prepare(t *testing.T) {
	h := newAudioHarness(t, false, nil)

	t.Run("16 kHz passes through", func(t *testing.T) {
		pcm := synthPCM(1000)
		got, err := h.enc.prepare(pcm, 16000)
		require.NoError(t, err)
		assert.Equal(t, pcm, got)
	})

	t.Run("non-positive rate is treated as 16 kHz", func(t *testing.T) {
		pcm := synthPCM(1000)
		got, err := h.enc.prepare(pcm, 0)
		require.NoError(t, err)
		assert.Equal(t, pcm, got)
	})

	t.Run("other rates are resampled to 16 kHz", func(t *testing.T) {
		got, err := h.enc.prepare(synthPCM(4000), 8000)
		require.NoError(t, err)
		assert.InDelta(t, 8000, len(got), 2)
	})

	t.Run("audio longer than 30 s is truncated", func(t *testing.T) {
		got, err := h.enc.prepare(make([]float32, gemma4AudioMaxSamples+777), 16000)
		require.NoError(t, err)
		assert.Len(t, got, gemma4AudioMaxSamples)
		got, err = h.enc.prepare(make([]float32, 3*gemma4AudioMaxSamples), 48000)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(got), gemma4AudioMaxSamples)
	})
}
