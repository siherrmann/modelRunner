package audio

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// streamMel feeds pcm to a fresh stream in chunks of step samples and returns the frames as [NMels][frames].
func streamMel(t *testing.T, ap *AudioProcessor, pcm []float32, step int) [][]float32 {
	t.Helper()
	s, err := NewMelStream(ap)
	require.NoError(t, err)
	var frames [][]float32
	for pos := 0; pos < len(pcm); pos += step {
		end := min(pos+step, len(pcm))
		out, err := s.Feed(context.Background(), pcm[pos:end], end == len(pcm))
		require.NoError(t, err)
		frames = append(frames, out...)
	}
	mel := make([][]float32, ap.NMels)
	for m := range mel {
		mel[m] = make([]float32, len(frames))
		for f, row := range frames {
			mel[m][f] = row[m]
		}
	}
	return mel
}

func rawProcessor(t *testing.T, nMels int) *AudioProcessor {
	t.Helper()
	ap := newProcessor(t, 16000, nMels, 512, 160)
	ap.Normalize = false
	return ap
}

func TestNewMelStream(t *testing.T) {
	t.Run("a raw front end streams", func(t *testing.T) {
		s, err := NewMelStream(rawProcessor(t, 16))
		require.NoError(t, err)
		assert.NotNil(t, s)
	})

	for name, set := range map[string]func(ap *AudioProcessor){
		"per-feature normalisation is refused": func(ap *AudioProcessor) { ap.Normalize = true },
		"an rms gain is refused":               func(ap *AudioProcessor) { ap.RMSNormalizeTarget = 0.15 },
		"companding is refused":                func(ap *AudioProcessor) { ap.Compand = true },
	} {
		t.Run(name, func(t *testing.T) {
			ap := rawProcessor(t, 16)
			set(ap)
			_, err := NewMelStream(ap)
			assert.ErrorContains(t, err, "whole-utterance statistics")
		})
	}
}

func TestMelStream_Feed(t *testing.T) {
	t.Run("streamed frames equal NeMo's raw log-mel features for any chunking", func(t *testing.T) {
		ap := rawProcessor(t, 128)
		pcm := readF32(t, "nemo_logmel_pcm.f32")
		want := nemoReference(t, "nemo_logmel_na_128.f32", 128)
		for _, step := range []int{1, 7, 160, 399, 401, 2560, len(pcm)} {
			got := streamMel(t, ap, pcm, step)
			require.Lenf(t, got[0], len(want[0]), "step %d", step)
			assert.LessOrEqualf(t, maxMelDiff(want, got), 2e-4, "step %d", step)
		}
	})

	t.Run("streamed frames equal the frames of Process", func(t *testing.T) {
		ap := rawProcessor(t, 32)
		pcm := noise(3, 5000, 0.3)
		want := melOf(t, ap, pcm)
		for _, step := range []int{100, 333, 1600} {
			got := streamMel(t, ap, pcm, step)
			require.Lenf(t, got[0], len(want[0]), "step %d", step)
			assert.LessOrEqualf(t, maxMelDiff(want, got), 1e-5, "step %d", step)
		}
	})

	t.Run("a frame comes out once its window is complete", func(t *testing.T) {
		ap := rawProcessor(t, 16)
		s, err := NewMelStream(ap)
		require.NoError(t, err)
		// frame f covers samples f*160-200 .. f*160+199
		out, err := s.Feed(context.Background(), make([]float32, 199), false)
		require.NoError(t, err)
		assert.Empty(t, out)
		out, err = s.Feed(context.Background(), make([]float32, 1), false)
		require.NoError(t, err)
		assert.Len(t, out, 1)
		out, err = s.Feed(context.Background(), make([]float32, 159), false)
		require.NoError(t, err)
		assert.Empty(t, out)
		out, err = s.Feed(context.Background(), make([]float32, 1), false)
		require.NoError(t, err)
		assert.Len(t, out, 1)
	})

	t.Run("the final call emits the frames whose windows reach past the end", func(t *testing.T) {
		ap := rawProcessor(t, 16)
		s, err := NewMelStream(ap)
		require.NoError(t, err)
		// 980 samples give 980/160 = 6 frames; frame 5 needs samples up to 999
		out, err := s.Feed(context.Background(), noise(1, 980, 0.2), false)
		require.NoError(t, err)
		assert.Len(t, out, 5)
		out, err = s.Feed(context.Background(), nil, true)
		require.NoError(t, err)
		assert.Len(t, out, 1)
	})

	t.Run("feeding after the final call is an error", func(t *testing.T) {
		s, err := NewMelStream(rawProcessor(t, 16))
		require.NoError(t, err)
		_, err = s.Feed(context.Background(), noise(2, 400, 0.2), true)
		require.NoError(t, err)
		_, err = s.Feed(context.Background(), nil, true)
		assert.ErrorContains(t, err, "already ended")
	})
}
