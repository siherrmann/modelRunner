package audio

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_resampleGCD(t *testing.T) {
	assert.Equal(t, 100, resampleGCD(44100, 16000))
	assert.Equal(t, 16000, resampleGCD(48000, 16000))
	assert.Equal(t, 1, resampleGCD(44101, 16000))
	assert.Equal(t, 5, resampleGCD(5, 0))
}

func TestResampleOutLen(t *testing.T) {
	for _, rate := range []int{8000, 22050, 44100, 48000} {
		for _, n := range []int{1, 999, 44100, 100003} {
			want := len(resampleLinearRef(make([]float32, n), rate, 16000))
			assert.Equal(t, want, ResampleOutLen(n, rate, 16000), "rate=%d n=%d", rate, n)
		}
	}
}

func Test_resampleTable(t *testing.T) {
	t.Run("44.1 kHz shape and row sums", func(t *testing.T) {
		w, L, M, err := resampleTable(44100, 16000)
		require.NoError(t, err)
		assert.Equal(t, 160, L)
		assert.Equal(t, 441, M)
		require.Len(t, w, L*(M+1))
		for l := 0; l < L; l++ {
			var s float64
			for _, v := range w[l*(M+1) : (l+1)*(M+1)] {
				s += float64(v)
			}
			assert.InDelta(t, 1, s, 1e-6, "row %d", l)
		}
	})

	t.Run("48 kHz is a 3:1 decimation", func(t *testing.T) {
		w, L, M, err := resampleTable(48000, 16000)
		require.NoError(t, err)
		assert.Equal(t, 1, L)
		assert.Equal(t, 3, M)
		assert.Equal(t, []float32{1, 0, 0, 0}, w)
	})

	t.Run("invalid rates", func(t *testing.T) {
		_, _, _, err := resampleTable(0, 16000)
		assert.Error(t, err)
	})

	t.Run("huge reduced ratio is rejected", func(t *testing.T) {
		_, _, _, err := resampleTable(44101, 16000)
		assert.Error(t, err)
	})
}

func Test_resampleFrames(t *testing.T) {
	pcm := []float32{1, 2, 3, 4, 5, 6, 7}
	got := resampleFrames(pcm, 3, 3)
	assert.Equal(t, []float32{
		1, 2, 3, 4,
		4, 5, 6, 7,
		7, 7, 7, 7,
	}, got)
	assert.Equal(t, make([]float32, 4), resampleFrames(nil, 3, 1))
}

func TestResample(t *testing.T) {
	eng, ctx := newCPUEngine(t)

	for _, rate := range []int{8000, 22050, 44100, 48000} {
		t.Run("matches the CPU reference", func(t *testing.T) {
			n := rate / 2
			pcm := make([]float32, n)
			for i := range pcm {
				pcm[i] = float32(0.5*math.Sin(2*math.Pi*440*float64(i)/float64(rate)) + 0.2*math.Sin(2*math.Pi*3000*float64(i)/float64(rate)))
			}
			want := resampleLinearRef(pcm, rate, 16000)
			got, err := Resample(ctx, eng, pcm, rate, 16000)
			require.NoError(t, err)
			require.Len(t, got, len(want))
			for i := range want {
				require.InDelta(t, want[i], got[i], 1e-4, "rate=%d i=%d", rate, i)
			}
		})
	}

	t.Run("upsampling matches the CPU reference", func(t *testing.T) {
		pcm := testTone(1000)
		want := resampleLinearRef(pcm, 8000, 16000)
		got, err := Resample(ctx, eng, pcm, 8000, 16000)
		require.NoError(t, err)
		require.Len(t, got, len(want))
		for i := range want {
			require.InDelta(t, want[i], got[i], 1e-4, "i=%d", i)
		}
	})

	t.Run("equal rates and empty input pass through", func(t *testing.T) {
		pcm := testTone(100)
		got, err := Resample(ctx, eng, pcm, 16000, 16000)
		require.NoError(t, err)
		assert.Equal(t, pcm, got)
		got, err = Resample(ctx, eng, nil, 44100, 16000)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("an input too short for one output sample is empty", func(t *testing.T) {
		got, err := Resample(ctx, eng, []float32{1}, 44100, 16000)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("unsupported rate pair errors", func(t *testing.T) {
		_, err := Resample(ctx, eng, testTone(1000), 44101, 16000)
		assert.Error(t, err)
	})

	t.Run("gives its memory back whichever allocation fails", func(t *testing.T) {
		requireNoLeak(t, ctx, func(ctx backend.DriverContext) error {
			_, err := Resample(ctx, eng, testTone(300), 24000, 16000)
			return err
		})
	})
}
