package vlm

import (
	"math"
	"math/cmplx"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGemma4AudioNumFrames(t *testing.T) {
	tests := []struct {
		name    string
		samples int
		want    int
	}{
		{"negative", -5, 0},
		{"empty", 0, 0},
		{"exactly half a frame", 160, 0},
		{"first valid frame", 161, 1},
		{"one full frame length", 320, 1},
		{"second frame appears", 321, 2},
		{"half a second", 8000, 49},
		{"one second", 16000, 99},
		{"max length", gemma4AudioMaxSamples, 2999},
		{"longer than max is truncated", gemma4AudioMaxSamples + 12345, 2999},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, gemma4AudioNumFrames(tc.samples))
		})
	}
}

func TestGemma4AudioSoftTokens(t *testing.T) {
	tests := []struct{ frames, want int }{
		{0, 0}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 2}, {49, 13}, {99, 25}, {2999, 750},
	}
	for _, tc := range tests {
		assert.Equal(t, tc.want, gemma4AudioSoftTokens(tc.frames), "frames=%d", tc.frames)
	}

	t.Run("monotonic non-decreasing", func(t *testing.T) {
		prev := 0
		for nf := 0; nf < 400; nf++ {
			cur := gemma4AudioSoftTokens(nf)
			assert.GreaterOrEqual(t, cur, prev, "nf=%d", nf)
			prev = cur
		}
	})
}

func TestGemma4HTKMel(t *testing.T) {
	t.Run("zero maps to zero", func(t *testing.T) {
		assert.InDelta(t, 0, gemma4HTKMel(0), 1e-12)
	})
	t.Run("700 Hz is 2595*log10(2)", func(t *testing.T) {
		assert.InDelta(t, 2595*math.Log10(2), gemma4HTKMel(700), 1e-9)
	})
	t.Run("strictly increasing", func(t *testing.T) {
		prev := gemma4HTKMel(0)
		for f := 100.0; f <= 8000; f += 100 {
			cur := gemma4HTKMel(f)
			assert.Greater(t, cur, prev)
			prev = cur
		}
	})
}

func TestGemma4HTKHz(t *testing.T) {
	t.Run("zero maps to zero", func(t *testing.T) {
		assert.InDelta(t, 0, gemma4HTKHz(0), 1e-12)
	})
	t.Run("inverts gemma4HTKMel", func(t *testing.T) {
		for _, f := range []float64{1, 50, 440, 1000, 4000, 8000} {
			assert.InDelta(t, f, gemma4HTKHz(gemma4HTKMel(f)), 1e-6*math.Max(1, f))
		}
	})
}

func TestGemma4MelFilters(t *testing.T) {
	t.Run("shape and non-negativity", func(t *testing.T) {
		fb := gemma4MelFilters(9, 3, 0, 8000, 16000)
		require.Len(t, fb, 9)
		for _, row := range fb {
			require.Len(t, row, 3)
			for _, v := range row {
				assert.GreaterOrEqual(t, v, 0.0)
				assert.LessOrEqual(t, v, 1.0+1e-12)
			}
		}
	})

	t.Run("filters are triangles that peak once and cover the band", func(t *testing.T) {
		fb := gemma4MelFilters(65, 4, 0, 8000, 16000)
		for m := 0; m < 4; m++ {
			peak, peakBin := 0.0, -1
			for b := range fb {
				if fb[b][m] > peak {
					peak, peakBin = fb[b][m], b
				}
			}
			assert.Greater(t, peak, 0.5, "filter %d has a clear peak", m)
			for b := 1; b <= peakBin; b++ {
				assert.GreaterOrEqual(t, fb[b][m]+1e-12, fb[b-1][m], "filter %d rising at bin %d", m, b)
			}
			for b := peakBin + 1; b < len(fb); b++ {
				assert.LessOrEqual(t, fb[b][m], fb[b-1][m]+1e-12, "filter %d falling at bin %d", m, b)
			}
		}
		// DC and Nyquist bins lie outside every filter for fmin=0, fmax=Nyquist.
		for m := 0; m < 4; m++ {
			assert.InDelta(t, 0, fb[0][m], 1e-12)
			assert.InDelta(t, 0, fb[64][m], 1e-12)
		}
	})

	t.Run("filter peak order follows mel index", func(t *testing.T) {
		fb := gemma4MelFilters(129, 5, 0, 8000, 16000)
		prevBin := -1
		for m := 0; m < 5; m++ {
			peak, peakBin := -1.0, -1
			for b := range fb {
				if fb[b][m] > peak {
					peak, peakBin = fb[b][m], b
				}
			}
			assert.Greater(t, peakBin, prevBin)
			prevBin = peakBin
		}
	})

	t.Run("real shape used by the front end", func(t *testing.T) {
		fb := gemma4MelFilters(gemma4AudioFFT/2+1, Gemma4AudioMelBins, 0, 8000, gemma4AudioSampleRate)
		require.Len(t, fb, 257)
		assert.Len(t, fb[0], 128)
	})
}

// naiveDFT is an independent O(n^2) reference.
func naiveDFT(x []complex128) []complex128 {
	n := len(x)
	out := make([]complex128, n)
	for k := 0; k < n; k++ {
		for j := 0; j < n; j++ {
			out[k] += x[j] * cmplx.Rect(1, -2*math.Pi*float64(k*j)/float64(n))
		}
	}
	return out
}

// refFFTScenarios validates the host oracle FFT (refGemma4FFT) against known
// transforms and a naive DFT; it is run as a subtest of TestGemma4AudioEncoder_Mel.
func refFFTScenarios(t *testing.T) {
	t.Run("length one is unchanged", func(t *testing.T) {
		x := []complex128{complex(3, -1)}
		refGemma4FFT(x)
		assert.Equal(t, []complex128{complex(3, -1)}, x)
	})

	t.Run("impulse transforms to all ones", func(t *testing.T) {
		x := make([]complex128, 16)
		x[0] = 1
		refGemma4FFT(x)
		for k, v := range x {
			assert.InDelta(t, 1, real(v), 1e-12, "bin %d", k)
			assert.InDelta(t, 0, imag(v), 1e-12, "bin %d", k)
		}
	})

	t.Run("constant signal concentrates in DC", func(t *testing.T) {
		x := make([]complex128, 8)
		for i := range x {
			x[i] = 2
		}
		refGemma4FFT(x)
		assert.InDelta(t, 16, real(x[0]), 1e-12)
		for k := 1; k < 8; k++ {
			assert.InDelta(t, 0, cmplx.Abs(x[k]), 1e-12)
		}
	})

	t.Run("cosine lands in bins k and n-k", func(t *testing.T) {
		const n, k = 64, 5
		x := make([]complex128, n)
		for i := range x {
			x[i] = complex(math.Cos(2*math.Pi*k*float64(i)/n), 0)
		}
		refGemma4FFT(x)
		for b := 0; b < n; b++ {
			want := 0.0
			if b == k || b == n-k {
				want = n / 2
			}
			assert.InDelta(t, want, cmplx.Abs(x[b]), 1e-9, "bin %d", b)
		}
	})

	t.Run("matches a naive DFT on a pseudo-random signal", func(t *testing.T) {
		for _, n := range []int{2, 4, 32, 512} {
			x := make([]complex128, n)
			for i := range x {
				x[i] = complex(math.Sin(float64(i*i)*0.37), math.Cos(float64(i)*1.3))
			}
			want := naiveDFT(append([]complex128(nil), x...))
			refGemma4FFT(x)
			for i := range x {
				assert.InDelta(t, real(want[i]), real(x[i]), 1e-8, "n=%d re bin %d", n, i)
				assert.InDelta(t, imag(want[i]), imag(x[i]), 1e-8, "n=%d im bin %d", n, i)
			}
		}
	})
}

func TestGemma4AudioDFTBasis(t *testing.T) {
	cosB, sinB := gemma4AudioDFTBasis()

	t.Run("shape", func(t *testing.T) {
		assert.Len(t, cosB, gemma4AudioBins*gemma4AudioFrameLen)
		assert.Len(t, sinB, gemma4AudioBins*gemma4AudioFrameLen)
	})

	t.Run("DC row is the periodic Hann window and has no sine part", func(t *testing.T) {
		for n := 0; n < gemma4AudioFrameLen; n++ {
			want := float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/float64(gemma4AudioFrameLen)))
			assert.InDelta(t, want, cosB[n], 1e-7, "n=%d", n)
			assert.Equal(t, float32(0), sinB[n], "n=%d", n)
		}
	})

	t.Run("projecting a frame equals the windowed FFT", func(t *testing.T) {
		frame := make([]float32, gemma4AudioFrameLen)
		for i := range frame {
			frame[i] = float32(math.Sin(float64(i)*0.31) + 0.5*math.Cos(float64(i*i)*0.013))
		}
		buf := make([]complex128, gemma4AudioFFT)
		for n := range frame {
			w := float64(float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/float64(gemma4AudioFrameLen))))
			buf[n] = complex(float64(frame[n])*w, 0)
		}
		refGemma4FFT(buf)
		for _, k := range []int{0, 1, 5, 64, 255, 256} {
			var re, im float64
			for n, x := range frame {
				re += float64(x) * float64(cosB[k*gemma4AudioFrameLen+n])
				im += float64(x) * float64(sinB[k*gemma4AudioFrameLen+n])
			}
			assert.InDelta(t, real(buf[k]), re, 1e-4, "bin %d re", k)
			assert.InDelta(t, imag(buf[k]), -im, 1e-4, "bin %d im (basis sine has the opposite sign)", k)
		}
	})
}

func TestGemma4AudioMelBankT(t *testing.T) {
	bank := gemma4AudioMelBankT()
	fb := gemma4MelFilters(gemma4AudioBins, Gemma4AudioMelBins, 0, 8000, gemma4AudioSampleRate)

	t.Run("shape", func(t *testing.T) {
		assert.Len(t, bank, Gemma4AudioMelBins*gemma4AudioBins)
	})

	t.Run("is the transpose of gemma4MelFilters", func(t *testing.T) {
		for m := 0; m < Gemma4AudioMelBins; m++ {
			for b := 0; b < gemma4AudioBins; b++ {
				require.InDelta(t, fb[b][m], bank[m*gemma4AudioBins+b], 1e-7, "mel %d bin %d", m, b)
			}
		}
	})
}

func TestGemma4AudioFrames(t *testing.T) {
	pcm := make([]float32, 1000)
	for i := range pcm {
		pcm[i] = float32(i + 1)
	}
	nf := gemma4AudioNumFrames(len(pcm))
	frames := gemma4AudioFrames(pcm, nf)
	require.Len(t, frames, nf*gemma4AudioFrameLen)

	t.Run("left semicausal zero padding of the first frame", func(t *testing.T) {
		for n := 0; n < gemma4AudioFrameLen/2; n++ {
			assert.Equal(t, float32(0), frames[n], "n=%d", n)
		}
		assert.Equal(t, float32(1), frames[gemma4AudioFrameLen/2])
	})

	t.Run("every cell is the sample at i*hop+n-pad or zero outside the clip", func(t *testing.T) {
		for i := 0; i < nf; i++ {
			for n := 0; n < gemma4AudioFrameLen; n++ {
				idx := i*gemma4AudioHop + n - gemma4AudioFrameLen/2
				want := float32(0)
				if idx >= 0 && idx < len(pcm) {
					want = pcm[idx]
				}
				require.Equal(t, want, frames[i*gemma4AudioFrameLen+n], "frame %d n %d", i, n)
			}
		}
	})

	t.Run("a clip too short for any frame gives an empty matrix", func(t *testing.T) {
		assert.Empty(t, gemma4AudioFrames(pcm[:10], 0))
	})
}

func TestGemma4AudioEncoder_Mel(t *testing.T) {
	h := newAudioHarness(t, false, nil)
	logFloor := float32(math.Log(gemma4AudioMelFloor))

	t.Run("host oracle FFT is correct", refFFTScenarios)

	t.Run("empty input yields nothing", func(t *testing.T) {
		feats, nf, err := h.enc.Mel(nil, 16000)
		require.NoError(t, err)
		assert.Nil(t, feats)
		assert.Equal(t, 0, nf)
	})

	t.Run("clip shorter than half a frame yields nothing", func(t *testing.T) {
		feats, nf, err := h.enc.Mel(synthPCM(100), 16000)
		require.NoError(t, err)
		assert.Nil(t, feats)
		assert.Equal(t, 0, nf)
	})

	t.Run("silence gives the log floor in every cell", func(t *testing.T) {
		feats, nf, err := h.enc.Mel(make([]float32, 1600), 16000)
		require.NoError(t, err)
		require.Equal(t, gemma4AudioNumFrames(1600), nf)
		require.Len(t, feats, nf*Gemma4AudioMelBins)
		for i, v := range feats {
			require.InDelta(t, logFloor, v, 1e-5, "cell %d", i)
		}
	})

	t.Run("frame count and layout", func(t *testing.T) {
		feats, nf, err := h.enc.Mel(synthPCM(8000), 16000)
		require.NoError(t, err)
		assert.Equal(t, 49, nf)
		assert.Len(t, feats, 49*Gemma4AudioMelBins)
		assert.True(t, allFinite(feats))
	})

	t.Run("deterministic", func(t *testing.T) {
		a, _, errA := h.enc.Mel(synthPCM(4000), 16000)
		b, _, errB := h.enc.Mel(synthPCM(4000), 16000)
		require.NoError(t, errA)
		require.NoError(t, errB)
		assert.Equal(t, a, b)
	})

	t.Run("tone energy sits at the matching mel band", func(t *testing.T) {
		const hz = 1000.0
		pcm := make([]float32, 8000)
		for i := range pcm {
			pcm[i] = float32(math.Sin(2 * math.Pi * hz * float64(i) / 16000))
		}
		feats, nf, err := h.enc.Mel(pcm, 16000)
		require.NoError(t, err)
		require.Positive(t, nf)
		mid := feats[(nf/2)*Gemma4AudioMelBins : (nf/2+1)*Gemma4AudioMelBins]
		argmax := 0
		for m, v := range mid {
			if v > mid[argmax] {
				argmax = m
			}
		}
		fb := gemma4MelFilters(gemma4AudioFFT/2+1, Gemma4AudioMelBins, 0, 8000, gemma4AudioSampleRate)
		bin := int(math.Round(hz / (8000.0 / 256.0)))
		want := 0
		for m := range fb[bin] {
			if fb[bin][m] > fb[bin][want] {
				want = m
			}
		}
		assert.InDelta(t, want, argmax, 1, "mel band of a 1 kHz tone")
		assert.Greater(t, mid[argmax], logFloor+5, "tone is well above the floor")
	})

	t.Run("other sample rates are resampled to 16 kHz", func(t *testing.T) {
		pcm8 := make([]float32, 4000)
		for i := range pcm8 {
			pcm8[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/8000))
		}
		_, nf, err := h.enc.Mel(pcm8, 8000)
		require.NoError(t, err)
		assert.Equal(t, gemma4AudioNumFrames(8000), nf)
	})

	t.Run("non-positive sample rate is treated as 16 kHz", func(t *testing.T) {
		a, nfA, errA := h.enc.Mel(synthPCM(3200), 0)
		b, nfB, errB := h.enc.Mel(synthPCM(3200), 16000)
		require.NoError(t, errA)
		require.NoError(t, errB)
		assert.Equal(t, nfB, nfA)
		assert.Equal(t, b, a)
	})

	t.Run("audio longer than 30 s is truncated", func(t *testing.T) {
		pcm := make([]float32, gemma4AudioMaxSamples+4000)
		feats, nf, err := h.enc.Mel(pcm, 16000)
		require.NoError(t, err)
		assert.Equal(t, 2999, nf)
		assert.Len(t, feats, 2999*Gemma4AudioMelBins)
	})

	t.Run("device features match the float64 host oracle", func(t *testing.T) {
		for name, pcm := range map[string][]float32{
			"synthetic tone": synthPCM(8000),
			"noise-like":     detVals(6400, 11),
		} {
			want, wantNF := refGemma4AudioMel(pcm, 16000)
			got, gotNF, err := h.enc.Mel(pcm, 16000)
			require.NoError(t, err, name)
			require.Equal(t, wantNF, gotNF, name)
			require.Len(t, got, len(want), name)
			var maxd float64
			for i := range want {
				maxd = math.Max(maxd, math.Abs(float64(got[i])-float64(want[i])))
			}
			assert.LessOrEqual(t, maxd, 2e-3, "%s: max abs diff to the host oracle", name)
		}
	})
}

func TestGemma4AudioEncoder_recMel(t *testing.T) {
	h := newAudioHarness(t, false, nil)
	pcm := synthPCM(4000)
	nf := gemma4AudioNumFrames(len(pcm))

	t.Run("the recorded front end fills nf*128 finite features and matches Mel", func(t *testing.T) {
		p := prog.NewPlan(h.enc.eng, backend.DriverContext{Driver: h.env.G.Driver, Stream: h.env.Stream})
		frames := p.Input(int64(nf*gemma4AudioFrameLen) * 4)
		out := p.Input(int64(nf*Gemma4AudioMelBins) * 4)
		p.Copy(h.enc.recMel(p, frames, nf), out, int64(nf*Gemma4AudioMelBins)*4)
		c, err := p.Build()
		require.NoError(t, err)
		defer c.Release()
		require.NoError(t, h.env.G.Driver.MemcpyH2D(c.Ptr(frames), core.Float32ToBytes(gemma4AudioFrames(pcm, nf))))
		require.NoError(t, c.Run())
		got := downloadF32(t, h.env.G.Driver, c.Ptr(out), nf*Gemma4AudioMelBins)
		assert.True(t, allFinite(got))
		want, _, err := h.enc.Mel(pcm, 16000)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
}
