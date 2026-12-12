package audio

import (
	"context"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sineWave(n int, freqHz float64) []float32 {
	pcm := make([]float32, n)
	for i := range pcm {
		pcm[i] = float32(math.Sin(2 * math.Pi * freqHz * float64(i) / 16000.0))
	}
	return pcm
}

func noise(seed int64, n int, scale float64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	pcm := make([]float32, n)
	for i := range pcm {
		pcm[i] = float32(rng.NormFloat64() * scale)
	}
	return pcm
}

func processMel(t *testing.T, ap *AudioProcessor, pcm []float32) [][]float32 {
	t.Helper()
	res, err := ap.Process(context.Background(), pcm)
	require.NoError(t, err)
	mel, ok := res.([][]float32)
	require.True(t, ok)
	return mel
}

func sumMel(mel [][]float32) float64 {
	var s float64
	for _, row := range mel {
		for _, v := range row {
			s += float64(v)
		}
	}
	return s
}

func TestAudioProcessor_UseGPU(t *testing.T) {
	t.Run("stores engine and context", func(t *testing.T) {
		eng, dctx := newCPUEngine(t)
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.UseGPU(eng, dctx)
		assert.True(t, ap.GPUEnabled())
	})

	t.Run("nil engine disables the GPU path again", func(t *testing.T) {
		eng, dctx := newCPUEngine(t)
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.UseGPU(eng, dctx)
		ap.UseGPU(nil, backend.DriverContext{})
		assert.False(t, ap.GPUEnabled())
	})
}

func TestAudioProcessor_GPUEnabled(t *testing.T) {
	eng, dctx := newCPUEngine(t)

	t.Run("fresh processor is disabled", func(t *testing.T) {
		assert.False(t, NewAudioProcessor(0, 0, 0, 0).GPUEnabled())
	})

	t.Run("engine without driver is disabled", func(t *testing.T) {
		ap := NewAudioProcessor(0, 0, 0, 0)
		ap.UseGPU(eng, backend.DriverContext{})
		assert.False(t, ap.GPUEnabled())
	})

	t.Run("driver without engine is disabled", func(t *testing.T) {
		ap := NewAudioProcessor(0, 0, 0, 0)
		ap.UseGPU(nil, dctx)
		assert.False(t, ap.GPUEnabled())
	})

	t.Run("engine and driver is enabled", func(t *testing.T) {
		ap := NewAudioProcessor(0, 0, 0, 0)
		ap.UseGPU(eng, dctx)
		assert.True(t, ap.GPUEnabled())
	})
}

func TestNewAudioProcessor(t *testing.T) {
	t.Run("explicit parameters are kept", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		require.NotNil(t, ap)
		assert.Equal(t, 16000, ap.SampleRate)
		assert.Equal(t, 80, ap.NMels)
		assert.Equal(t, 512, ap.NFFT)
		assert.Equal(t, 400, ap.WinLength)
		assert.Equal(t, 160, ap.HopLength)
		assert.Len(t, ap.Window, 400)
		require.Len(t, ap.MelFilterbank, 80)
		assert.Len(t, ap.MelFilterbank[0], 257)
	})

	t.Run("non-positive parameters fall back to defaults", func(t *testing.T) {
		ap := NewAudioProcessor(0, -1, 0, 0)
		assert.Equal(t, 16000, ap.SampleRate)
		assert.Equal(t, 80, ap.NMels)
		assert.Equal(t, 512, ap.NFFT)
		assert.Equal(t, 160, ap.HopLength)
	})

	t.Run("nFFT smaller than the window falls back to 512", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 256, 160)
		assert.Equal(t, 512, ap.NFFT)
		ap = NewAudioProcessor(16000, 80, 400, 160)
		assert.Equal(t, 400, ap.NFFT)
	})

	t.Run("defaults are NeMo FilterbankFeatures'", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		assert.True(t, ap.Normalize, "normalize per_feature")
		assert.False(t, ap.WindowPeriodic, "periodic_window=False")
		assert.Equal(t, float32(0.97), ap.Preemphasis)
		assert.InDelta(t, 0, ap.Window[0], 1e-12)
		assert.InDelta(t, 0, ap.Window[399], 1e-12, "a symmetric window ends at zero")
		assert.False(t, ap.Compand)
		assert.False(t, ap.RMSBoostOnly)
		assert.Zero(t, ap.RMSNormalizeTarget)
		assert.False(t, ap.GPUEnabled())
	})
}

func TestAudioProcessor_SetPrecomputedFBAndWindow(t *testing.T) {
	t.Run("replaces filterbank and window and updates sizes", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		fb := make([][]float32, 40)
		for i := range fb {
			fb[i] = make([]float32, 257)
		}
		win := make([]float32, 320)
		ap.SetPrecomputedFBAndWindow(fb, win)
		assert.Equal(t, 40, ap.NMels)
		assert.Len(t, ap.MelFilterbank, 40)
		assert.Equal(t, 320, ap.WinLength)
		assert.Len(t, ap.Window, 320)
	})

	t.Run("empty arguments keep existing values", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.SetPrecomputedFBAndWindow(nil, nil)
		assert.Equal(t, 80, ap.NMels)
		assert.Equal(t, 400, ap.WinLength)
		assert.Len(t, ap.Window, 400)
	})

	t.Run("only the window can be replaced", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.SetPrecomputedFBAndWindow(nil, []float32{1, 1, 1})
		assert.Equal(t, 80, ap.NMels)
		assert.Equal(t, 3, ap.WinLength)
	})
}

func TestAudioProcessor_SetWindowPeriodic(t *testing.T) {
	t.Run("periodic window is symmetric about N/2", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.SetWindowPeriodic(true)
		assert.True(t, ap.WindowPeriodic)
		assert.InDelta(t, 1.0, ap.Window[200], 1e-6)
		assert.InDelta(t, ap.Window[1], ap.Window[399], 1e-6)
	})

	t.Run("symmetric window is mirrored and ends at zero", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		ap.SetWindowPeriodic(false)
		assert.False(t, ap.WindowPeriodic)
		assert.InDelta(t, 0.0, ap.Window[0], 1e-6)
		assert.InDelta(t, 0.0, ap.Window[399], 1e-6)
		assert.InDelta(t, ap.Window[10], ap.Window[389], 1e-6)
	})

	t.Run("the two variants differ", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		symmetric := append([]float32(nil), ap.Window...)
		ap.SetWindowPeriodic(true)
		assert.NotEqual(t, symmetric, ap.Window)
	})
}

func TestAudioProcessor_initWindow(t *testing.T) {
	t.Run("periodic hann values", func(t *testing.T) {
		ap := &AudioProcessor{WinLength: 4, WindowPeriodic: true}
		ap.initWindow()
		require.Len(t, ap.Window, 4)
		assert.InDeltaSlice(t, []float32{0, 0.5, 1, 0.5}, ap.Window, 1e-6)
	})

	t.Run("symmetric hann values", func(t *testing.T) {
		ap := &AudioProcessor{WinLength: 5, WindowPeriodic: false}
		ap.initWindow()
		assert.InDeltaSlice(t, []float32{0, 0.5, 1, 0.5, 0}, ap.Window, 1e-6)
	})

	t.Run("symmetric window of length one does not divide by zero", func(t *testing.T) {
		ap := &AudioProcessor{WinLength: 1, WindowPeriodic: false}
		ap.initWindow()
		require.Len(t, ap.Window, 1)
		assert.False(t, math.IsNaN(float64(ap.Window[0])))
	})

	t.Run("zero length gives an empty window", func(t *testing.T) {
		ap := &AudioProcessor{}
		ap.initWindow()
		assert.Empty(t, ap.Window)
	})
}

func TestAudioProcessor_initMelFilterbank(t *testing.T) {
	t.Run("shape follows NMels and NFFT", func(t *testing.T) {
		ap := &AudioProcessor{SampleRate: 16000, NMels: 20, NFFT: 256}
		ap.initMelFilterbank()
		require.Len(t, ap.MelFilterbank, 20)
		for _, row := range ap.MelFilterbank {
			assert.Len(t, row, 129)
		}
	})

	t.Run("weights are non-negative and every filter is active", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		for m, row := range ap.MelFilterbank {
			var total float32
			for _, w := range row {
				assert.GreaterOrEqual(t, w, float32(0))
				total += w
			}
			assert.Greater(t, total, float32(0), "filter %d is empty", m)
		}
	})

	t.Run("filter centers increase monotonically", func(t *testing.T) {
		ap := &AudioProcessor{SampleRate: 16000, NMels: 20, NFFT: 512}
		ap.initMelFilterbank()
		prev := -1
		for m, row := range ap.MelFilterbank {
			peak := 0
			for k, w := range row {
				if w > row[peak] {
					peak = k
				}
			}
			assert.GreaterOrEqual(t, peak, prev, "filter %d", m)
			prev = peak
		}
	})

	t.Run("equals librosa's Slaney filterbank", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 80, 512, 160)
		want := readF32(t, "librosa_mel_fb_80.f32")
		require.Len(t, want, 80*257)
		for m, row := range ap.MelFilterbank {
			for k, v := range row {
				require.InDeltaf(t, want[m*257+k], v, 1e-8, "filter %d bin %d", m, k)
			}
		}
	})

	t.Run("a different sample rate shifts the filters", func(t *testing.T) {
		a := &AudioProcessor{SampleRate: 16000, NMels: 10, NFFT: 512}
		b := &AudioProcessor{SampleRate: 8000, NMels: 10, NFFT: 512}
		a.initMelFilterbank()
		b.initMelFilterbank()
		assert.NotEqual(t, a.MelFilterbank, b.MelFilterbank)
	})
}

func TestAudioProcessor_Process(t *testing.T) {
	ctx := context.Background()

	t.Run("[]float32 input gives NMels rows and one frame per full hop", func(t *testing.T) {
		ap := newProcessor(t, 16000, 80, 400, 160)
		mel := processMel(t, ap, sineWave(16000+159, 440))
		assert.Len(t, mel, 80)
		assert.Len(t, mel[0], 16000/160)
	})

	t.Run("WAV file path input", func(t *testing.T) {
		ap := newProcessor(t, 16000, 80, 512, 160)
		wavPath := filepath.Join(t.TempDir(), "input.wav")
		require.NoError(t, os.WriteFile(wavPath, createCustomWAV(16000, 1, 16, 1, make([]float32, 1600)), 0644))
		res, err := ap.Process(ctx, wavPath)
		require.NoError(t, err)
		mel, ok := res.([][]float32)
		require.True(t, ok)
		assert.Len(t, mel, 80)
	})

	t.Run("missing WAV file is an error", func(t *testing.T) {
		ap := newProcessor(t, 16000, 80, 512, 160)
		_, err := ap.Process(ctx, filepath.Join(t.TempDir(), "nope.wav"))
		assert.ErrorContains(t, err, "failed to read audio file")
	})

	t.Run("WAV file at another rate is resampled on the device", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		wavPath := filepath.Join(t.TempDir(), "rate.wav")
		tone := make([]float32, 22050)
		for i := range tone {
			tone[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/22050))
		}
		require.NoError(t, os.WriteFile(wavPath, createCustomWAV(22050, 1, 16, 1, tone), 0644))
		res, err := ap.Process(ctx, wavPath)
		require.NoError(t, err)
		mel := res.([][]float32)
		// the oracle resamples what the 16 bit file holds: with NeMo's 2^-24 log guard its quantisation noise is visible in
		// the quiet bands
		stored, rate, err := ReadWAVFile(wavPath)
		require.NoError(t, err)
		require.Equal(t, 22050, rate)
		want := refLogMel(ap, resampleLinearRef(stored, 22050, 16000))
		require.Len(t, mel, len(want))
		require.Len(t, mel[0], len(want[0]))
		for m := range want {
			for f := range want[m] {
				require.InDeltaf(t, want[m][f], mel[m][f], 5e-2, "mel %d frame %d", m, f)
			}
		}
	})

	t.Run("a rate change without a device is an error", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 40, 512, 160)
		wavPath := filepath.Join(t.TempDir(), "rate.wav")
		require.NoError(t, os.WriteFile(wavPath, createCustomWAV(8000, 1, 16, 1, make([]float32, 800)), 0644))
		_, err := ap.Process(ctx, wavPath)
		assert.ErrorContains(t, err, "needs a device engine")
	})

	t.Run("PCM without a device is an error", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 40, 512, 160)
		_, err := ap.Process(ctx, sineWave(2000, 440))
		assert.ErrorContains(t, err, "UseGPU")
	})

	t.Run("unsupported input type is an error", func(t *testing.T) {
		ap := newProcessor(t, 16000, 80, 400, 160)
		_, err := ap.Process(ctx, 42)
		assert.ErrorContains(t, err, "expected []float32 or WAV filepath")
		_, err = ap.Process(ctx, nil)
		assert.Error(t, err)
	})

	t.Run("empty buffer is an error", func(t *testing.T) {
		ap := newProcessor(t, 16000, 80, 400, 160)
		_, err := ap.Process(ctx, []float32{})
		assert.ErrorContains(t, err, "empty")
	})

	t.Run("input shorter than the FFT yields one frame per hop", func(t *testing.T) {
		ap := newProcessor(t, 16000, 16, 512, 160)
		mel := processMel(t, ap, sineWave(330, 440))
		require.Len(t, mel, 16)
		assert.Len(t, mel[0], 2)
		for _, row := range mel {
			for _, v := range row {
				assert.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
			}
		}
	})

	t.Run("input shorter than one hop is an error", func(t *testing.T) {
		ap := newProcessor(t, 16000, 16, 512, 160)
		_, err := ap.Process(ctx, sineWave(159, 440))
		assert.ErrorContains(t, err, "shorter than one hop")
	})

	t.Run("a pure tone concentrates energy in the matching mel band", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		ap.Normalize = false
		low := processMel(t, ap, sineWave(8000, 300))
		high := processMel(t, ap, sineWave(8000, 5000))
		argmax := func(mel [][]float32) int {
			best := 0
			for m := range mel {
				if mel[m][10] > mel[best][10] {
					best = m
				}
			}
			return best
		}
		assert.Less(t, argmax(low), argmax(high))
	})

	t.Run("Normalize flag", func(t *testing.T) {
		pcm := noise(1, 24000, 0.2)

		rawAP := newProcessor(t, 16000, 16, 512, 160)
		rawAP.Normalize = false
		rawMel := processMel(t, rawAP, pcm)

		normAP := newProcessor(t, 16000, 16, 512, 160)
		normMel := processMel(t, normAP, pcm)

		require.Equal(t, len(rawMel), len(normMel))
		sawRealDifference := false
		for m := range normMel {
			var sum, sumsq float64
			for f := range normMel[m] {
				sum += float64(normMel[m][f])
				sumsq += float64(normMel[m][f]) * float64(normMel[m][f])
				if math.Abs(float64(rawMel[m][f]-normMel[m][f])) > 1e-3 {
					sawRealDifference = true
				}
			}
			n := float64(len(normMel[m]))
			mean := sum / n
			assert.InDeltaf(t, 0, mean, 1e-3, "channel %d should be mean-0", m)
			assert.InDeltaf(t, 1, sumsq/n-mean*mean, 1e-2, "channel %d should be unit-variance", m)
		}
		assert.True(t, sawRealDifference, "Normalize=false must skip normalization")
	})

	t.Run("RMSNormalizeTarget zero leaves the input untouched", func(t *testing.T) {
		pcm := noise(1, 8000, 0.05)
		original := append([]float32(nil), pcm...)
		ap := newProcessor(t, 16000, 16, 512, 160)
		processMel(t, ap, pcm)
		assert.Equal(t, original, pcm)
	})

	t.Run("RMSNormalizeTarget boosts a quiet recording", func(t *testing.T) {
		newFixture := func() []float32 {
			pcm := noise(2, 16000, 0.03)
			copy(pcm[4000:4400], noise(3, 400, 0.9))
			return pcm
		}
		require.Less(t, float64(RMS(newFixture())), 0.2)

		rawAP := newProcessor(t, 16000, 16, 512, 160)
		rawAP.Normalize = false
		rawMel := processMel(t, rawAP, newFixture())

		boostedAP := newProcessor(t, 16000, 16, 512, 160)
		boostedAP.Normalize = false
		boostedAP.RMSNormalizeTarget = 0.2
		boostedMel := processMel(t, boostedAP, newFixture())

		assert.Greater(t, sumMel(boostedMel), sumMel(rawMel))
	})

	t.Run("RMSBoostOnly leaves loud audio alone but still boosts quiet audio", func(t *testing.T) {
		loud := noise(4, 8000, 0.5)
		quiet := noise(5, 8000, 0.01)

		mk := func(boostOnly bool, target float32) *AudioProcessor {
			ap := newProcessor(t, 16000, 16, 512, 160)
			ap.Normalize = false
			ap.RMSNormalizeTarget = target
			ap.RMSBoostOnly = boostOnly
			return ap
		}
		base := processMel(t, mk(false, 0), loud)
		assert.Equal(t, base, processMel(t, mk(true, 0.2), loud))
		assert.NotEqual(t, base, processMel(t, mk(false, 0.2), loud))

		quietBase := processMel(t, mk(true, 0), quiet)
		assert.Greater(t, sumMel(processMel(t, mk(true, 0.2), quiet)), sumMel(quietBase))
	})

	t.Run("Preemphasis attenuates low frequencies", func(t *testing.T) {
		pcm := sineWave(8000, 100)
		plain := newProcessor(t, 16000, 16, 512, 160)
		plain.Normalize = false
		plain.Preemphasis = 0
		pre := newProcessor(t, 16000, 16, 512, 160)
		pre.Normalize = false
		pre.Preemphasis = 0.97
		assert.Less(t, sumMel(processMel(t, pre, pcm)), sumMel(processMel(t, plain, pcm)))
	})

	t.Run("Compand changes the output of loud audio", func(t *testing.T) {
		pcm := noise(6, 8000, 0.6)
		plain := newProcessor(t, 16000, 16, 512, 160)
		plain.Normalize = false
		comp := newProcessor(t, 16000, 16, 512, 160)
		comp.Normalize = false
		comp.Compand = true
		assert.Less(t, sumMel(processMel(t, comp, pcm)), sumMel(processMel(t, plain, pcm)))
	})

	t.Run("silence is the log of NeMo's zero guard", func(t *testing.T) {
		ap := newProcessor(t, 16000, 16, 512, 160)
		ap.Normalize = false
		mel := processMel(t, ap, make([]float32, 4000))
		for _, row := range mel {
			for _, v := range row {
				require.InDelta(t, math.Log(1.0/(1<<24)), float64(v), 1e-5)
			}
		}
	})
}

func TestAudioProcessor_logMel(t *testing.T) {
	assertMatchesOracle := func(t *testing.T, ap *AudioProcessor, pcm []float32, tol float64) {
		t.Helper()
		want := refLogMel(ap, pcm)
		got := processMel(t, ap, pcm)
		require.Len(t, got, len(want))
		for m := range want {
			require.Len(t, got[m], len(want[m]))
			for f := range want[m] {
				require.InDeltaf(t, want[m][f], got[m][f], tol, "mel %d frame %d", m, f)
			}
		}
	}

	t.Run("matches the CPU oracle with normalisation", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		assertMatchesOracle(t, ap, noise(10, 4000, 0.3), 2e-2)
	})

	t.Run("matches the CPU oracle without normalisation", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		ap.Normalize = false
		assertMatchesOracle(t, ap, noise(11, 4000, 0.3), 2e-2)
	})

	t.Run("matches the CPU oracle with RMS gain and pre-emphasis", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		ap.Normalize = false
		ap.RMSNormalizeTarget = 0.15
		ap.Preemphasis = 0.97
		ap.SetWindowPeriodic(false)
		assertMatchesOracle(t, ap, noise(12, 4000, 0.02), 2e-2)
	})

	t.Run("matches the CPU oracle with a custom window", func(t *testing.T) {
		ap := newProcessor(t, 16000, 40, 512, 160)
		custom := make([]float32, ap.WinLength)
		for i := range custom {
			custom[i] = float32(i%7) / 7
		}
		ap.SetPrecomputedFBAndWindow(nil, custom)
		assertMatchesOracle(t, ap, noise(13, 4000, 0.3), 2e-2)
	})

	t.Run("matches the CPU oracle for a hop that does not divide the window", func(t *testing.T) {
		ap := newProcessor(t, 16000, 20, 512, 128)
		assertMatchesOracle(t, ap, noise(14, 3000, 0.3), 2e-2)
	})

	t.Run("a clip shorter than the FFT matches the oracle", func(t *testing.T) {
		ap := newProcessor(t, 16000, 16, 512, 160)
		assertMatchesOracle(t, ap, sineWave(330, 440), 2e-2)
	})

	assertMatchesNeMo := func(t *testing.T, ap *AudioProcessor, file string, tol float64) {
		t.Helper()
		want := nemoReference(t, file, ap.NMels)
		got := processMel(t, ap, readF32(t, "nemo_logmel_pcm.f32"))
		require.Len(t, got, len(want))
		require.Len(t, got[0], len(want[0]), "NeMo's frame count: n / hop")
		for m := range want {
			for f := range want[m] {
				require.InDeltaf(t, want[m][f], got[m][f], tol, "mel %d frame %d", m, f)
			}
		}
	}

	t.Run("matches NeMo's per-feature features of the PyTorch reference", func(t *testing.T) {
		assertMatchesNeMo(t, newProcessor(t, 16000, 80, 512, 160), "nemo_logmel_per_feature_80.f32", 2e-4)
	})

	t.Run("matches NeMo's raw log-mel features of the PyTorch reference", func(t *testing.T) {
		ap := newProcessor(t, 16000, 128, 512, 160)
		ap.Normalize = false
		assertMatchesNeMo(t, ap, "nemo_logmel_na_128.f32", 2e-4)
	})

	t.Run("a broken filterbank is an error", func(t *testing.T) {
		ap := newProcessor(t, 16000, 16, 512, 160)
		ap.MelFilterbank = ap.MelFilterbank[:3]
		_, err := ap.Process(context.Background(), sineWave(1000, 440))
		assert.ErrorContains(t, err, "filterbank")
	})
}

func TestAudioProcessor_sumSquares(t *testing.T) {
	ap := newProcessor(t, 16000, 16, 512, 160)

	t.Run("matches the host sum over several rows", func(t *testing.T) {
		pcm := noise(20, 5000, 0.4)
		total := ceilTo(len(pcm), reduceCols)
		host := make([]float32, total)
		copy(host, pcm)
		got, err := ap.sumSquares(host)
		require.NoError(t, err)
		var want float64
		for _, v := range pcm {
			want += float64(v) * float64(v)
		}
		assert.InDelta(t, want, float64(got), 1e-3*want)
	})

	t.Run("silence sums to zero", func(t *testing.T) {
		got, err := ap.sumSquares(make([]float32, reduceCols))
		require.NoError(t, err)
		assert.Equal(t, float32(0), got)
	})

	t.Run("the compiled program is reused for the same length", func(t *testing.T) {
		before := len(ap.sumProgs)
		_, err := ap.sumSquares(make([]float32, reduceCols))
		require.NoError(t, err)
		assert.Equal(t, before, len(ap.sumProgs))
	})
}

// melOf runs the whole front end on pcm.
func melOf(t *testing.T, ap *AudioProcessor, pcm []float32) [][]float32 {
	t.Helper()
	out, err := ap.Process(context.Background(), pcm)
	require.NoError(t, err)
	return out.([][]float32)
}

func maxMelDiff(a, b [][]float32) float64 {
	var m float64
	for i := range a {
		for j := range a[i] {
			if d := math.Abs(float64(a[i][j] - b[i][j])); d > m {
				m = d
			}
		}
	}
	return m
}

func TestAudioProcessor_rmsGain(t *testing.T) {
	ap := newProcessor(t, 16000, 16, 512, 160)
	ap.Normalize = false

	t.Run("quiet and loud copies of a signal reach the same level", func(t *testing.T) {
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0.1, false
		pcm := noise(21, 4000, 0.05)
		quiet := make([]float32, len(pcm))
		for i, v := range pcm {
			quiet[i] = v * 0.2
		}
		assert.Less(t, maxMelDiff(melOf(t, ap, pcm), melOf(t, ap, quiet)), 1e-3)
	})

	t.Run("clamps to plus minus one", func(t *testing.T) {
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0.9, false
		pcm := noise(22, 4000, 0.02)
		got := melOf(t, ap, pcm)
		for _, row := range got {
			for _, v := range row {
				require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
			}
		}
	})

	t.Run("boost only leaves loud audio alone", func(t *testing.T) {
		pcm := noise(23, 4000, 0.5)
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0, false
		want := melOf(t, ap, pcm)
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0.05, true
		assert.Equal(t, want, melOf(t, ap, pcm))
	})

	t.Run("silence is left alone", func(t *testing.T) {
		pcm := make([]float32, 2000)
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0, false
		want := melOf(t, ap, pcm)
		ap.RMSNormalizeTarget, ap.RMSBoostOnly = 0.1, false
		assert.Equal(t, want, melOf(t, ap, pcm))
	})
}

func TestAudioProcessor_preemphasis(t *testing.T) {
	// device pre-emphasis of x equals the host-emphasised signal x[i]-a*x[i-1] (x[0] unchanged) fed with pre-emphasis off
	ap := newProcessor(t, 16000, 16, 512, 160)
	ap.Normalize = false
	pcm := noise(24, 3000, 0.3)
	emph := make([]float32, len(pcm))
	emph[0] = pcm[0]
	for i := 1; i < len(pcm); i++ {
		emph[i] = pcm[i] - 0.5*pcm[i-1]
	}
	ap.Preemphasis = 0.5
	got := melOf(t, ap, pcm)
	ap.Preemphasis = 0
	want := melOf(t, ap, emph)
	assert.Less(t, maxMelDiff(want, got), 1e-3)
}

// hostDFTBasis is the reference of the device-built basis: the part-major window-folded DFT basis computed on the host.
func hostDFTBasis(ap *AudioProcessor) []float32 {
	nfft, hop, win := ap.NFFT, ap.HopLength, len(ap.Window)
	numBins := nfft/2 + 1
	parts := (win + hop - 1) / hop
	span := 2 * numBins
	data := make([]float32, parts*span*hop)
	for j := 0; j < parts; j++ {
		for t := 0; t < hop; t++ {
			s := j*hop + t
			if s >= win {
				break
			}
			w := float64(ap.Window[s])
			for k := 0; k < numBins; k++ {
				ang := 2 * math.Pi * float64((k*s)%nfft) / float64(nfft)
				data[(j*span+k)*hop+t] = float32(w * math.Cos(ang))
				data[(j*span+numBins+k)*hop+t] = float32(w * math.Sin(ang))
			}
		}
	}
	return data
}

// deviceDFTBasis runs recordBasis as a program and reads the basis back.
func deviceDFTBasis(t *testing.T, ap *AudioProcessor) []float32 {
	t.Helper()
	numBins := ap.NFFT/2 + 1
	parts := (ap.WinLength + ap.HopLength - 1) / ap.HopLength
	b := newProgBuilder(ap.gpu, ap.gpuCtx)
	d, err := ap.recordBasis(b, numBins, parts)
	require.NoError(t, err)
	dp, err := b.build()
	require.NoError(t, err)
	defer dp.close()
	require.NoError(t, dp.prog.Launch())
	require.NoError(t, ap.gpuCtx.Driver.CommitDeferred(ap.gpuCtx.Stream))
	out := make([]float32, parts*2*numBins*ap.HopLength)
	require.NoError(t, backend.ReadSlice(ap.gpuCtx.Driver, d, out))
	return out
}

func TestAudioProcessor_recordBasis(t *testing.T) {
	ap := newProcessor(t, 16000, 16, 512, 160)

	t.Run("matches the host-built basis", func(t *testing.T) {
		got, want := deviceDFTBasis(t, ap), hostDFTBasis(ap)
		require.Len(t, got, len(want))
		for i := range want {
			require.InDelta(t, want[i], got[i], 1e-6, "element %d", i)
		}
	})

	t.Run("bin 0 cosine row of part 0 is the window itself", func(t *testing.T) {
		basis := deviceDFTBasis(t, ap)
		for tt := 0; tt < ap.HopLength; tt++ {
			assert.InDelta(t, ap.Window[tt], basis[tt], 1e-6)
			assert.InDelta(t, 0, basis[(ap.NFFT/2+1)*ap.HopLength+tt], 1e-6)
		}
	})

	t.Run("samples past the window are zero", func(t *testing.T) {
		basis := deviceDFTBasis(t, ap)
		parts := (ap.WinLength + ap.HopLength - 1) / ap.HopLength
		span := 2 * (ap.NFFT/2 + 1)
		last := (parts-1)*span*ap.HopLength + 0
		for tt := ap.WinLength - (parts-1)*ap.HopLength; tt < ap.HopLength; tt++ {
			assert.Equal(t, float32(0), basis[last+tt])
		}
	})
}

func TestAudioProcessor_foldedMelBank(t *testing.T) {
	t.Run("filters are duplicated over both halves", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 8, 512, 160)
		numBins := ap.NFFT/2 + 1
		out, err := ap.foldedMelBank(numBins)
		require.NoError(t, err)
		require.Len(t, out, 8*2*numBins)
		for k := 0; k < numBins; k++ {
			assert.Equal(t, ap.MelFilterbank[3][k], out[3*2*numBins+k])
			assert.Equal(t, out[3*2*numBins+k], out[3*2*numBins+numBins+k])
		}
	})

	t.Run("row count mismatch is an error", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 8, 512, 160)
		ap.NMels = 9
		_, err := ap.foldedMelBank(257)
		assert.ErrorContains(t, err, "rows")
	})

	t.Run("short row is an error", func(t *testing.T) {
		ap := NewAudioProcessor(16000, 8, 512, 160)
		ap.MelFilterbank[2] = ap.MelFilterbank[2][:10]
		_, err := ap.foldedMelBank(257)
		assert.ErrorContains(t, err, "bins")
	})
}

func Test_ceilTo(t *testing.T) {
	assert.Equal(t, 0, ceilTo(0, 1024))
	assert.Equal(t, 1024, ceilTo(1, 1024))
	assert.Equal(t, 1024, ceilTo(1024, 1024))
	assert.Equal(t, 2048, ceilTo(1025, 1024))
}

func TestCompressorParams_withDefaults(t *testing.T) {
	d := DefaultCompressorParams()

	t.Run("zero value becomes the defaults", func(t *testing.T) {
		assert.Equal(t, d, CompressorParams{}.withDefaults())
	})

	t.Run("explicit fields are kept", func(t *testing.T) {
		p := CompressorParams{ThresholdDB: -20, Ratio: 2, KneeDB: 3, AttackMs: 1, ReleaseMs: 10}
		assert.Equal(t, p, p.withDefaults())
	})

	t.Run("partial parameters are completed", func(t *testing.T) {
		got := CompressorParams{Ratio: 8}.withDefaults()
		assert.Equal(t, float32(8), got.Ratio)
		assert.Equal(t, d.ThresholdDB, got.ThresholdDB)
		assert.Equal(t, d.KneeDB, got.KneeDB)
		assert.Equal(t, d.AttackMs, got.AttackMs)
		assert.Equal(t, d.ReleaseMs, got.ReleaseMs)
	})
}

func TestCompressorState_Process(t *testing.T) {
	t.Run("empty input or invalid sample rate returns the input", func(t *testing.T) {
		s := NewCompressorState()
		assert.Empty(t, s.Process(nil, 16000, CompressorParams{}))
		in := []float32{0.5}
		assert.Equal(t, in, s.Process(in, 0, CompressorParams{}))
		assert.Equal(t, in, s.Process(in, -5, CompressorParams{}))
		assert.False(t, s.started)
	})

	t.Run("sustained full scale signal is reduced by the ratio", func(t *testing.T) {
		pcm := make([]float32, 16000)
		for i := range pcm {
			pcm[i] = 1.0
		}
		out := NewCompressorState().Process(pcm, 16000, CompressorParams{})
		// envelope -> 0 dBFS; threshold -12 dB, ratio 4 => reduction 9 dB
		assert.InDelta(t, math.Pow(10, -9.0/20), float64(out[len(out)-1]), 0.01)
	})

	t.Run("custom ratio compresses harder", func(t *testing.T) {
		pcm := make([]float32, 16000)
		for i := range pcm {
			pcm[i] = 1.0
		}
		soft := NewCompressorState().Process(pcm, 16000, CompressorParams{Ratio: 2})
		hard := NewCompressorState().Process(pcm, 16000, CompressorParams{Ratio: 10})
		assert.Less(t, hard[len(hard)-1], soft[len(soft)-1])
	})

	t.Run("silence stays silent", func(t *testing.T) {
		out := NewCompressorState().Process(make([]float32, 100), 16000, CompressorParams{})
		for _, v := range out {
			assert.Zero(t, v)
		}
	})

	t.Run("does not modify its input and returns a new slice", func(t *testing.T) {
		in := []float32{0.9, -0.9, 0.9}
		orig := append([]float32(nil), in...)
		out := NewCompressorState().Process(in, 16000, CompressorParams{})
		assert.Equal(t, orig, in)
		assert.Len(t, out, 3)
	})

	t.Run("envelope is carried across calls", func(t *testing.T) {
		s := NewCompressorState()
		loud := make([]float32, 8000)
		for i := range loud {
			loud[i] = 1.0
		}
		s.Process(loud, 16000, CompressorParams{})
		require.True(t, s.started)
		assert.Greater(t, s.envelopeDB, float32(-1.0))
		// right after a loud block a moderately loud sample is still compressed
		warm := s.Process([]float32{0.5}, 16000, CompressorParams{})
		cold := NewCompressorState().Process([]float32{0.5}, 16000, CompressorParams{})
		assert.Less(t, warm[0], cold[0])
	})
}

func TestApplyGain(t *testing.T) {
	t.Run("scales samples", func(t *testing.T) {
		assert.Equal(t, []float32{0.5, -1.0 / 4}, ApplyGain([]float32{0.25, -0.125}, 2))
	})

	t.Run("clamps to the unit range", func(t *testing.T) {
		assert.Equal(t, []float32{1, -1, 0.5}, ApplyGain([]float32{0.6, -0.9, 0.25}, 2))
	})

	t.Run("returns a copy", func(t *testing.T) {
		in := []float32{0.1, 0.2}
		out := ApplyGain(in, 1)
		out[0] = 9
		assert.Equal(t, []float32{0.1, 0.2}, in)
	})

	t.Run("empty and nil input", func(t *testing.T) {
		assert.Empty(t, ApplyGain(nil, 2))
		assert.Empty(t, ApplyGain([]float32{}, 2))
	})

	t.Run("zero gain silences", func(t *testing.T) {
		assert.Equal(t, []float32{0, 0}, ApplyGain([]float32{0.7, -0.7}, 0))
	})
}

func TestDefaultCompressorParams(t *testing.T) {
	p := DefaultCompressorParams()
	assert.Equal(t, CompressorParams{ThresholdDB: -12, Ratio: 4, KneeDB: 6, AttackMs: 5, ReleaseMs: 50}, p)
}

func TestNewCompressorState(t *testing.T) {
	s := NewCompressorState()
	require.NotNil(t, s)
	assert.False(t, s.started)
	assert.Zero(t, s.envelopeDB)
	assert.NotSame(t, s, NewCompressorState())
}

func TestRMS(t *testing.T) {
	t.Run("known value", func(t *testing.T) {
		assert.InDelta(t, math.Sqrt(12.5), float64(RMS([]float32{3, 4})), 1e-6)
	})

	t.Run("sign does not matter", func(t *testing.T) {
		assert.InDelta(t, 0.5, float64(RMS([]float32{0.5, -0.5, 0.5, -0.5})), 1e-6)
	})

	t.Run("empty and silent input", func(t *testing.T) {
		assert.Zero(t, RMS(nil))
		assert.Zero(t, RMS([]float32{0, 0, 0}))
	})
}

func TestRMSGain(t *testing.T) {
	t.Run("gain is target over rms", func(t *testing.T) {
		assert.InDelta(t, 0.4, float64(RMSGain([]float32{0.5, -0.5}, 0.2)), 1e-6)
		assert.InDelta(t, 4.0, float64(RMSGain([]float32{0.05, -0.05}, 0.2)), 1e-5)
	})

	t.Run("silence or empty input yields zero", func(t *testing.T) {
		assert.Zero(t, RMSGain([]float32{0, 0}, 0.2))
		assert.Zero(t, RMSGain(nil, 0.2))
	})

	t.Run("zero target yields zero", func(t *testing.T) {
		assert.Zero(t, RMSGain([]float32{0.5}, 0))
	})
}

func TestRMSNormalize(t *testing.T) {
	t.Run("reaches the target level when nothing clips", func(t *testing.T) {
		out := RMSNormalize(noise(1, 4000, 0.02), 0.1)
		assert.InDelta(t, 0.1, float64(RMS(out)), 1e-3)
	})

	t.Run("silence is returned unchanged", func(t *testing.T) {
		in := make([]float32, 10)
		assert.Equal(t, in, RMSNormalize(in, 0.2))
	})

	t.Run("empty input is returned unchanged", func(t *testing.T) {
		assert.Empty(t, RMSNormalize(nil, 0.2))
	})

	t.Run("peaks are clipped to the unit range", func(t *testing.T) {
		out := RMSNormalize([]float32{0.01, 0.01, 0.01, 0.9}, 0.8)
		for _, v := range out {
			assert.LessOrEqual(t, v, float32(1))
			assert.GreaterOrEqual(t, v, float32(-1))
		}
	})

	t.Run("does not mutate the input", func(t *testing.T) {
		in := []float32{0.1, -0.1}
		RMSNormalize(in, 0.5)
		assert.Equal(t, []float32{0.1, -0.1}, in)
	})
}

func TestCompress(t *testing.T) {
	t.Run("never boosts, only ever reduces gain", func(t *testing.T) {
		pcm := noise(5, 16000, 0.3)
		out := Compress(pcm, 16000, CompressorParams{})
		require.Equal(t, len(pcm), len(out))
		for i, v := range out {
			assert.LessOrEqualf(t, math.Abs(float64(v)), math.Abs(float64(pcm[i]))+1e-6, "sample %d", i)
		}
	})

	t.Run("quiet signal well under threshold passes through essentially unchanged", func(t *testing.T) {
		pcm := noise(6, 16000, 0.01)
		out := Compress(pcm, 16000, CompressorParams{})
		for i := range pcm {
			assert.InDeltaf(t, pcm[i], out[i], 0.0005, "sample %d", i)
		}
	})

	t.Run("empty input is a no-op", func(t *testing.T) {
		assert.Empty(t, Compress(nil, 16000, CompressorParams{}))
	})

	t.Run("loud signal is attenuated", func(t *testing.T) {
		pcm := noise(10, 16000, 0.6)
		out := Compress(pcm, 16000, CompressorParams{})
		assert.Less(t, RMS(out), RMS(pcm))
	})

	t.Run("chunked CompressorState matches a whole-clip Compress call", func(t *testing.T) {
		pcm := noise(7, 32000, 0.3)
		whole := Compress(pcm, 16000, CompressorParams{})

		state := NewCompressorState()
		var chunked []float32
		const chunkSize = 4000
		for start := 0; start < len(pcm); start += chunkSize {
			chunked = append(chunked, state.Process(pcm[start:start+chunkSize], 16000, CompressorParams{})...)
		}
		require.Equal(t, len(whole), len(chunked))
		for i := range whole {
			assert.InDeltaf(t, whole[i], chunked[i], 1e-4, "sample %d", i)
		}
	})

	t.Run("a fresh Compress call per chunk diverges from the whole-clip result", func(t *testing.T) {
		pcm := noise(8, 32000, 0.5)
		whole := Compress(pcm, 16000, CompressorParams{})

		var naive []float32
		const chunkSize = 4000
		for start := 0; start < len(pcm); start += chunkSize {
			naive = append(naive, Compress(pcm[start:start+chunkSize], 16000, CompressorParams{})...)
		}
		sawRealDifference := false
		for i := range whole {
			if math.Abs(float64(whole[i]-naive[i])) > 1e-3 {
				sawRealDifference = true
				break
			}
		}
		assert.True(t, sawRealDifference)
	})
}

func Test_slaneyHzToMel(t *testing.T) {
	for name, tc := range map[string]struct{ hz, mel float64 }{
		"zero":                          {0, 0},
		"linear below 1 kHz":            {500, 7.5},
		"the 1 kHz break point":         {1000, 15},
		"logarithmic above 1 kHz":       {1000 * 6.4, 15 + 27},
		"librosa's value for 8 kHz":     {8000, 15 + math.Log(8)/(math.Log(6.4)/27)},
		"librosa's value for 200 Hz":    {200, 3},
		"a fraction of the linear step": {100.0 / 3, 0.5},
	} {
		t.Run(name, func(t *testing.T) {
			assert.InDelta(t, tc.mel, slaneyHzToMel(tc.hz), 1e-9)
		})
	}
}

func Test_slaneyMelToHz(t *testing.T) {
	t.Run("inverts slaneyHzToMel on both sides of the break", func(t *testing.T) {
		for _, hz := range []float64{0, 60, 999, 1000, 1001, 4000, 8000} {
			assert.InDeltaf(t, hz, slaneyMelToHz(slaneyHzToMel(hz)), 1e-9, "hz %v", hz)
		}
	})

	t.Run("the break point maps to 1 kHz", func(t *testing.T) {
		assert.InDelta(t, 1000.0, slaneyMelToHz(15), 1e-9)
	})
}

func TestAudioProcessor_centerLead(t *testing.T) {
	for name, tc := range map[string]struct{ nfft, win, want int }{
		"NeMo's 25 ms window in a 512 point FFT": {512, 400, 200},
		"a window as long as the FFT":            {512, 512, 256},
		"an odd padding rounds like torch":       {512, 399, 200},
	} {
		t.Run(name, func(t *testing.T) {
			ap := NewAudioProcessor(16000, 16, tc.nfft, 160)
			ap.WinLength = tc.win
			assert.Equal(t, tc.want, ap.centerLead())
		})
	}
}

func TestAudioProcessor_melFrames(t *testing.T) {
	ap := newProcessor(t, 16000, 16, 512, 160)
	ap.Normalize = false

	t.Run("an offset start equals the frames of the shifted signal", func(t *testing.T) {
		sig := noise(4, 3000, 0.3)
		whole, err := ap.melFrames(sig, 0, 10, 1, false)
		require.NoError(t, err)
		// the first sample of sig[160:] has a predecessor, so start 0 of the
		// shifted signal is not the same pre-emphasis: compare with start 160
		shifted, err := ap.melFrames(sig, 160, 9, 1, false)
		require.NoError(t, err)
		for m := range whole {
			assert.InDeltaSlicef(t, whole[m][1:], shifted[m], 1e-5, "mel %d", m)
		}
	})

	t.Run("windows past the end of the signal see zeros", func(t *testing.T) {
		sig := noise(5, 500, 0.3)
		// pre-emphasis ends with the signal (NeMo masks past the length): a last sample of zero makes explicit zeros agree
		sig[len(sig)-1] = 0
		got, err := ap.melFrames(sig, 0, 3, 1, false)
		require.NoError(t, err)
		padded, err := ap.melFrames(append(append([]float32(nil), sig...), make([]float32, 600)...), 0, 3, 1, false)
		require.NoError(t, err)
		assert.LessOrEqual(t, maxMelDiff(padded, got), 1e-5)
	})

	t.Run("a gain scales the signal before pre-emphasis", func(t *testing.T) {
		sig := noise(6, 2000, 0.1)
		scaled := make([]float32, len(sig))
		for i, v := range sig {
			scaled[i] = 2 * v
		}
		want, err := ap.melFrames(scaled, 0, 8, 1, false)
		require.NoError(t, err)
		got, err := ap.melFrames(sig, 0, 8, 2, false)
		require.NoError(t, err)
		assert.LessOrEqual(t, maxMelDiff(want, got), 1e-4)
	})

	t.Run("returns NMels rows of numFrames frames", func(t *testing.T) {
		got, err := ap.melFrames(noise(7, 1000, 0.3), 0, 4, 1, false)
		require.NoError(t, err)
		require.Len(t, got, 16)
		assert.Len(t, got[0], 4)
	})
}
