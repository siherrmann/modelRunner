package vlm

import "math"

// Host float64 originals of the Gemma 4 audio front-end tables: the oracles of the device table ops (HannWindow, DftBasis,
// MelFilterBank, SinCosTable) that Gemma4AudioEncoder now uses (see TestGemma4AudioEncoder_tablesMatchHostOracle).

func gemma4HTKMel(f float64) float64 { return 2595.0 * math.Log10(1.0+f/700.0) }
func gemma4HTKHz(m float64) float64  { return 700.0 * (math.Pow(10.0, m/2595.0) - 1.0) }

// gemma4MelFilters mirrors transformers.audio_utils.mel_filter_bank(norm=None,
// mel_scale="htk"): returns [numBins][numMels].
func gemma4MelFilters(numBins, numMels int, fmin, fmax float64, sr int) [][]float64 {
	melMin, melMax := gemma4HTKMel(fmin), gemma4HTKMel(fmax)
	filterFreqs := make([]float64, numMels+2)
	for i := range filterFreqs {
		filterFreqs[i] = gemma4HTKHz(melMin + (melMax-melMin)*float64(i)/float64(numMels+1))
	}
	fb := make([][]float64, numBins)
	for b := 0; b < numBins; b++ {
		fft := float64(sr/2) * float64(b) / float64(numBins-1)
		fb[b] = make([]float64, numMels)
		for m := 0; m < numMels; m++ {
			down := -(filterFreqs[m] - fft) / (filterFreqs[m+1] - filterFreqs[m])
			up := (filterFreqs[m+2] - fft) / (filterFreqs[m+2] - filterFreqs[m+1])
			fb[b][m] = math.Max(0, math.Min(down, up))
		}
	}
	return fb
}

// gemma4AudioDFTBasis returns the constant real-DFT basis of the front end as
// two row-major [gemma4AudioBins][gemma4AudioFrameLen] matrices: row k holds
// window[n]*cos(2*pi*k*n/fft) and window[n]*sin(2*pi*k*n/fft) (the sign of the
// sine part is irrelevant for the magnitude). The periodic Hann window (rounded
// to float32 like the HF extractor) is folded in, and the 320-sample frame is
// implicitly zero-padded to the 512-point FFT because n only runs to 319.
func gemma4AudioDFTBasis() (cosB, sinB []float32) {
	cosB = make([]float32, gemma4AudioBins*gemma4AudioFrameLen)
	sinB = make([]float32, gemma4AudioBins*gemma4AudioFrameLen)
	for n := 0; n < gemma4AudioFrameLen; n++ {
		win := float64(float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/float64(gemma4AudioFrameLen))))
		for k := 0; k < gemma4AudioBins; k++ {
			ang := 2 * math.Pi * float64((k*n)%gemma4AudioFFT) / float64(gemma4AudioFFT)
			cosB[k*gemma4AudioFrameLen+n] = float32(win * math.Cos(ang))
			sinB[k*gemma4AudioFrameLen+n] = float32(win * math.Sin(ang))
		}
	}
	return cosB, sinB
}

// gemma4AudioMelBankT returns the HTK mel filterbank transposed to row-major
// [Gemma4AudioMelBins][gemma4AudioBins], the weight layout of the mel matmul.
func gemma4AudioMelBankT() []float32 {
	fb := gemma4MelFilters(gemma4AudioBins, Gemma4AudioMelBins, 0, 8000, gemma4AudioSampleRate)
	out := make([]float32, Gemma4AudioMelBins*gemma4AudioBins)
	for b := 0; b < gemma4AudioBins; b++ {
		for m := 0; m < Gemma4AudioMelBins; m++ {
			out[m*gemma4AudioBins+b] = float32(fb[b][m])
		}
	}
	return out
}

// gemma4PosEncOracle is the sinusoidal relative positional table the encoder built on the host.
func gemma4PosEncOracle(nPos, hidden int) []float32 {
	nTs := hidden / 2
	inc := math.Log(10000.0) / math.Max(float64(nTs-1), 1)
	pe := make([]float32, nPos*hidden)
	for r := 0; r < nPos; r++ {
		pv := float64(nPos - 1 - r)
		for t := 0; t < nTs; t++ {
			ang := pv * math.Exp(-float64(t)*inc)
			pe[r*hidden+t] = float32(math.Sin(ang))
			pe[r*hidden+nTs+t] = float32(math.Cos(ang))
		}
	}
	return pe
}
