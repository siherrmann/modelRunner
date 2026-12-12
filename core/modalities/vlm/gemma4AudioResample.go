package vlm

import (
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/media/audio"
)

// resample converts pcm from fromRate to 16 kHz on the device with the shared
// media/audio GPU resampler and returns the host copy (the framing of the mel
// stage is a host layout step).
func (a *Gemma4AudioEncoder) resample(pcm []float32, fromRate int) ([]float32, error) {
	// anything past the 30 s the extractor keeps is never used
	maxIn := int(float64(gemma4AudioMaxSamples) * float64(fromRate) / float64(gemma4AudioSampleRate))
	if len(pcm) > maxIn+1 {
		pcm = pcm[:maxIn+1]
	}
	return audio.Resample(backend.DriverContext{Driver: a.drv, Stream: a.stream}, a.eng, pcm, fromRate, gemma4AudioSampleRate)
}

// prepare brings pcm to the extractor input: 16 kHz (GPU linear resampling for
// any other rate) and at most 30 s.
func (a *Gemma4AudioEncoder) prepare(pcm []float32, sampleRate int) ([]float32, error) {
	if sampleRate > 0 && sampleRate != gemma4AudioSampleRate {
		var err error
		if pcm, err = a.resample(pcm, sampleRate); err != nil {
			return nil, err
		}
	}
	if len(pcm) > gemma4AudioMaxSamples {
		pcm = pcm[:gemma4AudioMaxSamples]
	}
	return pcm, nil
}
