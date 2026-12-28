package vlm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// Audio front end of Gemma 4 (Gemma4AudioFeatureExtractor, shared by the chat
// models and EmbeddingGemma 2): semicausal-padded 20 ms / 10 ms periodic-Hann
// STFT, magnitude spectrum, HTK mel filterbank, log(mel + floor).
//
// All per-clip math runs on the device through ONE path that works on every
// backend (no backend-specific STFT kernel needed): the windowed real DFT is a
// matmul of the frame matrix with a constant basis (Hann window folded in), the
// magnitude is sqrt(re*re + im*im) from the elementwise ops, the mel projection
// is a second matmul with the constant filterbank, and the log is the
// LogEpsilon op. The host only lays the PCM out as overlapping frames (a copy
// with zero padding, no arithmetic) and builds the constant tables once when
// the encoder is created, exactly like the weights.

const (
	gemma4AudioSampleRate = 16000
	gemma4AudioFrameLen   = 320
	gemma4AudioHop        = 160
	gemma4AudioFFT        = 512
	gemma4AudioBins       = gemma4AudioFFT/2 + 1
	Gemma4AudioMelBins    = 128
	gemma4AudioMelFloor   = 1e-3
	gemma4AudioMaxSamples = 480000 // feature extractor max_length (30 s)
)

// gemma4AudioNumFrames returns the number of VALID mel frames for numSamples
// samples at 16 kHz: a frame is valid only when every sample of its analysis
// window is real audio (the extractor's frame-aware attention mask).
func gemma4AudioNumFrames(numSamples int) int {
	if numSamples > gemma4AudioMaxSamples {
		numSamples = gemma4AudioMaxSamples
	}
	// valid iff i*hop + frame_length/2 < numSamples
	if numSamples <= gemma4AudioFrameLen/2 {
		return 0
	}
	return (numSamples-gemma4AudioFrameLen/2-1)/gemma4AudioHop + 1
}

// gemma4AudioSoftTokens is the number of soft tokens the tower emits for nf
// valid mel frames: two stride-2 (k3, p1) subsamplings of the mask.
func gemma4AudioSoftTokens(nf int) int {
	t := nf
	for i := 0; i < 2; i++ {
		t = (t + 1) / 2
	}
	return t
}

// buildTables creates the constant front-end tables of the encoder on the device with the platform table ops (HannWindow, DftBasis,
// MelFilterBank, SinCosTable), recorded into one program that runs once at load. The host float64 originals live on as the oracles of
// gemma4AudioMelOracle_test.go.
func (a *Gemma4AudioEncoder) buildTables(hidden int) error {
	if hidden < 2 || hidden%2 != 0 {
		return fmt.Errorf("gemma4 audio: hidden width %d must be even for the positional table", hidden)
	}
	ctx := backend.DriverContext{Driver: a.drv, Stream: a.stream}
	alloc := func(floats int) (backend.DevicePtr, error) {
		p, err := a.drv.Alloc(int64(floats) * 4)
		if err != nil {
			return nil, err
		}
		a.owned = append(a.owned, p)
		return p, nil
	}
	nPos := a.numRelPositions()
	nTs := hidden / 2
	pos := make([]float32, nPos) // position values nPos-1 ... 0
	for r := range pos {
		pos[r] = float32(nPos - 1 - r)
	}
	dPos, err := backend.AllocSlice(a.drv, pos)
	if err != nil {
		return err
	}
	defer func() { _ = a.drv.Free(dPos) }()
	dWin, err := alloc(gemma4AudioFrameLen)
	if err != nil {
		return err
	}
	var errs [3]error
	if a.posenc, errs[0] = alloc(nPos * hidden); errs[0] != nil {
		return errs[0]
	}
	if a.melCos, errs[1] = alloc(gemma4AudioBins * gemma4AudioFrameLen); errs[1] != nil {
		return errs[1]
	}
	if a.melSin, errs[2] = alloc(gemma4AudioBins * gemma4AudioFrameLen); errs[2] != nil {
		return errs[2]
	}
	if a.melBank, err = alloc(Gemma4AudioMelBins * gemma4AudioBins); err != nil {
		return err
	}
	inc := float32(1)
	if nTs > 2 {
		inc = float32(nTs - 1)
	}
	p := prog.NewPlan(a.eng, ctx)
	p.SinCosTable(a.posenc, dPos, dPos, nPos, nTs, backend.SINCOS_SIN_COS, 10000, inc)
	p.Call("HannWindow", dWin, gemma4AudioFrameLen, float32(gemma4AudioFrameLen))
	p.Call("DftBasis", dWin, a.melCos, a.melSin, gemma4AudioBins, gemma4AudioFrameLen, gemma4AudioFFT)
	p.Call("MelFilterBank", a.melBank, gemma4AudioBins, Gemma4AudioMelBins, float32(0), float32(8000), gemma4AudioSampleRate)
	if err := p.RunOnce(); err != nil {
		return fmt.Errorf("gemma4 audio: front-end tables: %w", err)
	}
	return nil
}

// gemma4AudioFrames lays pcm out as the [nf][gemma4AudioFrameLen] frame matrix
// of the semicausal STFT: frame i starts at sample i*hop - frameLen/2, samples
// outside the clip are zero. Pure data layout (copies, no arithmetic).
func gemma4AudioFrames(pcm []float32, nf int) []float32 {
	frames := make([]float32, nf*gemma4AudioFrameLen)
	pad := gemma4AudioFrameLen / 2
	for i := 0; i < nf; i++ {
		start := i*gemma4AudioHop - pad
		dstLo, srcLo := 0, start
		if srcLo < 0 {
			dstLo, srcLo = -srcLo, 0
		}
		srcHi := min(start+gemma4AudioFrameLen, len(pcm))
		if srcLo < srcHi {
			copy(frames[i*gemma4AudioFrameLen+dstLo:(i+1)*gemma4AudioFrameLen], pcm[srcLo:srcHi])
		}
	}
	return frames
}

// recMel records the log-mel features of nf frames (the [nf][gemma4AudioFrameLen] matrix dFrames) and returns the
// [nf][Gemma4AudioMelBins] buffer.
func (a *Gemma4AudioEncoder) recMel(p *prog.Plan, dFrames backend.DevicePtr, nf int) backend.DevicePtr {
	nb := nf * gemma4AudioBins
	dRe := p.Scratch(int64(nb) * 4)
	dIm := p.Scratch(int64(nb) * 4)
	dMel := p.Scratch(int64(nf*Gemma4AudioMelBins) * 4)
	// real and imaginary part of the windowed DFT: [nf, bins] = frames . basis^T
	p.MatMul(dFrames, a.melCos, dRe, nf, gemma4AudioBins, gemma4AudioFrameLen, false, true)
	p.MatMul(dFrames, a.melSin, dIm, nf, gemma4AudioBins, gemma4AudioFrameLen, false, true)
	// magnitude = sqrt(re^2 + im^2)
	p.Mul(dRe, dRe, dRe, nb)
	p.Mul(dIm, dIm, dIm, nb)
	p.Add(dRe, dIm, dRe, nb)
	p.Call("Sqrt", dRe, dRe, nb)
	// mel projection and log: [nf, mels] = mag . bank^T, ln(. + floor)
	p.MatMul(dRe, a.melBank, dMel, nf, Gemma4AudioMelBins, gemma4AudioBins, false, true)
	p.LogEpsilon(dMel, dMel, nf*Gemma4AudioMelBins, gemma4AudioMelFloor)
	return dMel
}

type g4melKey struct{ nf int }

type g4melAux struct{ frames, out backend.DevicePtr }

// Mel computes the log-mel features for pcm (any sample rate; resampled to
// 16 kHz first, linear, on the device) on the device and returns them as
// [numFrames*Gemma4AudioMelBins] row-major together with the number of valid
// frames. Audio longer than 30 s is truncated like the HF extractor. EncodeRaw
// keeps the features on the device; this host copy is for inspection and tests.
func (a *Gemma4AudioEncoder) Mel(pcm []float32, sampleRate int) ([]float32, int, error) {
	pcm, err := a.prepare(pcm, sampleRate)
	if err != nil {
		return nil, 0, err
	}
	nf := gemma4AudioNumFrames(len(pcm))
	if nf == 0 {
		return nil, 0, nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.melProgs == nil {
		a.melProgs = prog.NewCache[g4melKey](8)
	}
	c, err := a.melProgs.GetOr(g4melKey{nf}, func() (*prog.Compiled, error) {
		p := prog.NewPlan(a.eng, backend.DriverContext{Driver: a.drv, Stream: a.stream})
		aux := &g4melAux{frames: p.Input(int64(nf*gemma4AudioFrameLen) * 4), out: p.Input(int64(nf*Gemma4AudioMelBins) * 4)}
		mel := a.recMel(p, aux.frames, nf)
		p.Copy(mel, aux.out, int64(nf*Gemma4AudioMelBins)*4)
		c, err := p.Build()
		if err != nil {
			return nil, err
		}
		c.Aux = aux
		return c, nil
	})
	if err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: mel program: %w", err)
	}
	aux := c.Aux.(*g4melAux)
	if err := a.drv.MemcpyH2D(c.Ptr(aux.frames), core.Float32ToBytes(gemma4AudioFrames(pcm, nf))); err != nil {
		return nil, 0, err
	}
	if err := c.Run(); err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: mel: %w", err)
	}
	out := make([]float32, nf*Gemma4AudioMelBins)
	if err := backend.ReadSlice(a.drv, c.Ptr(aux.out), out); err != nil {
		return nil, 0, fmt.Errorf("gemma4 audio: mel download: %w", err)
	}
	return out, nf, nil
}
