package audio

import (
	"context"
	"fmt"
	"math"
	"runtime"

	"github.com/siherrmann/gpuer/backend"
)

// AudioProcessor is the log-mel front end of the speech encoders: NeMo's
// FilterbankFeatures in inference mode (no dither), so a checkpoint sees the
// features it was trained on. A frame is centred on its hop (torch.stft
// center=True, zero padded), the window sits in the middle of the NFFT
// samples, the power spectrum |X|^2 goes through the filterbank, the log adds
// NeMo's guard 2^-24 and, with Normalize, every mel channel is normalised over
// the utterance. Of the 1+n/HopLength STFT frames the first n/HopLength are
// returned: NeMo (since 2.5) counts the last, mostly padded frame as invalid
// and masks it out of the encoder.
type AudioProcessor struct {
	SampleRate    int
	NMels         int
	NFFT          int
	WinLength     int
	HopLength     int
	Window        []float32
	MelFilterbank [][]float32 // [NMels][NFFT/2 + 1]

	// Preemphasis applies x[n] -= Preemphasis*x[n-1] (x[0] unchanged) before
	// the STFT; NeMo's default is 0.97, zero turns it off.
	Preemphasis float32

	// WindowPeriodic selects a periodic Hann window (phase divided by
	// WinLength) instead of the symmetric one (divided by WinLength-1) that is
	// NeMo's default (periodic_window=False).
	WindowPeriodic bool

	// Normalize is NeMo's normalize="per_feature": every mel channel gets mean
	// 0 and is divided by its unbiased standard deviation plus 1e-5 over the
	// utterance's frames. False is normalize="NA": the raw log-mel energy,
	// which some checkpoints are trained on (see the modality's
	// PeekPreprocessor, which reads asr.preprocessor.normalize).
	Normalize bool

	// Compand, when true, runs the raw input waveform through Compress
	// (its own doc comment has the DSP details and defaults) before
	// RMSNormalizeTarget -- see RMSNormalizeTarget's own doc comment for
	// why a single fixed target alone, applied to wildly different real
	// recordings, kept being either too timid or catastrophically wrong
	// depending on THAT recording's own peak-to-RMS ratio. Compressing
	// first taps down loud peaks relative to the recording's own typical
	// level BEFORE the level target is applied, so different recordings'
	// dynamic ranges land in a much more similar place going into
	// RMSNormalizeTarget -- the fixed target then has a far easier, less
	// recording-specific job, rather than being solely responsible for
	// simultaneously fixing both "too quiet overall" and "too spiky"
	// with one number. False (the default) skips this and keeps this
	// processor's original behavior; see engine.go's call site for when
	// this is actually turned on.
	Compand bool

	// RMSNormalizeTarget, when nonzero, rescales the raw input waveform so
	// its ROOT-MEAN-SQUARE (average) level reaches this value before any
	// other processing (Preemphasis, windowing, FFT) -- e.g. 0.2. Samples
	// that would then exceed [-1,1] are clamped (hard-clipped) rather
	// than backing the gain off to avoid it -- see below for why that
	// trade is the right one for this specific purpose. Zero (the
	// default) disables this and keeps whatever level the input already
	// has, this processor's original behavior.
	//
	// This matters specifically for a checkpoint trained with
	// Normalize=false ("NA"/no per-utterance feature normalization, see
	// Normalize's own doc comment): with no statistical renormalization
	// downstream, the RAW log-mel values the model sees are a direct
	// function of the input's absolute loudness. A studio-mastered
	// reference clip decodes correctly; the same speech captured from a
	// real microphone -- even through the browser's own AGC, which
	// targets a much more conservative level -- routinely decodes to
	// nothing at all: the RNNT joint confidently picks <blank> at every
	// single frame, never once emitting a real token, even though a
	// human listener finds the recording perfectly clear (verified
	// against nvidia/nemotron-3.5-asr-streaming-0.6b and several real
	// coder bug reports).
	//
	// An earlier version of this field normalized to a target PEAK
	// instead of RMS, and that measurably helped -- but a real recording
	// with an uneven envelope (one loud consonant or breath dominating an
	// otherwise much quieter voice, an entirely ordinary thing for a real
	// mic to capture) still failed under it: peak normalization scales
	// the WHOLE clip by that one loud instant, so the rest of the actual
	// speech ends up proportionally just as quiet as before, relative to
	// what the model expects. Targeting RMS instead -- the recording's
	// TYPICAL level, not its loudest instant -- fixed that clip outright,
	// and also measurably improved accuracy on the already-working
	// reference clip (a name transcribed as "Minchis" at peak
	// normalization came out correctly as "Memphis" at RMS
	// normalization). The resulting clipping on loud instants was not
	// just harmless but apparently beside the point: every RMS target
	// tried from 0.15 up through 0.25 decoded real, coherent text on
	// BOTH of the two clips tested at the time, including ones that
	// hard-clipped the loudest moments to exactly ±1.0, while every
	// peak-target tried (which by definition never clips) did not fix
	// the failing clip at all.
	//
	// That two-clip result was misleadingly comfortable, though: a
	// THIRD real recording, swept the same way afterward, came back
	// completely EMPTY at 0.17 and above (including 0.20, this
	// field's default at the time) and ALSO empty at 0.12 and below --
	// only roughly 0.13-0.16 produced real text on all three known
	// recordings. The "safe range" one or two clips suggest is not
	// necessarily the range that's actually safe -- see engine.go's own
	// PeekPreprocessorNormalize call site for the current default and
	// its own up-to-date reasoning; don't treat the range in this
	// comment as still current without re-sweeping against real audio.
	RMSNormalizeTarget float32

	// RMSBoostOnly restricts RMSNormalizeTarget to amplification: audio already
	// at or above the target level is left untouched (measured on LibriSpeech:
	// attenuating normal/loud audio costs ~0.7 WER points for nothing, while
	// boosting quiet audio is what rescues a level-sensitive normalize=NA
	// checkpoint).
	RMSBoostOnly bool

	// gpu is the device engine the whole feature extraction runs on: sample
	// rate conversion, RMS gain, pre-emphasis, the windowed DFT (framing folded
	// into matmuls with a constant basis, no STFT kernel needed), the power
	// spectrum, the mel projection, the log and the per-channel normalisation.
	// The host only lays the PCM out in a padded buffer and builds the small
	// constant tables (DFT basis, filterbank, ones vectors), exactly like model
	// weights. Process needs it (UseGPU); the CPU engine is a valid choice and
	// is what the unit tests use. There is no host fallback.
	gpu    backend.MathEngine
	gpuCtx backend.DriverContext

	// compiled front-end programs (melProgram, sumSquares), by input length
	melProgs map[melKey]*melProg
	melOrder []melKey
	sumProgs map[int]*sumProg
}

// nemoLogZeroGuard is NeMo's log_zero_guard_value with log_zero_guard_type
// "add": the log-mel step is log(energy + 2^-24), so silence stays finite
// without flattening quiet bins the way a clamp would.
const nemoLogZeroGuard = 1.0 / (1 << 24)

// nemoStdGuard is the constant NeMo's per_feature normalisation adds to the
// standard deviation (after the square root) so a constant channel does not
// divide by zero.
const nemoStdGuard = 1e-5

// UseGPU sets the engine and the driver context the front end runs on.
func (ap *AudioProcessor) UseGPU(eng backend.MathEngine, ctx backend.DriverContext) {
	ap.gpu = eng
	ap.gpuCtx = ctx
}

// GPUEnabled reports whether UseGPU set an engine with a driver.
func (ap *AudioProcessor) GPUEnabled() bool { return ap.gpu != nil && ap.gpuCtx.Driver != nil }

// NewAudioProcessor returns a front end with NeMo FilterbankFeatures' defaults
// for the given rates and sizes (a non-positive value takes 16 kHz, 80 mels, a
// 512 point FFT and a 160 sample hop): a 400 sample symmetric Hann window,
// pre-emphasis 0.97, per-feature normalisation and librosa's Slaney mel
// filterbank. A checkpoint that stores its own filterbank or window sets them
// with SetPrecomputedFBAndWindow.
func NewAudioProcessor(sampleRate, nMels, nFFT, hopLength int) *AudioProcessor {
	if sampleRate <= 0 {
		sampleRate = 16000
	}
	if nMels <= 0 {
		nMels = 80
	}
	winLength := 400
	if nFFT <= 0 || nFFT < winLength {
		nFFT = 512
	}
	if hopLength <= 0 {
		hopLength = 160
	}

	ap := &AudioProcessor{
		SampleRate:  sampleRate,
		NMels:       nMels,
		NFFT:        nFFT,
		WinLength:   winLength,
		HopLength:   hopLength,
		Preemphasis: 0.97,
		Normalize:   true,
	}
	ap.initWindow()
	ap.initMelFilterbank()
	return ap
}

// SetPrecomputedFBAndWindow replaces the filterbank and the window with the
// ones a checkpoint stores (nil keeps the current one) and drops the programs
// compiled with the old ones.
func (ap *AudioProcessor) SetPrecomputedFBAndWindow(fb [][]float32, window []float32) {
	ap.ReleasePrograms()
	if len(fb) > 0 {
		ap.NMels = len(fb)
		ap.MelFilterbank = fb
	}
	if len(window) > 0 {
		ap.WinLength = len(window)
		ap.Window = window
	}
}

// SetWindowPeriodic rebuilds the Hann window as periodic or symmetric and drops
// the programs compiled with the old one.
func (ap *AudioProcessor) SetWindowPeriodic(periodic bool) {
	ap.ReleasePrograms()
	ap.WindowPeriodic = periodic
	ap.initWindow()
}

func (ap *AudioProcessor) initWindow() {
	ap.Window = make([]float32, ap.WinLength)
	denom := float64(ap.WinLength)
	if !ap.WindowPeriodic && ap.WinLength > 1 {
		denom = float64(ap.WinLength - 1)
	}
	for i := 0; i < ap.WinLength; i++ {
		ap.Window[i] = float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/denom)))
	}
}

// slaneyHzToMel is librosa's hz_to_mel with htk=False: linear below 1 kHz, logarithmic above.
func slaneyHzToMel(hz float64) float64 {
	const fSp = 200.0 / 3
	const minLogHz, minLogMel = 1000.0, 1000.0 / fSp
	logStep := math.Log(6.4) / 27.0
	if hz >= minLogHz {
		return minLogMel + math.Log(hz/minLogHz)/logStep
	}
	return hz / fSp
}

// slaneyMelToHz is the inverse of slaneyHzToMel (librosa's mel_to_hz with htk=False).
func slaneyMelToHz(mel float64) float64 {
	const fSp = 200.0 / 3
	const minLogHz, minLogMel = 1000.0, 1000.0 / fSp
	logStep := math.Log(6.4) / 27.0
	if mel >= minLogMel {
		return minLogHz * math.Exp(logStep*(mel-minLogMel))
	}
	return fSp * mel
}

// initMelFilterbank builds librosa.filters.mel(sr, n_fft, n_mels, fmin=0,
// fmax=sr/2, htk=False, norm="slaney"), the filterbank NeMo computes: triangles
// on the Slaney mel scale, each scaled to unit area by 2/(upper-lower Hz).
func (ap *AudioProcessor) initMelFilterbank() {
	numBins := ap.NFFT/2 + 1
	ap.MelFilterbank = make([][]float32, ap.NMels)
	for i := range ap.MelFilterbank {
		ap.MelFilterbank[i] = make([]float32, numBins)
	}

	maxHz := float64(ap.SampleRate) / 2.0
	minMel, maxMel := slaneyHzToMel(0), slaneyHzToMel(maxHz)
	melHz := make([]float64, ap.NMels+2)
	for i := range melHz {
		melHz[i] = slaneyMelToHz(minMel + float64(i)*(maxMel-minMel)/float64(ap.NMels+1))
	}

	for m := 0; m < ap.NMels; m++ {
		lowerHz, centerHz, upperHz := melHz[m], melHz[m+1], melHz[m+2]
		enorm := 2.0 / (upperHz - lowerHz)
		for k := 0; k < numBins; k++ {
			freq := float64(k) * maxHz / float64(numBins-1)
			lower := (freq - lowerHz) / (centerHz - lowerHz)
			upper := (upperHz - freq) / (upperHz - centerHz)
			ap.MelFilterbank[m][k] = float32(max(0, min(lower, upper)) * enorm)
		}
	}
}

// TODO: add comment
func RMSGain(pcm []float32, target float32) float32 {
	rms := RMS(pcm)
	if rms == 0 {
		return 0
	}
	return target / rms
}

// TODO: add comment
func RMS(pcm []float32) float32 {
	if len(pcm) == 0 {
		return 0
	}
	var sumSq float64
	for _, v := range pcm {
		sumSq += float64(v) * float64(v)
	}
	return float32(math.Sqrt(sumSq / float64(len(pcm))))
}

// TODO: add comment
func ApplyGain(pcm []float32, gain float32) []float32 {
	scaled := make([]float32, len(pcm))
	for i, v := range pcm {
		s := v * gain
		if s > 1 {
			s = 1
		} else if s < -1 {
			s = -1
		}
		scaled[i] = s
	}
	return scaled
}

// TODO: add comment
func RMSNormalize(pcm []float32, target float32) []float32 {
	gain := RMSGain(pcm, target)
	if gain == 0 {
		return pcm
	}
	return ApplyGain(pcm, gain)
}

// CompressorParams configures Compress's feedforward dynamic-range
// compressor. A zero-value field falls back to
// DefaultCompressorParams's value for that field wherever Compress is
// called via AudioProcessor.Compand -- most callers should just pass
// CompressorParams{} and get the documented defaults; the individual
// fields exist mainly so a test can probe specific, deliberately
// different behavior.
type CompressorParams struct {
	// ThresholdDB is the level (dBFS, i.e. relative to a full-scale
	// sample of 1.0) above which gain reduction begins.
	ThresholdDB float32
	// Ratio is how many dB the input must rise above ThresholdDB for the
	// output to rise 1 dB, e.g. 4 means a 4:1 ratio.
	Ratio float32
	// KneeDB is the width (in dB, centered on ThresholdDB) over which
	// the transition from no compression to full-ratio compression is
	// smoothed, rather than kinking sharply at the threshold.
	KneeDB float32
	// AttackMs/ReleaseMs are the envelope follower's time constants: how
	// quickly the tracked level rises to meet a sudden loud sample
	// (attack) versus how slowly it falls after the level drops back
	// down (release). Fast attack catches transients before they clip;
	// slow release avoids audibly "pumping" the level up and down
	// between individual words.
	AttackMs  float32
	ReleaseMs float32
}

// TODO: add comment
func DefaultCompressorParams() CompressorParams {
	return CompressorParams{
		ThresholdDB: -12,
		Ratio:       4,
		KneeDB:      6,
		AttackMs:    5,
		ReleaseMs:   50,
	}
}

func (p CompressorParams) withDefaults() CompressorParams {
	d := DefaultCompressorParams()
	if p.ThresholdDB == 0 {
		p.ThresholdDB = d.ThresholdDB
	}
	if p.Ratio == 0 {
		p.Ratio = d.Ratio
	}
	if p.KneeDB == 0 {
		p.KneeDB = d.KneeDB
	}
	if p.AttackMs == 0 {
		p.AttackMs = d.AttackMs
	}
	if p.ReleaseMs == 0 {
		p.ReleaseMs = d.ReleaseMs
	}
	return p
}

// compressorFloor is the smallest magnitude Compress's envelope follower
// will convert to dB -- avoids log10(0) = -Inf for exact digital silence,
// clamping instead to a level (-180 dBFS) far below anything audible or
// representable in a normal recording's noise floor.

// TODO: add comment
func Compress(pcm []float32, sampleRate int, params CompressorParams) []float32 {
	return NewCompressorState().Process(pcm, sampleRate, params)
}

// CompressorState carries a Compress-equivalent compressor's envelope
// across multiple Process calls, for a caller that feeds audio
// incrementally (e.g. one streaming session's successive chunks) rather
// than a whole clip at once -- see Compress's own doc comment for why
// that continuity matters. Each session/recording needs its own
// CompressorState; it is not safe to share or reuse across recordings.
type CompressorState struct {
	envelopeDB float32
	started    bool
}

// TODO: add comment
func NewCompressorState() *CompressorState {
	return &CompressorState{}
}

// TODO: add comment
func (s *CompressorState) Process(pcm []float32, sampleRate int, params CompressorParams) []float32 {
	const compressorFloor = 1e-9
	if len(pcm) == 0 || sampleRate <= 0 {
		return pcm
	}
	p := params.withDefaults()
	if !s.started {
		s.envelopeDB = -180
		s.started = true
	}

	attackCoeff := float32(math.Exp(-1.0 / (float64(p.AttackMs) / 1000 * float64(sampleRate))))
	releaseCoeff := float32(math.Exp(-1.0 / (float64(p.ReleaseMs) / 1000 * float64(sampleRate))))

	out := make([]float32, len(pcm))
	envelopeDB := s.envelopeDB
	for i, v := range pcm {
		abs := v
		if abs < 0 {
			abs = -abs
		}
		if abs < compressorFloor {
			abs = compressorFloor
		}
		levelDB := float32(20 * math.Log10(float64(abs)))

		if levelDB > envelopeDB {
			envelopeDB = attackCoeff*envelopeDB + (1-attackCoeff)*levelDB
		} else {
			envelopeDB = releaseCoeff*envelopeDB + (1-releaseCoeff)*levelDB
		}

		var reductionDB float32
		delta := envelopeDB - p.ThresholdDB
		switch {
		case 2*delta < -p.KneeDB:
			reductionDB = 0
		case 2*delta > p.KneeDB:
			reductionDB = delta/p.Ratio - delta
		default:
			knee := delta + p.KneeDB/2
			reductionDB = ((1/p.Ratio - 1) * knee * knee) / (2 * p.KneeDB)
		}

		gain := float32(math.Pow(10, float64(reductionDB)/20))
		out[i] = v * gain
	}
	s.envelopeDB = envelopeDB
	return out
}

// reduceCols is the row width of the two-stage device sum used for the RMS
// measurement; every device PCM buffer is padded to a multiple of it.
const reduceCols = 1024

func ceilTo(n, multiple int) int { return (n + multiple - 1) / multiple * multiple }

// Process turns audio into the [NMels][frames] log-mel matrix the encoders
// consume. input is []float32 PCM already at SampleRate, or the path of a WAV or
// MP3 file (decoded at its own rate and brought to SampleRate on the device).
// All numeric work runs on the device behind UseGPU; see logMel.
func (ap *AudioProcessor) Process(ctx context.Context, input any) (any, error) {
	var pcm []float32

	switch v := input.(type) {
	case string:
		samples, rate, err := ReadAudioFile(v)
		if err != nil {
			return nil, fmt.Errorf("failed to read audio file %s: %w", v, err)
		}
		if rate != ap.SampleRate && len(samples) > 0 {
			if !ap.GPUEnabled() {
				return nil, fmt.Errorf("audio: resampling %d -> %d Hz needs a device engine (UseGPU)", rate, ap.SampleRate)
			}
			if samples, err = Resample(ap.gpuCtx, ap.gpu, samples, rate, ap.SampleRate); err != nil {
				return nil, err
			}
		}
		pcm = samples
	case []float32:
		pcm = v
	default:
		return nil, fmt.Errorf("expected []float32 or WAV filepath string for audio input, got %T", input)
	}

	if len(pcm) == 0 {
		return nil, fmt.Errorf("audio PCM buffer is empty")
	}
	if !ap.GPUEnabled() {
		return nil, fmt.Errorf("audio: the log-mel front end runs on the device; call UseGPU first")
	}

	if ap.Compand {
		pcm = Compress(pcm, ap.SampleRate, CompressorParams{})
	}
	return ap.logMel(pcm)
}

// centerLead is how many zeros precede the signal so that a frame's window
// starts at sample f*HopLength of the padded signal: torch.stft(center=True)
// pads NFFT/2 samples on the left and places the window (NFFT-WinLength)/2
// samples into each NFFT long frame.
func (ap *AudioProcessor) centerLead() int {
	return ap.NFFT/2 - (ap.NFFT-ap.WinLength)/2
}

// logMel computes the [NMels][n/HopLength] log-mel matrix of pcm on the device
// with NeMo's centred framing: the signal is laid out behind centerLead zeros
// and frame f covers WinLength samples from f*HopLength.
func (ap *AudioProcessor) logMel(pcm []float32) ([][]float32, error) {
	numFrames := len(pcm) / ap.HopLength
	if numFrames == 0 {
		return nil, fmt.Errorf("audio: %d samples are shorter than one hop of %d", len(pcm), ap.HopLength)
	}
	lead := ap.centerLead()
	sig := make([]float32, lead+len(pcm))
	copy(sig[lead:], pcm)

	gain := float32(1)
	if ap.RMSNormalizeTarget != 0 {
		g, err := ap.rmsGain(sig, len(pcm))
		if err != nil {
			return nil, err
		}
		gain = g
	}
	return ap.melFrames(sig, 0, numFrames, gain, ap.Normalize)
}

// rmsGain measures the RMS of the n signal samples in sig on the device and
// returns the gain RMSNormalizeTarget asks for, or 1 when there is nothing to
// change (silence, or loud audio with RMSBoostOnly).
func (ap *AudioProcessor) rmsGain(sig []float32, n int) (float32, error) {
	host := make([]float32, ceilTo(len(sig), reduceCols))
	copy(host, sig)
	sum, err := ap.sumSquares(host)
	if err != nil {
		return 0, fmt.Errorf("audio: rms reduction: %w", err)
	}
	if sum <= 0 {
		return 1, nil
	}
	g := float32(float64(ap.RMSNormalizeTarget) / math.Sqrt(float64(sum)/float64(n)))
	if g == 0 || (ap.RMSBoostOnly && g <= 1) {
		return 1, nil
	}
	return g, nil
}

// melFrames runs the log-mel program over sig: numFrames frames, the window of
// frame f covering sig[start+f*HopLength:][:WinLength] (zeros past the end of
// sig). sig is everything pre-emphasis sees, its first sample having a zero
// predecessor; gain (clamped to [-1,1]) applies first when it is not 1.
func (ap *AudioProcessor) melFrames(sig []float32, start, numFrames int, gain float32, normalize bool) ([][]float32, error) {
	hop, win, nfft := ap.HopLength, ap.WinLength, ap.NFFT
	numBins := nfft/2 + 1
	parts := (win + hop - 1) / hop
	total := ceilTo(max(start+(numFrames+parts-1)*hop, len(sig)), reduceCols)

	host := make([]float32, total)
	copy(host, sig)
	useGain := gain != 1

	k := melKey{n: len(sig), total: total, start: start, frames: numFrames, gain: useGain, preemph: ap.Preemphasis, normalize: normalize,
		nMels: ap.NMels, nfft: ap.NFFT, hop: ap.HopLength, winLen: ap.WinLength}
	mp, err := ap.melProgram(k, numBins, parts)
	if err != nil {
		return nil, fmt.Errorf("audio: log-mel program: %w", err)
	}
	drv, stream := ap.gpuCtx.Driver, ap.gpuCtx.Stream
	if err := drv.MemcpyH2DAsync(mp.inPCM, f32ToBytes(host), stream); err != nil {
		return nil, fmt.Errorf("audio: upload PCM: %w", err)
	}
	if useGain {
		if err := drv.MemcpyH2DAsync(mp.inGain, f32ToBytes([]float32{gain}), stream); err != nil {
			return nil, fmt.Errorf("audio: upload gain: %w", err)
		}
	}
	if err := mp.prog.Launch(); err != nil {
		return nil, fmt.Errorf("audio: log-mel launch: %w", err)
	}
	if err := drv.CommitDeferred(stream); err != nil {
		return nil, fmt.Errorf("audio: log-mel commit: %w", err)
	}
	flat := make([]float32, ap.NMels*numFrames)
	if err := backend.ReadSlice(drv, mp.outMel, flat); err != nil {
		return nil, fmt.Errorf("audio: log-mel download: %w", err)
	}
	runtime.KeepAlive(host)
	melSpec := make([][]float32, ap.NMels)
	for m := range melSpec {
		melSpec[m] = flat[m*numFrames : (m+1)*numFrames : (m+1)*numFrames]
	}
	return melSpec, nil
}

// foldedMelBank returns the mel filterbank as a row-major [NMels][2*numBins]
// matrix: each filter duplicated over the re^2 and the im^2 half, so one matmul
// with the squared DFT output gives the mel energies of the power spectrum.
func (ap *AudioProcessor) foldedMelBank(numBins int) ([]float32, error) {
	if len(ap.MelFilterbank) != ap.NMels {
		return nil, fmt.Errorf("audio: filterbank has %d rows, want %d", len(ap.MelFilterbank), ap.NMels)
	}
	span := 2 * numBins
	out := make([]float32, ap.NMels*span)
	for m, row := range ap.MelFilterbank {
		if len(row) < numBins {
			return nil, fmt.Errorf("audio: filterbank row %d has %d bins, want %d", m, len(row), numBins)
		}
		for k := 0; k < numBins; k++ {
			out[m*span+k] = row[k]
			out[m*span+numBins+k] = row[k]
		}
	}
	return out, nil
}
