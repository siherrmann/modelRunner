package audio

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/require"
)

// createCustomWAV builds a canonical 44-byte-header WAV file in memory.
func createCustomWAV(sampleRate uint32, numChannels uint16, bitsPerSample uint16, audioFormat uint16, samples []float32) []byte {
	var buf bytes.Buffer
	bytesPerSample := int(bitsPerSample / 8)
	dataSize := uint32(len(samples) * bytesPerSample)

	buf.WriteString("RIFF")
	binary.Write(&buf, binary.LittleEndian, uint32(36+dataSize))
	buf.WriteString("WAVE")

	buf.WriteString("fmt ")
	binary.Write(&buf, binary.LittleEndian, uint32(16))
	binary.Write(&buf, binary.LittleEndian, audioFormat)
	binary.Write(&buf, binary.LittleEndian, numChannels)
	binary.Write(&buf, binary.LittleEndian, sampleRate)
	binary.Write(&buf, binary.LittleEndian, sampleRate*uint32(numChannels)*uint32(bytesPerSample))
	binary.Write(&buf, binary.LittleEndian, uint16(int(numChannels)*bytesPerSample))
	binary.Write(&buf, binary.LittleEndian, bitsPerSample)

	buf.WriteString("data")
	binary.Write(&buf, binary.LittleEndian, dataSize)

	for _, s := range samples {
		switch bitsPerSample {
		case 8:
			val := byte(int(s*127.0) + 128)
			buf.WriteByte(val)
		case 16:
			val := int16(s * 32767.0)
			binary.Write(&buf, binary.LittleEndian, val)
		case 24:
			val := int32(s * 8388607.0)
			buf.Write([]byte{byte(val), byte(val >> 8), byte(val >> 16)})
		case 32:
			if audioFormat == 3 {
				binary.Write(&buf, binary.LittleEndian, s)
			} else {
				val := int32(s * 2147483647.0)
				binary.Write(&buf, binary.LittleEndian, val)
			}
		}
	}

	return buf.Bytes()
}

// failingWriter fails on the n-th Write call (1-based).
type failingWriter struct {
	failOn int
	calls  int
}

func (w *failingWriter) Write(p []byte) (int, error) {
	w.calls++
	if w.calls == w.failOn {
		return 0, errors.New("disk full")
	}
	return len(p), nil
}

// newCPUEngine returns the CPU reference engine and a driver context with a stream.
func newCPUEngine(t *testing.T) (backend.MathEngine, backend.DriverContext) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { g.Close() })
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { g.Driver.DestroyStream(stream) })
	return g.Engine, backend.DriverContext{Driver: g.Driver, Stream: stream}
}

// testTone returns a two-sine test signal.
func testTone(n int) []float32 {
	pcm := make([]float32, n)
	for i := range pcm {
		pcm[i] = float32(math.Sin(float64(i)*0.07)+0.4*math.Sin(float64(i)*0.31)) * 0.5
	}
	return pcm
}

// resampleLinearRef is the host linear-interpolation resampler that production
// used before resampling moved onto the GPU (Resample). It is kept ONLY as the
// CPU oracle for the device implementation.
func resampleLinearRef(input []float32, fromRate, toRate int) []float32 {
	if fromRate == toRate || len(input) == 0 {
		return input
	}
	ratio := float64(fromRate) / float64(toRate)
	outputLen := int(float64(len(input)) / ratio)
	output := make([]float32, outputLen)
	for i := 0; i < outputLen; i++ {
		srcIdx := float64(i) * ratio
		idx0 := int(srcIdx)
		idx1 := idx0 + 1
		if idx1 >= len(input) {
			idx1 = len(input) - 1
		}
		frac := float32(srcIdx - float64(idx0))
		output[i] = input[idx0]*(1.0-frac) + input[idx1]*frac
	}
	return output
}

// newProcessor returns a log-mel processor wired to the CPU reference engine
// (the front end has no host path; every Process call runs on an engine).
func newProcessor(t *testing.T, sampleRate, nMels, nFFT, hop int) *AudioProcessor {
	t.Helper()
	eng, ctx := newCPUEngine(t)
	ap := NewAudioProcessor(sampleRate, nMels, nFFT, hop)
	ap.UseGPU(eng, ctx)
	return ap
}

// refLogMel is the float64 host oracle of the log-mel front end: RMS gain,
// pre-emphasis, NeMo's centred framing (centerLead zeros in front, n/HopLength
// frames), a direct DFT, the power through the filterbank, log(x + 2^-24) and
// NeMo's per-feature normalisation (unbiased std plus 1e-5). It does not apply
// Compand. Returns [NMels][frames].
func refLogMel(ap *AudioProcessor, pcm []float32) [][]float32 {
	if ap.RMSNormalizeTarget != 0 {
		if g := RMSGain(pcm, ap.RMSNormalizeTarget); g != 0 && (!ap.RMSBoostOnly || g > 1) {
			pcm = ApplyGain(pcm, g)
		}
	}
	if ap.Preemphasis != 0 {
		pre := make([]float32, len(pcm))
		pre[0] = pcm[0]
		for i := 1; i < len(pcm); i++ {
			pre[i] = pcm[i] - ap.Preemphasis*pcm[i-1]
		}
		pcm = pre
	}
	lead := ap.NFFT/2 - (ap.NFFT-ap.WinLength)/2
	numBins := ap.NFFT/2 + 1
	numFrames := len(pcm) / ap.HopLength
	power := make([][]float64, numFrames)
	for f := 0; f < numFrames; f++ {
		row := make([]float64, numBins)
		for k := 0; k < numBins; k++ {
			var re, im float64
			omega := 2.0 * math.Pi * float64(k) / float64(ap.NFFT)
			for i := 0; i < ap.WinLength; i++ {
				s := f*ap.HopLength - lead + i
				if s < 0 || s >= len(pcm) {
					continue
				}
				v := float64(pcm[s]) * float64(ap.Window[i])
				re += v * math.Cos(omega*float64(i))
				im -= v * math.Sin(omega*float64(i))
			}
			row[k] = re*re + im*im
		}
		power[f] = row
	}
	mel := make([][]float64, ap.NMels)
	for m := range mel {
		mel[m] = make([]float64, numFrames)
		for f := 0; f < numFrames; f++ {
			var e float64
			for k := 0; k < numBins; k++ {
				e += power[f][k] * float64(ap.MelFilterbank[m][k])
			}
			mel[m][f] = math.Log(e + nemoLogZeroGuard)
		}
		if ap.Normalize {
			var sum float64
			for _, v := range mel[m] {
				sum += v
			}
			mean := sum / float64(numFrames)
			var varSum float64
			for _, v := range mel[m] {
				varSum += (v - mean) * (v - mean)
			}
			std := math.Sqrt(varSum/float64(max(numFrames-1, 1))) + nemoStdGuard
			for f := range mel[m] {
				mel[m][f] = (mel[m][f] - mean) / std
			}
		}
	}
	out := make([][]float32, ap.NMels)
	for m := range out {
		out[m] = make([]float32, numFrames)
		for f, v := range mel[m] {
			out[m][f] = float32(v)
		}
	}
	return out
}

// readF32 reads a raw little endian float32 fixture of testdata.
func readF32(t *testing.T, name string) []float32 {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	require.NoError(t, err)
	require.Zero(t, len(b)%4)
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// nemoReference returns the PyTorch reference of gen_nemo_logmel_reference.py named file as [nMels][frames].
func nemoReference(t *testing.T, name string, nMels int) [][]float32 {
	t.Helper()
	flat := readF32(t, name)
	require.Zero(t, len(flat)%nMels)
	frames := len(flat) / nMels
	out := make([][]float32, nMels)
	for m := range out {
		out[m] = flat[m*frames : (m+1)*frames]
	}
	return out
}

// failingDriver counts the live allocations of the driver it wraps and fails the failOn-th one (1-based, 0: none).
type failingDriver struct {
	backend.GPUDriver
	backend.StreamGraphCapturer // the compiled path of the wrapped driver
	failOn, allocs, live        int
}

func (d *failingDriver) Alloc(size int64) (backend.DevicePtr, error) {
	d.allocs++
	if d.allocs == d.failOn {
		return nil, errors.New("out of device memory")
	}
	p, err := d.GPUDriver.Alloc(size)
	if err == nil {
		d.live++
	}
	return p, err
}

func (d *failingDriver) Free(p backend.DevicePtr) error {
	d.live--
	return d.GPUDriver.Free(p)
}

// requireNoLeak runs a function that compiles a program once to count its allocations, then again for each of them failing: every run
// has to report the failure and give all of its memory back.
func requireNoLeak(t *testing.T, ctx backend.DriverContext, run func(ctx backend.DriverContext) error) {
	t.Helper()
	probe := countAllocs(ctx.Driver, 0)
	ctx.Driver = probe
	require.NoError(t, run(ctx))
	require.Positive(t, probe.allocs)
	require.Zero(t, probe.live, "a run that succeeds and is released")
	for n := 1; n <= probe.allocs; n++ {
		d := countAllocs(probe.GPUDriver, n)
		ctx.Driver = d
		require.ErrorContains(t, run(ctx), "out of device memory", "allocation %d", n)
		require.Zero(t, d.live, "live buffers after allocation %d of %d failed", n, probe.allocs)
	}
}

func countAllocs(drv backend.GPUDriver, failOn int) *failingDriver {
	return &failingDriver{GPUDriver: drv, StreamGraphCapturer: drv.(backend.StreamGraphCapturer), failOn: failOn}
}
