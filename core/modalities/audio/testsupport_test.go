package audio

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// Shared helpers for the package's tests. No Test functions live here.

const (
	// e2eNemotronCheckpoint and e2eSpeechWAV are the real assets the opt-in
	// real-hardware checks need (CODER_E2E=1 plus both files present).
	e2eNemotronCheckpoint = "../../../.cache/nemotron-3.5-asr-streaming-0.6b/model.q8_0.gguf"
	e2eSpeechWAV          = "../../../.cache/speech.wav"
)

// requireE2E skips unless CODER_E2E=1 and the real Nemotron checkpoint and
// test recording exist.
func requireE2E(t *testing.T) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("set CODER_E2E=1 to run real-checkpoint checks")
	}
	if _, err := os.Stat(e2eNemotronCheckpoint); err != nil {
		t.Skipf("no real nemotron checkpoint at %s: %v", e2eNemotronCheckpoint, err)
	}
	if _, err := os.Stat(e2eSpeechWAV); err != nil {
		t.Skipf("no test recording at %s: %v", e2eSpeechWAV, err)
	}
}

// newNemotronTestCtx builds a CPU-backed GPUContext (hermetic, no GPU).
func newNemotronTestCtx(t *testing.T) core.GPUContext {
	t.Helper()
	gEngine, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = gEngine.Close() })

	d := gEngine.Driver
	pool := gkvcache.NewBufferPool(d)
	t.Cleanup(func() { _ = pool.Clear() })

	bmr, err := core.NewBaseModelRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = bmr.Close() })
	bmr.Gpuer = gEngine

	wm := core.NewWeightManagerWithProvider(bmr, nil, nil)
	t.Cleanup(wm.Free)

	return core.GPUContext{Driver: d, BufferPool: pool, Weights: wm}
}

// uploadRand uploads n deterministic small pseudo-random floats.
func uploadRand(t *testing.T, drv backend.GPUDriver, n int, seed float32) backend.DevicePtr {
	t.Helper()
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(math.Sin(float64(seed)+float64(i)*0.017)) * 0.1
	}
	p, err := backend.AllocSlice(drv, data)
	require.NoError(t, err)
	return p
}

// uploadFloats uploads exactly the given values.
func uploadFloats(t *testing.T, drv backend.GPUDriver, data []float32) backend.DevicePtr {
	t.Helper()
	p, err := backend.AllocSlice(drv, data)
	require.NoError(t, err)
	return p
}

func assertFinite(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, n int) {
	t.Helper()
	out := make([]float32, n)
	require.NoError(t, backend.ReadSlice(drv, p, out))
	for i, v := range out {
		require.Falsef(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "non-finite value at index %d: %v", i, v)
	}
}

func readTensor(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	out := make([]float32, n)
	require.NoError(t, backend.ReadSlice(drv, p, out))
	return out
}

func maxAbsDiff(a, b []float32) float32 {
	var m float32
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

func assertAllClose(t *testing.T, want, got []float32, tol float64) {
	t.Helper()
	require.Len(t, got, len(want))
	for i := range want {
		assert.InDeltaf(t, float64(want[i]), float64(got[i]), tol, "index %d", i)
	}
}

// randMelFrames builds numFrames mel rows of width nMels.
func randMelFrames(numFrames, nMels int, seed float32) [][]float32 {
	frames := make([][]float32, numFrames)
	v := seed
	for i := range frames {
		row := make([]float32, nMels)
		for j := range row {
			v = v*1.0000037 + 0.0000091
			row[j] = float32(int(v*1000)%1000) / 1000 * 0.2
		}
		frames[i] = row
	}
	return frames
}

// nemotronAttnFixture holds one set of deterministic Q/K/V/pos-table/pos-bias
// tensors shared by the whole-window reference and the split computation.
type nemotronAttnFixture struct {
	dQFull, dKFull, dVFull                 backend.DevicePtr // [seqLen, dim]
	dPE                                    backend.DevicePtr // [2*maxLen-1, dim]
	linearPosW                             backend.DevicePtr // [dim, dim]
	posBiasU, posBiasV                     backend.DevicePtr // [numHeads*headDim]
	seqLen, dim, numHeads, headDim, maxLen int
}

func newNemotronAttnFixture(t *testing.T, drv backend.GPUDriver, seqLen, dim, numHeads int) *nemotronAttnFixture {
	t.Helper()
	headDim := dim / numHeads
	const maxLen = 200
	return &nemotronAttnFixture{
		dQFull:     uploadRand(t, drv, seqLen*dim, 301),
		dKFull:     uploadRand(t, drv, seqLen*dim, 302),
		dVFull:     uploadRand(t, drv, seqLen*dim, 303),
		dPE:        uploadRand(t, drv, (2*maxLen-1)*dim, 304),
		linearPosW: uploadRand(t, drv, dim*dim, 305),
		posBiasU:   uploadRand(t, drv, numHeads*headDim, 306),
		posBiasV:   uploadRand(t, drv, numHeads*headDim, 307),
		seqLen:     seqLen, dim: dim, numHeads: numHeads, headDim: headDim, maxLen: maxLen,
	}
}

// projectPos projects the relative-position slice for a (kLen, qLen) call.
func (f *nemotronAttnFixture) projectPos(t *testing.T, ctx core.GPUContext, kLen, qLen int) backend.DevicePtr {
	t.Helper()
	numPos := kLen + qLen - 1
	startRow := f.maxLen - kLen
	slice := f.dPE.Offset(int64(startRow*f.dim)*4, int64(numPos*f.dim)*4)
	proj, err := GPUMatMul(ctx, slice, f.linearPosW, numPos, f.dim, f.dim, false, true)
	require.NoError(t, err)
	return proj
}

func newNemotronConvTestLayer(t *testing.T, drv backend.GPUDriver, dim, kernelSize int) *NemotronEncoderLayer {
	t.Helper()
	return &NemotronEncoderLayer{
		ConvNormW:   uploadRand(t, drv, dim, 101),
		ConvNormB:   uploadRand(t, drv, dim, 102),
		ConvPoint1W: uploadRand(t, drv, dim*2*dim, 103),
		ConvDepthW:  uploadRand(t, drv, dim*kernelSize, 104),
		ConvBNW:     uploadRand(t, drv, dim, 105),
		ConvBNB:     uploadRand(t, drv, dim, 106),
		ConvPoint2W: uploadRand(t, drv, dim*dim, 107),
	}
}

func newNemotronSubsamplingTestWeights(t *testing.T, drv backend.GPUDriver, nMels, convChannels, encoderDim, freqOut int) *NemotronSubsamplingWeights {
	t.Helper()
	return &NemotronSubsamplingWeights{
		Conv0W: uploadRand(t, drv, convChannels*1*3*3, 201),
		Conv0B: uploadRand(t, drv, convChannels, 202),
		Conv2W: uploadRand(t, drv, convChannels*3*3, 203),
		Conv2B: uploadRand(t, drv, convChannels, 204),
		Conv3W: uploadRand(t, drv, convChannels*convChannels, 205),
		Conv3B: uploadRand(t, drv, convChannels, 206),
		Conv5W: uploadRand(t, drv, convChannels*3*3, 207),
		Conv5B: uploadRand(t, drv, convChannels, 208),
		Conv6W: uploadRand(t, drv, convChannels*convChannels, 209),
		Conv6B: uploadRand(t, drv, convChannels, 210),
		OutW:   uploadRand(t, drv, encoderDim*(convChannels*freqOut), 211),
		OutB:   uploadRand(t, drv, encoderDim, 212),
	}
}

// newNemotronEncoderCachedTestWeights builds numLayers encoder layers plus
// the shared position table and the prompt-fusion head.
func newNemotronEncoderCachedTestWeights(t *testing.T, drv backend.GPUDriver, numLayers, encoderDim, numHeads, kernelSize int) *NemotronRNNTWeights {
	t.Helper()
	layers := make([]NemotronEncoderLayer, numLayers)
	for i := range layers {
		s := float32(500 + i*100)
		layers[i] = NemotronEncoderLayer{
			FFN1NormW: uploadRand(t, drv, encoderDim, s+1), FFN1NormB: uploadRand(t, drv, encoderDim, s+2),
			FFN1W1:    uploadRand(t, drv, encoderDim*4*encoderDim, s+3),
			FFN1W2:    uploadRand(t, drv, encoderDim*encoderDim*4, s+4),
			AttnNormW: uploadRand(t, drv, encoderDim, s+5), AttnNormB: uploadRand(t, drv, encoderDim, s+6),
			Wq:         uploadRand(t, drv, encoderDim*encoderDim, s+7),
			Wk:         uploadRand(t, drv, encoderDim*encoderDim, s+8),
			Wv:         uploadRand(t, drv, encoderDim*encoderDim, s+9),
			Wo:         uploadRand(t, drv, encoderDim*encoderDim, s+10),
			LinearPosW: uploadRand(t, drv, encoderDim*encoderDim, s+11),
			PosBiasU:   uploadRand(t, drv, numHeads*(encoderDim/numHeads), s+12),
			PosBiasV:   uploadRand(t, drv, numHeads*(encoderDim/numHeads), s+13),
			ConvNormW:  uploadRand(t, drv, encoderDim, s+14), ConvNormB: uploadRand(t, drv, encoderDim, s+15),
			ConvPoint1W: uploadRand(t, drv, encoderDim*2*encoderDim, s+16),
			ConvDepthW:  uploadRand(t, drv, encoderDim*kernelSize, s+17),
			ConvBNW:     uploadRand(t, drv, encoderDim, s+18), ConvBNB: uploadRand(t, drv, encoderDim, s+19),
			ConvPoint2W: uploadRand(t, drv, encoderDim*encoderDim, s+20),
			FFN2NormW:   uploadRand(t, drv, encoderDim, s+21), FFN2NormB: uploadRand(t, drv, encoderDim, s+22),
			FFN2W1:     uploadRand(t, drv, encoderDim*4*encoderDim, s+23),
			FFN2W2:     uploadRand(t, drv, encoderDim*encoderDim*4, s+24),
			FinalNormW: uploadRand(t, drv, encoderDim, s+25), FinalNormB: uploadRand(t, drv, encoderDim, s+26),
		}
	}
	const numPrompts, promptIntermediate = 8, 16
	return &NemotronRNNTWeights{
		PosEncPE: uploadRand(t, drv, (2*NEMOTRON_POS_ENC_MAX_LEN-1)*encoderDim, 900),
		Layers:   layers,
		Prompt: NemotronPromptWeights{
			Kernel0W: uploadRand(t, drv, promptIntermediate*(encoderDim+numPrompts), 910),
			Kernel0B: uploadRand(t, drv, promptIntermediate, 911),
			Kernel2W: uploadRand(t, drv, encoderDim*promptIntermediate, 912),
			Kernel2B: uploadRand(t, drv, encoderDim, 913),
		},
	}
}

// tinyRNNT bundles a small, fully-populated RNNT weight set plus matching
// dimensions, for fast decode/predictor/joint tests on the CPU backend.
type tinyRNNT struct {
	w    *NemotronRNNTWeights
	dims *nemotronRNNTDims
}

func newTinyRNNT(t *testing.T, drv backend.GPUDriver) *tinyRNNT {
	t.Helper()
	const encoderDim, predHidden, jointDim, vocabSize = 16, 8, 12, 6
	w := &NemotronRNNTWeights{}
	w.Predictor.EmbedW = uploadRand(t, drv, vocabSize*predHidden, 70)
	for i := 0; i < 2; i++ {
		w.Predictor.IHWeight[i] = uploadRand(t, drv, 4*predHidden*predHidden, float32(71+i))
		w.Predictor.IHBias[i] = uploadRand(t, drv, 4*predHidden, float32(73+i))
		w.Predictor.HHWeight[i] = uploadRand(t, drv, 4*predHidden*predHidden, float32(75+i))
		w.Predictor.HHBias[i] = uploadRand(t, drv, 4*predHidden, float32(77+i))
	}
	w.Joint = NemotronJointWeights{
		EncW: uploadRand(t, drv, jointDim*encoderDim, 80), EncB: uploadRand(t, drv, jointDim, 81),
		PredW: uploadRand(t, drv, jointDim*predHidden, 82), PredB: uploadRand(t, drv, jointDim, 83),
		OutW: uploadRand(t, drv, vocabSize*jointDim, 84), OutB: uploadRand(t, drv, vocabSize, 85),
	}
	return &tinyRNNT{
		w: w,
		dims: &nemotronRNNTDims{
			encoderDim: encoderDim, predHidden: predHidden, jointDim: jointDim,
			vocabSize: vocabSize, blankID: vocabSize - 1, maxSymbolsPerStep: 3,
		},
	}
}

// testGGUFTensor is one float32 tensor of a synthetic GGUF file.
type testGGUFTensor struct {
	Name string
	Dims []uint64
	Data []float32
}

func ggufString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

// buildTestGGUF builds a GGUF v3 file with string, []string, float32 and bool
// metadata and float32 tensors.
func buildTestGGUF(t *testing.T, meta map[string]any, tensors []testGGUFTensor) []byte {
	t.Helper()
	head := new(bytes.Buffer)
	_ = binary.Write(head, binary.LittleEndian, uint32(0x46554747))
	_ = binary.Write(head, binary.LittleEndian, uint32(3))
	_ = binary.Write(head, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(head, binary.LittleEndian, uint64(len(meta)))
	for k, v := range meta {
		ggufString(head, k)
		switch val := v.(type) {
		case string:
			_ = binary.Write(head, binary.LittleEndian, uint32(8))
			ggufString(head, val)
		case float32:
			_ = binary.Write(head, binary.LittleEndian, uint32(6))
			_ = binary.Write(head, binary.LittleEndian, val)
		case bool:
			_ = binary.Write(head, binary.LittleEndian, uint32(7))
			_ = binary.Write(head, binary.LittleEndian, val)
		case []string:
			_ = binary.Write(head, binary.LittleEndian, uint32(9))
			_ = binary.Write(head, binary.LittleEndian, uint32(8))
			_ = binary.Write(head, binary.LittleEndian, uint64(len(val)))
			for _, s := range val {
				ggufString(head, s)
			}
		default:
			require.Failf(t, "unsupported metadata type", "%T", v)
		}
	}
	var off uint64
	data := new(bytes.Buffer)
	for _, tn := range tensors {
		ggufString(head, tn.Name)
		_ = binary.Write(head, binary.LittleEndian, uint32(len(tn.Dims)))
		for _, d := range tn.Dims {
			_ = binary.Write(head, binary.LittleEndian, d)
		}
		_ = binary.Write(head, binary.LittleEndian, uint32(0))
		_ = binary.Write(head, binary.LittleEndian, off)
		for _, f := range tn.Data {
			_ = binary.Write(data, binary.LittleEndian, f)
		}
		off += uint64(len(tn.Data) * 4)
	}
	out := head.Bytes()
	out = append(out, make([]byte, (32-len(out)%32)%32)...)
	return append(out, data.Bytes()...)
}

// writeTestGGUF writes a synthetic GGUF file into a temp dir and returns its
// path.
func writeTestGGUF(t *testing.T, meta map[string]any, tensors []testGGUFTensor) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "audio-gguf-*")
	require.NoError(t, err)
	// Best-effort cleanup: NewAudioModelRunner never closes its GGUF reader, which keeps
	// the file locked on Windows (reported as a bug).
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	path := filepath.Join(dir, "model.gguf")
	require.NoError(t, os.WriteFile(path, buildTestGGUF(t, meta, tensors), 0o644))
	return path
}

// parseTestGGUF builds and parses a synthetic GGUF in memory.
func parseTestGGUF(t *testing.T, meta map[string]any, tensors []testGGUFTensor) *gguf.Reader {
	t.Helper()
	r, err := gguf.ParseBytes(buildTestGGUF(t, meta, tensors))
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// controlledRNNT returns RNNT weights whose joint network is wired so that
// the logits equal relu(encoderFrame[0:vocabSize]): a frame that is a scaled
// one-hot at index k makes greedy decoding emit token k (or blank). The
// predictor weights stay random, but PredW is zero so they never influence
// the logits.
func controlledRNNT(t *testing.T, drv backend.GPUDriver, maxSymbolsPerStep int) *tinyRNNT {
	t.Helper()
	tiny := newTinyRNNT(t, drv)
	d := tiny.dims
	encW := make([]float32, d.jointDim*d.encoderDim)
	for j := 0; j < d.jointDim && j < d.encoderDim; j++ {
		encW[j*d.encoderDim+j] = 1
	}
	outW := make([]float32, d.vocabSize*d.jointDim)
	for v := 0; v < d.vocabSize; v++ {
		outW[v*d.jointDim+v] = 1
	}
	tiny.w.Joint = NemotronJointWeights{
		EncW:  uploadFloats(t, drv, encW),
		PredW: uploadFloats(t, drv, make([]float32, d.jointDim*d.predHidden)),
	}
	tiny.w.Joint.OutW = uploadFloats(t, drv, outW)
	d.maxSymbolsPerStep = maxSymbolsPerStep
	return tiny
}

// oneHotFrames builds [len(tokens), encoderDim] with a value of 5 at each
// frame token index.
func oneHotFrames(t *testing.T, drv backend.GPUDriver, encoderDim int, tokens []int) backend.DevicePtr {
	t.Helper()
	flat := make([]float32, len(tokens)*encoderDim)
	for i, k := range tokens {
		flat[i*encoderDim+k] = 5
	}
	return uploadFloats(t, drv, flat)
}

// decodeTestVocab maps the controlled tiny vocabulary (blank = 5) to pieces.
func decodeTestVocab() []string {
	return []string{"<pad>", "h", "i", "▁x", "y", "<blank>"}
}
