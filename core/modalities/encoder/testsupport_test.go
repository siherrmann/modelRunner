package encoder

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// Shared test helpers for the encoder package (helpers only, no Test funcs).

func f32ToBytes(s []float32) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func bytesToF32(b []byte, n int) []float32 {
	out := make([]float32, n)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), b)
	return out
}

// TODO: add comment
func cpuTestEngine(t *testing.T) (backend.DriverContext, backend.MathEngine, *cpu.Driver) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	me := cpumath.NewMathEngine(d)
	t.Cleanup(func() { me.Close() })
	return backend.DriverContext{Driver: d}, me, d
}

// TODO: add comment
func newTestGPU(t *testing.T) (backend.DriverContext, backend.MathEngine, backend.GPUDriver) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	eng := cpumath.NewMathEngine(d)
	t.Cleanup(func() { _ = eng.Close() })
	return backend.DriverContext{Driver: d}, eng, d
}

// TODO: add comment
func buildSyntheticSafetensors(t *testing.T, tensorData map[string]struct {
	Dtype string
	Shape []uint64
	Raw   []byte
}) []byte {
	t.Helper()

	headerMap := make(map[string]any)
	var dataBuffer []byte
	for name, item := range tensorData {
		start := uint64(len(dataBuffer))
		dataBuffer = append(dataBuffer, item.Raw...)
		end := uint64(len(dataBuffer))
		headerMap[name] = safetensors.SafetensorMeta{
			Dtype:       item.Dtype,
			Shape:       item.Shape,
			DataOffsets: []uint64{start, end},
		}
	}

	headerJSON, err := json.Marshal(headerMap)
	require.NoError(t, err)

	headerLen := uint64(len(headerJSON))
	buf := make([]byte, 8+headerLen+uint64(len(dataBuffer)))
	binary.LittleEndian.PutUint64(buf[0:8], headerLen)
	copy(buf[8:8+headerLen], headerJSON)
	copy(buf[8+headerLen:], dataBuffer)
	return buf
}

// TODO: add comment
func bertFixtureCheckpoint(t *testing.T) *safetensors.SafetensorsExtractor {
	t.Helper()

	const hidden, inter = 8, 16

	f32Bytes := func(n int) []byte {
		out := make([]byte, n*4)
		for i := 0; i < n; i++ {
			bits := math.Float32bits(float32(i))
			out[i*4+0] = byte(bits)
			out[i*4+1] = byte(bits >> 8)
			out[i*4+2] = byte(bits >> 16)
			out[i*4+3] = byte(bits >> 24)
		}
		return out
	}

	rawMap := map[string]struct {
		Dtype string
		Shape []uint64
		Raw   []byte
	}{
		"bert.embeddings.word_embeddings.weight":                 {Dtype: "F32", Shape: []uint64{100, hidden}, Raw: f32Bytes(100 * hidden)},
		"bert.embeddings.position_embeddings.weight":             {Dtype: "F32", Shape: []uint64{32, hidden}, Raw: f32Bytes(32 * hidden)},
		"bert.embeddings.token_type_embeddings.weight":           {Dtype: "F32", Shape: []uint64{2, hidden}, Raw: f32Bytes(2 * hidden)},
		"bert.embeddings.LayerNorm.weight":                       {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.embeddings.LayerNorm.bias":                         {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.encoder.layer.0.attention.self.query.weight":       {Dtype: "F32", Shape: []uint64{hidden, hidden}, Raw: f32Bytes(hidden * hidden)},
		"bert.encoder.layer.0.attention.self.query.bias":         {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.encoder.layer.0.attention.self.key.weight":         {Dtype: "F32", Shape: []uint64{hidden, hidden}, Raw: f32Bytes(hidden * hidden)},
		"bert.encoder.layer.0.attention.self.value.weight":       {Dtype: "F32", Shape: []uint64{hidden, hidden}, Raw: f32Bytes(hidden * hidden)},
		"bert.encoder.layer.0.attention.output.dense.weight":     {Dtype: "F32", Shape: []uint64{hidden, hidden}, Raw: f32Bytes(hidden * hidden)},
		"bert.encoder.layer.0.attention.output.LayerNorm.weight": {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.encoder.layer.0.attention.output.LayerNorm.bias":   {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.encoder.layer.0.intermediate.dense.weight":         {Dtype: "F32", Shape: []uint64{inter, hidden}, Raw: f32Bytes(inter * hidden)},
		"bert.encoder.layer.0.output.dense.weight":               {Dtype: "F32", Shape: []uint64{hidden, inter}, Raw: f32Bytes(hidden * inter)},
		"bert.encoder.layer.0.output.LayerNorm.weight":           {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
		"bert.encoder.layer.0.output.LayerNorm.bias":             {Dtype: "F32", Shape: []uint64{hidden}, Raw: f32Bytes(hidden)},
	}

	buf := buildSyntheticSafetensors(t, rawMap)
	reader, err := safetensors.ParseBytes(buf)
	require.NoError(t, err)
	t.Cleanup(func() { reader.Close() })

	return safetensors.NewSafetensorsExtractor(reader)
}

// cfgOverrideExtractor wraps a real extractor but reports a caller-chosen
// ModelConfig, so tests can flip architecture flags on top of real tensors.
type cfgOverrideExtractor struct {
	formats.LayerWeightExtractor
	cfg formats.ModelConfig
}

func (c cfgOverrideExtractor) GetModelConfig() formats.ModelConfig { return c.cfg }

// fakeTokenizer is a tiny in-memory modelTokenizer (4 methods).
type fakeTokenizer struct {
	ids       []int32
	pairIDs   []int32
	pairTypes []int32
	err       error
	cls, sep  int32
}

func (f *fakeTokenizer) Encode(string, bool, bool) ([]int32, error) { return f.ids, f.err }
func (f *fakeTokenizer) EncodePair(string, string) ([]int32, []int32, error) {
	return f.pairIDs, f.pairTypes, f.err
}
func (f *fakeTokenizer) ClsID() int32 { return f.cls }
func (f *fakeTokenizer) SepID() int32 { return f.sep }

// pseudoRandomF32 returns n deterministic, well-spread float32 values in
// roughly [-0.5, 0.5] (so LayerNorm outputs differ between inputs).
func pseudoRandomF32(n int, seed float64) []byte {
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32(0.5 * math.Sin(float64(i)*12.9898+seed*78.233))
	}
	out := make([]byte, n*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// randomizedSynthTensors returns the synthetic BERT tensors with
// pseudo-random contents (LayerNorm weights near 1), plus overrides.
func randomizedSynthTensors(overrides map[string]synthTensor) map[string]synthTensor {
	m := synthTensorMap()
	seed := 1.0
	names := make([]string, 0, len(m))
	for name := range m {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		tn := m[name]
		n := len(tn.Raw) / 4
		tn.Raw = pseudoRandomF32(n, seed)
		seed++
		if strings.HasSuffix(name, "LayerNorm.weight") {
			ones := make([]float32, n)
			for i := range ones {
				ones[i] = 1 + 0.1*float32(i%3)
			}
			tn.Raw = f32SliceToBytes(ones)
		}
		m[name] = tn
	}
	for name, tn := range overrides {
		m[name] = tn
	}
	return m
}

// loadSynthModel loads a tiny pseudo-random one-layer BERT through Load on
// the CPU backend. mutate (optional) edits the reported ModelConfig and
// overrides (optional) replaces or adds tensors.
func loadSynthModel(t *testing.T, overrides map[string]synthTensor, mutate func(*formats.ModelConfig)) *LoadedModel {
	t.Helper()
	dir := t.TempDir()
	buf := buildSyntheticSafetensors(t, randomizedSynthTensors(overrides))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644))
	writeSynthConfigJSON(t, dir)
	writeSynthVocabTxt(t, dir)
	writeSynthTokenizerConfig(t, dir, true)

	reader, err := safetensors.ParseFile(filepath.Join(dir, "model.safetensors"))
	require.NoError(t, err)
	t.Cleanup(func() { reader.Close() })
	ext := safetensors.NewSafetensorsExtractor(reader)
	cfg := ext.GetModelConfig()
	if mutate != nil {
		mutate(&cfg)
	}
	tok, err := loadTokenizerForDirectory(dir, nil)
	require.NoError(t, err)

	ctx, eng, _ := cpuTestEngine(t)
	model, err := Load(ctx, eng, cfgOverrideExtractor{LayerWeightExtractor: ext, cfg: cfg}, tok)
	require.NoError(t, err)
	t.Cleanup(model.Close)
	return model
}

// synthExtractor writes the pseudo-random synthetic BERT checkpoint to a
// temp dir and returns its extractor plus the WordPiece tokenizer built from
// the dir (without calling Load).
func synthExtractor(t *testing.T, overrides map[string]synthTensor) (*safetensors.SafetensorsExtractor, modelTokenizer) {
	t.Helper()
	dir := t.TempDir()
	buf := buildSyntheticSafetensors(t, randomizedSynthTensors(overrides))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644))
	writeSynthConfigJSON(t, dir)
	writeSynthVocabTxt(t, dir)
	writeSynthTokenizerConfig(t, dir, true)

	reader, err := safetensors.ParseFile(filepath.Join(dir, "model.safetensors"))
	require.NoError(t, err)
	t.Cleanup(func() { reader.Close() })
	tok, err := loadTokenizerForDirectory(dir, nil)
	require.NoError(t, err)
	return safetensors.NewSafetensorsExtractor(reader), tok
}
