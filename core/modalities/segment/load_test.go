package segment

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

const (
	TEST_HIDDEN_DIM = 8              // TODO: add info
	TEST_VOCAB_SIZE = 9              // TODO: add info
	TEST_MAX_POS    = 16             // TODO: add info
	TEST_NUM_LABELS = 2              // TODO: add info
	TEST_AMPLIFIER  = float32(100.0) // TODO: add info
)

const (
	TEST_TOK_PAD   = iota // TODO: add info
	TEST_TOK_UNK          // TODO: add info
	TEST_TOK_CLS          // TODO: add info
	TEST_TOK_SEP          // TODO: add info
	TEST_TOK_MASK         // TODO: add info
	TEST_TOK_STOP         // TODO: add info
	TEST_TOK_GO           // TODO: add info
	TEST_TOK_HELLO        // TODO: add info
	TEST_TOK_WORLD        // TODO: add info
)

// This file's synthetic-checkpoint builder is shared (unexported, same
// package) by decode_test.go, predict_test.go and engine_test.go: it
// produces a tiny but structurally real SaT-shaped checkpoint directory
// (config.json + vocab.txt + model.safetensors) that LoadSegment loads via
// the real encoder.LoadFromHFDirectory -> encoder.Load path, run through a
// real (CPU-backend, no GPU hardware required) gpuer.MathEngine -- not a
// hand-rolled fake of LoadSegment's own logic.
//
// The checkpoint deliberately declares zero transformer layers
// (num_hidden_layers=0 in config.json), so Load allocates no per-layer
// weights and the forward pass in encoder.LoadedModel.runForward reduces to
// exactly: word-embedding lookup + (all-zero) position/token-type embedding
// add + LayerNorm. That already exercises every piece of LoadSegment/
// BoundaryProbs this package owns (tensor discovery, classifier weight/bias
// upload, the classifier matmul+bias logits and their sigmoid) end to end on real
// GPU-engine dispatches, without also needing to hand-craft a self-attention
// block's worth of weights this package has no interest in re-verifying --
// modalities/encoder's own test suite (model_test.go, attention_test.go)
// already covers that math against real downloaded checkpoints.
//
// Embedding rows are hand-picked so BoundaryProbs' output is exactly
// predictable without a trained model: "stop"/"go" each embed to a single
// large outlier component (+O/-O) that LayerNorm normalizes to a fixed
// +-sqrt(hiddenDim-1) regardless of the outlier's magnitude, which the
// classifier's huge amplifying weight then drives to a saturating
// (obviously boundary vs. obviously not) sigmoid; every other vocabulary
// row (including [UNK], so any out-of-vocabulary word behaves the same way)
// is all-zero, which LayerNorm always maps to the origin regardless of its
// epsilon, giving an exact, formula-independent sigmoid(0)==0.5 "neutral"
// case.

// Vocabulary token IDs (line index in vocab.txt == WordPiece token ID).

var testVocab = []string{
	TEST_TOK_PAD:   "[PAD]",
	TEST_TOK_UNK:   "[UNK]",
	TEST_TOK_CLS:   "[CLS]",
	TEST_TOK_SEP:   "[SEP]",
	TEST_TOK_MASK:  "[MASK]",
	TEST_TOK_STOP:  "stop",
	TEST_TOK_GO:    "go",
	TEST_TOK_HELLO: "hello",
	TEST_TOK_WORLD: "world",
}

// TODO: add comment
func syntheticTensors() (map[string][]float32, map[string][]uint64) {
	const testOutlier = float32(10.0)
	wordEmb := make([]float32, TEST_VOCAB_SIZE*TEST_HIDDEN_DIM)
	wordEmb[TEST_TOK_STOP*TEST_HIDDEN_DIM] = testOutlier
	wordEmb[TEST_TOK_GO*TEST_HIDDEN_DIM] = -testOutlier

	posEmb := make([]float32, TEST_MAX_POS*TEST_HIDDEN_DIM)
	typeEmb := make([]float32, 2*TEST_HIDDEN_DIM)

	lnWeight := make([]float32, TEST_HIDDEN_DIM)
	for i := range lnWeight {
		lnWeight[i] = 1
	}
	lnBias := make([]float32, TEST_HIDDEN_DIM)

	classifierW := make([]float32, TEST_NUM_LABELS*TEST_HIDDEN_DIM)
	classifierW[0] = TEST_AMPLIFIER
	classifierB := make([]float32, TEST_NUM_LABELS)

	tensors := map[string][]float32{
		"bert.embeddings.word_embeddings.weight":       wordEmb,
		"bert.embeddings.position_embeddings.weight":   posEmb,
		"bert.embeddings.token_type_embeddings.weight": typeEmb,
		"bert.embeddings.LayerNorm.weight":             lnWeight,
		"bert.embeddings.LayerNorm.bias":               lnBias,
		"classifier.weight":                            classifierW,
		"classifier.bias":                              classifierB,
	}
	shapes := map[string][]uint64{
		"bert.embeddings.word_embeddings.weight":       {TEST_VOCAB_SIZE, TEST_HIDDEN_DIM},
		"bert.embeddings.position_embeddings.weight":   {TEST_MAX_POS, TEST_HIDDEN_DIM},
		"bert.embeddings.token_type_embeddings.weight": {2, TEST_HIDDEN_DIM},
		"bert.embeddings.LayerNorm.weight":             {TEST_HIDDEN_DIM},
		"bert.embeddings.LayerNorm.bias":               {TEST_HIDDEN_DIM},
		"classifier.weight":                            {TEST_NUM_LABELS, TEST_HIDDEN_DIM},
		"classifier.bias":                              {TEST_NUM_LABELS},
	}
	return tensors, shapes
}

// TODO: add comment
func writeSyntheticSafetensors(t *testing.T, dir string, tensors map[string][]float32, shapes map[string][]uint64) {
	t.Helper()

	header := make(map[string]safetensors.SafetensorMeta, len(tensors))
	var data []byte
	for name, vals := range tensors {
		start := uint64(len(data))
		raw := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		data = append(data, raw...)
		end := uint64(len(data))
		header[name] = safetensors.SafetensorMeta{Dtype: "F32", Shape: shapes[name], DataOffsets: []uint64{start, end}}
	}

	headerJSON, err := json.Marshal(header)
	require.NoError(t, err)

	buf := make([]byte, 8+len(headerJSON)+len(data))
	binary.LittleEndian.PutUint64(buf[0:8], uint64(len(headerJSON)))
	copy(buf[8:8+len(headerJSON)], headerJSON)
	copy(buf[8+len(headerJSON):], data)

	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0644))
}

// TODO: add comment
func writeSyntheticConfig(t *testing.T, dir string) {
	t.Helper()
	cfg := map[string]any{
		"model_type":              "bert",
		"architectures":           []string{"BertForTokenClassification"},
		"hidden_size":             TEST_HIDDEN_DIM,
		"num_hidden_layers":       0,
		"num_attention_heads":     1,
		"intermediate_size":       16,
		"vocab_size":              TEST_VOCAB_SIZE,
		"max_position_embeddings": TEST_MAX_POS,
		"type_vocab_size":         2,
	}
	cfgBytes, err := json.Marshal(cfg)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0644))
}

func writeSyntheticVocab(t *testing.T, dir string) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(testVocab, "\n")+"\n"), 0644))
}

// TODO: add comment
func newSyntheticSaTCheckpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeSyntheticConfig(t, dir)
	writeSyntheticVocab(t, dir)
	tensors, shapes := syntheticTensors()
	writeSyntheticSafetensors(t, dir, tensors, shapes)
	return dir
}

// TODO: add comment
func newTestGpuer(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	return g
}

func TestLoadSegment(t *testing.T) {
	t.Run("loads a synthetic checkpoint end to end", func(t *testing.T) {
		dir := newSyntheticSaTCheckpoint(t)
		g := newTestGpuer(t)

		s, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.NoError(t, err)
		require.NotNil(t, s)
		defer s.Close()

		assert.Equal(t, TEST_HIDDEN_DIM, s.hiddenDim)
		assert.Equal(t, TEST_MAX_POS-2, s.block, "a window leaves room for CLS and SEP")
		assert.Equal(t, TEST_MAX_POS-2, s.stride, "the stride never exceeds the block, so the windows cover every token")
		assert.NotNil(t, s.dClassifierW0)
		assert.NotNil(t, s.dClassifierB0)
		assert.NotNil(t, s.Model)
	})

	t.Run("missing directory errors", func(t *testing.T) {
		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, filepath.Join(t.TempDir(), "does-not-exist"))
		assert.Error(t, err)
	})

	t.Run("missing tokenizer files errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		tensors, shapes := syntheticTensors()
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "vocab.txt or spm.model")
	})

	t.Run("missing classifier.weight tensor errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		writeSyntheticVocab(t, dir)
		tensors, shapes := syntheticTensors()
		delete(tensors, "classifier.weight")
		delete(shapes, "classifier.weight")
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "classifier.weight")
		assert.Contains(t, err.Error(), "not found")
	})

	t.Run("missing classifier.bias tensor errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		writeSyntheticVocab(t, dir)
		tensors, shapes := syntheticTensors()
		delete(tensors, "classifier.bias")
		delete(shapes, "classifier.bias")
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "classifier.bias")
	})

	t.Run("wrong classifier.weight rank errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		writeSyntheticVocab(t, dir)
		tensors, shapes := syntheticTensors()
		shapes["classifier.weight"] = []uint64{TEST_HIDDEN_DIM}
		tensors["classifier.weight"] = make([]float32, TEST_HIDDEN_DIM)
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unexpected classifier.weight shape")
	})

	t.Run("classifier.weight hiddenDim mismatch errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		writeSyntheticVocab(t, dir)
		tensors, shapes := syntheticTensors()
		shapes["classifier.weight"] = []uint64{TEST_NUM_LABELS, 4}
		tensors["classifier.weight"] = make([]float32, TEST_NUM_LABELS*4)
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unexpected classifier.weight shape")
	})

	t.Run("zero numLabels errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSyntheticConfig(t, dir)
		writeSyntheticVocab(t, dir)
		tensors, shapes := syntheticTensors()
		shapes["classifier.weight"] = []uint64{0, TEST_HIDDEN_DIM}
		tensors["classifier.weight"] = nil
		shapes["classifier.bias"] = []uint64{0}
		tensors["classifier.bias"] = nil
		writeSyntheticSafetensors(t, dir, tensors, shapes)

		g := newTestGpuer(t)
		_, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unexpected classifier.weight shape")
	})
}

func TestLoadedSegment_Close(t *testing.T) {
	dir := newSyntheticSaTCheckpoint(t)
	g := newTestGpuer(t)
	s, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
	require.NoError(t, err)

	assert.NotPanics(t, func() { s.Close() })
}

func TestF32SliceToBytes(t *testing.T) {
	t.Run("round-trips through bytesToF32", func(t *testing.T) {
		in := []float32{0, 1, -1, 3.14159, -2.71828, math.MaxFloat32, -math.MaxFloat32}
		got := bytesToF32(f32SliceToBytes(in))
		assert.Equal(t, in, got)
	})

	t.Run("empty slice produces empty bytes", func(t *testing.T) {
		assert.Empty(t, f32SliceToBytes(nil))
	})

	t.Run("encodes little-endian", func(t *testing.T) {
		b := f32SliceToBytes([]float32{1.0})
		require.Len(t, b, 4)
		want := math.Float32bits(1.0)
		got := uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
		assert.Equal(t, want, got)
	})

	t.Run("length is 4 bytes per float", func(t *testing.T) {
		assert.Len(t, f32SliceToBytes([]float32{1, 2, 3}), 12)
	})
}

func TestBytesToF32(t *testing.T) {
	t.Run("decodes a known little-endian pattern", func(t *testing.T) {
		bits := math.Float32bits(2.5)
		b := []byte{byte(bits), byte(bits >> 8), byte(bits >> 16), byte(bits >> 24)}
		got := bytesToF32(b)
		require.Len(t, got, 1)
		assert.Equal(t, float32(2.5), got[0])
	})

	t.Run("empty bytes produce empty slice", func(t *testing.T) {
		assert.Empty(t, bytesToF32(nil))
	})

	t.Run("length is one float per 4 bytes", func(t *testing.T) {
		assert.Len(t, bytesToF32(make([]byte, 16)), 4)
	})
}
