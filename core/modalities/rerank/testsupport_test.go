package rerank

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

const (
	SYNTH_HIDDEN_DIM = 8  // hidden width of the synthetic one-layer BERT
	SYNTH_INTER_DIM  = 16 // feed-forward width of the synthetic BERT
	SYNTH_MAX_POS    = 16 // max position embeddings: longer inputs fail the forward pass
)

// synthVocab is the WordPiece vocabulary of the synthetic checkpoint.
var synthVocab = []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo", "bar", "the", "a", "an"}

// synthTensor is one raw tensor of a synthetic safetensors checkpoint.
type synthTensor struct {
	Dtype string
	Shape []uint64
	Raw   []byte
}

// synthF32 returns n deterministic, well-spread float32 values in roughly
// [-0.5, 0.5] as little-endian bytes, so different inputs give different
// logits.
func synthF32(n int, seed float64) []byte {
	out := make([]byte, n*4)
	for i := 0; i < n; i++ {
		v := float32(0.5 * math.Sin(float64(i)*12.9898+seed*78.233))
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// synthOnes returns n float32 ones as bytes (LayerNorm weights).
func synthOnes(n int) []byte {
	out := make([]byte, n*4)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(1))
	}
	return out
}

// synthTensors returns the tensors of a one-layer synthetic BERT with a
// pooler and, when numLabels > 0, a classification head of numLabels rows.
func synthTensors(numLabels int) map[string]synthTensor {
	const h, inter, maxPos = SYNTH_HIDDEN_DIM, SYNTH_INTER_DIM, SYNTH_MAX_POS
	vocab := len(synthVocab)
	m := map[string]synthTensor{
		"bert.embeddings.word_embeddings.weight":                 {"F32", []uint64{uint64(vocab), h}, synthF32(vocab*h, 1)},
		"bert.embeddings.position_embeddings.weight":             {"F32", []uint64{maxPos, h}, synthF32(maxPos*h, 2)},
		"bert.embeddings.token_type_embeddings.weight":           {"F32", []uint64{2, h}, synthF32(2*h, 3)},
		"bert.embeddings.LayerNorm.weight":                       {"F32", []uint64{h}, synthOnes(h)},
		"bert.embeddings.LayerNorm.bias":                         {"F32", []uint64{h}, synthF32(h, 4)},
		"bert.encoder.layer.0.attention.self.query.weight":       {"F32", []uint64{h, h}, synthF32(h*h, 5)},
		"bert.encoder.layer.0.attention.self.query.bias":         {"F32", []uint64{h}, synthF32(h, 6)},
		"bert.encoder.layer.0.attention.self.key.weight":         {"F32", []uint64{h, h}, synthF32(h*h, 7)},
		"bert.encoder.layer.0.attention.self.value.weight":       {"F32", []uint64{h, h}, synthF32(h*h, 8)},
		"bert.encoder.layer.0.attention.output.dense.weight":     {"F32", []uint64{h, h}, synthF32(h*h, 9)},
		"bert.encoder.layer.0.attention.output.LayerNorm.weight": {"F32", []uint64{h}, synthOnes(h)},
		"bert.encoder.layer.0.attention.output.LayerNorm.bias":   {"F32", []uint64{h}, synthF32(h, 10)},
		"bert.encoder.layer.0.intermediate.dense.weight":         {"F32", []uint64{inter, h}, synthF32(inter*h, 11)},
		"bert.encoder.layer.0.output.dense.weight":               {"F32", []uint64{h, inter}, synthF32(h*inter, 12)},
		"bert.encoder.layer.0.output.LayerNorm.weight":           {"F32", []uint64{h}, synthOnes(h)},
		"bert.encoder.layer.0.output.LayerNorm.bias":             {"F32", []uint64{h}, synthF32(h, 13)},
		"bert.pooler.dense.weight":                               {"F32", []uint64{h, h}, synthF32(h*h, 14)},
		"bert.pooler.dense.bias":                                 {"F32", []uint64{h}, synthF32(h, 15)},
	}
	if numLabels > 0 {
		m["classifier.weight"] = synthTensor{"F32", []uint64{uint64(numLabels), h}, synthF32(numLabels*h, 16)}
		m["classifier.bias"] = synthTensor{"F32", []uint64{uint64(numLabels)}, synthF32(numLabels, 17)}
	}
	return m
}

// buildSafetensors serialises tensors into the safetensors file format.
func buildSafetensors(t *testing.T, tensors map[string]synthTensor) []byte {
	t.Helper()
	header := make(map[string]any, len(tensors))
	var data []byte
	for name, tn := range tensors {
		start := uint64(len(data))
		data = append(data, tn.Raw...)
		header[name] = safetensors.SafetensorMeta{Dtype: tn.Dtype, Shape: tn.Shape, DataOffsets: []uint64{start, uint64(len(data))}}
	}
	headerJSON, err := json.Marshal(header)
	require.NoError(t, err)
	buf := make([]byte, 8, 8+len(headerJSON)+len(data))
	binary.LittleEndian.PutUint64(buf, uint64(len(headerJSON)))
	buf = append(buf, headerJSON...)
	return append(buf, data...)
}

// synthCheckpointDir writes a tiny HF-style cross-encoder directory
// (model.safetensors, config.json, vocab.txt, tokenizer_config.json) with a
// numLabels-row classification head (none when numLabels is 0) and returns
// its path.
func synthCheckpointDir(t *testing.T, numLabels int) string {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buildSafetensors(t, synthTensors(numLabels)), 0o644))
	cfg, err := json.Marshal(map[string]any{
		"model_type":              "bert",
		"architectures":           []string{"BertForSequenceClassification"},
		"hidden_size":             SYNTH_HIDDEN_DIM,
		"num_hidden_layers":       1,
		"num_attention_heads":     2,
		"intermediate_size":       SYNTH_INTER_DIM,
		"vocab_size":              len(synthVocab),
		"max_position_embeddings": SYNTH_MAX_POS,
		"type_vocab_size":         2,
		"layer_norm_eps":          1e-12,
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(synthVocab, "\n")+"\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(`{"do_lower_case":true}`), 0o644))
	return dir
}

// loadedSynthPipeline returns a CPU pipeline loaded from a synthetic
// checkpoint with a numLabels-row head, closed at the end of the test.
func loadedSynthPipeline(t *testing.T, numLabels int) *RerankPipeline {
	t.Helper()
	p := NewRerankPipeline(gpuer.PLATFORM_CPU, synthCheckpointDir(t, numLabels))
	require.NoError(t, p.Load())
	t.Cleanup(func() { _ = p.Close() })
	return p
}

// longText is a text whose encoding exceeds SYNTH_MAX_POS tokens, so the
// forward pass rejects it.
var longText = strings.Repeat("hello world ", SYNTH_MAX_POS)
