package embed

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
	LOAD_TEST_HIDDEN_DIM = 8 // TODO: add info
)

// loadTestHiddenDim/loadTestVocabSize/loadTestMaxPos are the tiny fixture
// dimensions used by synthesizeLoadTestCheckpointDir below.

// TODO: add comment
func synthesizeLoadTestCheckpointDir(t *testing.T) string {
	const loadTestInterDim = 16
	const loadTestVocabSize = 8
	const loadTestMaxPos = 16
	t.Helper()
	dir := t.TempDir()

	const h, inter, vocab, maxPos = LOAD_TEST_HIDDEN_DIM, loadTestInterDim, loadTestVocabSize, loadTestMaxPos
	f32Bytes := func(n int) []byte {
		out := make([]byte, n*4)
		for i := 0; i < n; i++ {
			bits := math.Float32bits(float32(i) * 0.01)
			out[i*4+0] = byte(bits)
			out[i*4+1] = byte(bits >> 8)
			out[i*4+2] = byte(bits >> 16)
			out[i*4+3] = byte(bits >> 24)
		}
		return out
	}

	tensorMeta := map[string]safetensors.SafetensorMeta{}
	var data []byte
	put := func(name string, shape []uint64, raw []byte) {
		start := uint64(len(data))
		data = append(data, raw...)
		end := uint64(len(data))
		tensorMeta[name] = safetensors.SafetensorMeta{Dtype: "F32", Shape: shape, DataOffsets: []uint64{start, end}}
	}

	put("bert.embeddings.word_embeddings.weight", []uint64{vocab, h}, f32Bytes(vocab*h))
	put("bert.embeddings.position_embeddings.weight", []uint64{maxPos, h}, f32Bytes(maxPos*h))
	put("bert.embeddings.token_type_embeddings.weight", []uint64{2, h}, f32Bytes(2*h))
	put("bert.embeddings.LayerNorm.weight", []uint64{h}, f32Bytes(h))
	put("bert.embeddings.LayerNorm.bias", []uint64{h}, f32Bytes(h))
	put("bert.encoder.layer.0.attention.self.query.weight", []uint64{h, h}, f32Bytes(h*h))
	put("bert.encoder.layer.0.attention.self.query.bias", []uint64{h}, f32Bytes(h))
	put("bert.encoder.layer.0.attention.self.key.weight", []uint64{h, h}, f32Bytes(h*h))
	put("bert.encoder.layer.0.attention.self.value.weight", []uint64{h, h}, f32Bytes(h*h))
	put("bert.encoder.layer.0.attention.output.dense.weight", []uint64{h, h}, f32Bytes(h*h))
	put("bert.encoder.layer.0.attention.output.LayerNorm.weight", []uint64{h}, f32Bytes(h))
	put("bert.encoder.layer.0.attention.output.LayerNorm.bias", []uint64{h}, f32Bytes(h))
	put("bert.encoder.layer.0.intermediate.dense.weight", []uint64{inter, h}, f32Bytes(inter*h))
	put("bert.encoder.layer.0.output.dense.weight", []uint64{h, inter}, f32Bytes(h*inter))
	put("bert.encoder.layer.0.output.LayerNorm.weight", []uint64{h}, f32Bytes(h))
	put("bert.encoder.layer.0.output.LayerNorm.bias", []uint64{h}, f32Bytes(h))

	headerJSON, err := json.Marshal(tensorMeta)
	require.NoError(t, err)
	headerLen := uint64(len(headerJSON))
	buf := make([]byte, 8+headerLen+uint64(len(data)))
	binary.LittleEndian.PutUint64(buf[0:8], headerLen)
	copy(buf[8:8+headerLen], headerJSON)
	copy(buf[8+headerLen:], data)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644))

	cfg := map[string]any{
		"model_type":              "bert",
		"architectures":           []string{"BertModel"},
		"hidden_size":             h,
		"num_hidden_layers":       1,
		"num_attention_heads":     2,
		"intermediate_size":       inter,
		"vocab_size":              vocab,
		"max_position_embeddings": maxPos,
		"type_vocab_size":         2,
		"layer_norm_eps":          1e-12,
	}
	cfgBytes, err := json.Marshal(cfg)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644))

	vocabTokens := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo"}
	require.Len(t, vocabTokens, loadTestVocabSize)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(vocabTokens, "\n")+"\n"), 0o644))

	tokCfgBytes, err := json.Marshal(map[string]any{"do_lower_case": true})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), tokCfgBytes, 0o644))

	return dir
}

// TODO: add comment
func loadTestCPUDriver(t *testing.T) (backend.DriverContext, backend.MathEngine) {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	require.NotNil(t, g)
	require.NotNil(t, g.Driver)
	t.Cleanup(func() { _ = g.Close() })
	return backend.DriverContext{Driver: g.Driver}, g.Engine
}

func TestLoadCheckpoint(t *testing.T) {
	t.Run("loads a real synthetic HF checkpoint and returns a usable model", func(t *testing.T) {
		dir := synthesizeLoadTestCheckpointDir(t)
		ctx, eng := loadTestCPUDriver(t)

		model, err := loadCheckpoint(ctx, eng, dir, nil)
		require.NoError(t, err)
		require.NotNil(t, model)
		defer model.Close()

		assert.Equal(t, LOAD_TEST_HIDDEN_DIM, model.HiddenDim())

		vec, err := model.Embed("hello world")
		require.NoError(t, err)
		assert.Len(t, vec, LOAD_TEST_HIDDEN_DIM)
	})

	t.Run("doLowerCaseOverride is forwarded through to the tokenizer", func(t *testing.T) {
		dir := synthesizeLoadTestCheckpointDir(t)
		ctx, eng := loadTestCPUDriver(t)
		override := false

		model, err := loadCheckpoint(ctx, eng, dir, &override)
		require.NoError(t, err)
		defer model.Close()

		ids, err := model.TokenizeRaw("HELLO")
		require.NoError(t, err)
		require.Len(t, ids, 1)
		assert.EqualValues(t, 1, ids[0], "do_lower_case=false forced via override should leave HELLO unmatched against the lowercase-only vocab entry")
	})

	t.Run("nonexistent checkpoint directory errors", func(t *testing.T) {
		ctx, eng := loadTestCPUDriver(t)
		_, err := loadCheckpoint(ctx, eng, filepath.Join(t.TempDir(), "does-not-exist"), nil)
		assert.Error(t, err)
	})
}
