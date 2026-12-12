package encoder

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	SYNTH_HIDDEN_DIM = 8  // TODO: add info
	SYNTH_INTER_DIM  = 16 // TODO: add info
	SYNTH_VOCAB_SIZE = 12 // TODO: add info
	SYNTH_MAX_POS    = 16 // TODO: add info
)

// synthHFDirDims are the tiny fixture dimensions shared by every
// synthesizeHFCheckpointDir call below -- small enough that the whole
// forward pass (Load + Embed) runs in microseconds on the CPU backend, but
// real enough (a real safetensors file, real config.json/vocab.txt/
// tokenizer_config.json on disk) to exercise LoadFromHFDirectory's actual
// file-reading and tensor-name-mapping logic end to end.

// synthVocab is a tiny WordPiece vocabulary matching synthVocabSize, with
// "hello"/"world" lowercase-only so tokenizing an uppercase variant can
// distinguish do_lower_case=true from false in
// TestLoadFromHFDirectory's override tests below.
var synthVocab = []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo", "bar", "the", "a", "an"}

// TODO: add comment
func synthesizeHFCheckpointDir(t *testing.T, doLowerCase bool) string {
	t.Helper()
	dir := t.TempDir()
	writeSynthSafetensors(t, dir)
	writeSynthConfigJSON(t, dir)
	writeSynthVocabTxt(t, dir)
	writeSynthTokenizerConfig(t, dir, doLowerCase)
	return dir
}

func synthF32Bytes(n int) []byte {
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

// synthTensor is one raw tensor of a synthetic safetensors checkpoint.
type synthTensor = struct {
	Dtype string
	Shape []uint64
	Raw   []byte
}

func writeSynthSafetensors(t *testing.T, dir string) {
	t.Helper()
	buf := buildSyntheticSafetensors(t, synthTensorMap())
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644))
}

// synthTensorMap returns the tensors of the one-layer synthetic BERT
// checkpoint (element i of every tensor is 0.01*i).
func synthTensorMap() map[string]synthTensor {
	const h, inter, vocab, maxPos = SYNTH_HIDDEN_DIM, SYNTH_INTER_DIM, SYNTH_VOCAB_SIZE, SYNTH_MAX_POS

	return map[string]synthTensor{
		"bert.embeddings.word_embeddings.weight":                 {Dtype: "F32", Shape: []uint64{vocab, h}, Raw: synthF32Bytes(vocab * h)},
		"bert.embeddings.position_embeddings.weight":             {Dtype: "F32", Shape: []uint64{maxPos, h}, Raw: synthF32Bytes(maxPos * h)},
		"bert.embeddings.token_type_embeddings.weight":           {Dtype: "F32", Shape: []uint64{2, h}, Raw: synthF32Bytes(2 * h)},
		"bert.embeddings.LayerNorm.weight":                       {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.embeddings.LayerNorm.bias":                         {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.encoder.layer.0.attention.self.query.weight":       {Dtype: "F32", Shape: []uint64{h, h}, Raw: synthF32Bytes(h * h)},
		"bert.encoder.layer.0.attention.self.query.bias":         {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.encoder.layer.0.attention.self.key.weight":         {Dtype: "F32", Shape: []uint64{h, h}, Raw: synthF32Bytes(h * h)},
		"bert.encoder.layer.0.attention.self.value.weight":       {Dtype: "F32", Shape: []uint64{h, h}, Raw: synthF32Bytes(h * h)},
		"bert.encoder.layer.0.attention.output.dense.weight":     {Dtype: "F32", Shape: []uint64{h, h}, Raw: synthF32Bytes(h * h)},
		"bert.encoder.layer.0.attention.output.LayerNorm.weight": {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.encoder.layer.0.attention.output.LayerNorm.bias":   {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.encoder.layer.0.intermediate.dense.weight":         {Dtype: "F32", Shape: []uint64{inter, h}, Raw: synthF32Bytes(inter * h)},
		"bert.encoder.layer.0.output.dense.weight":               {Dtype: "F32", Shape: []uint64{h, inter}, Raw: synthF32Bytes(h * inter)},
		"bert.encoder.layer.0.output.LayerNorm.weight":           {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
		"bert.encoder.layer.0.output.LayerNorm.bias":             {Dtype: "F32", Shape: []uint64{h}, Raw: synthF32Bytes(h)},
	}
}

func writeSynthConfigJSON(t *testing.T, dir string) {
	t.Helper()
	cfg := map[string]any{
		"model_type":              "bert",
		"architectures":           []string{"BertModel"},
		"hidden_size":             SYNTH_HIDDEN_DIM,
		"num_hidden_layers":       1,
		"num_attention_heads":     2,
		"intermediate_size":       SYNTH_INTER_DIM,
		"vocab_size":              SYNTH_VOCAB_SIZE,
		"max_position_embeddings": SYNTH_MAX_POS,
		"type_vocab_size":         2,
		"layer_norm_eps":          1e-12,
	}
	b, err := json.Marshal(cfg)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644))
}

func writeSynthVocabTxt(t *testing.T, dir string) {
	t.Helper()
	require.Len(t, synthVocab, SYNTH_VOCAB_SIZE, "synthVocab must match synthVocabSize so token ids stay in range")
	require.NoError(t, os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(synthVocab, "\n")+"\n"), 0o644))
}

func writeSynthTokenizerConfig(t *testing.T, dir string, doLowerCase bool) {
	t.Helper()
	b, err := json.Marshal(map[string]any{"do_lower_case": doLowerCase})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), b, 0o644))
}

func TestLoadFromHFDirectory(t *testing.T) {
	t.Run("loads a real synthetic HF directory end to end", func(t *testing.T) {
		dir := synthesizeHFCheckpointDir(t, true)
		ctx, eng, _ := cpuTestEngine(t)

		model, extractor, closeFn, err := LoadFromHFDirectory(ctx, eng, dir, nil)
		require.NoError(t, err)
		require.NotNil(t, model)
		defer model.Close()

		assert.Equal(t, SYNTH_HIDDEN_DIM, model.HiddenDim())
		assert.Equal(t, SYNTH_MAX_POS, model.MaxPositionEmbeddings())

		_, ok := extractor.GetTensorInfo("token_embd.weight")
		assert.True(t, ok, "extractor should still resolve tensors before closeFn runs")
		require.NoError(t, closeFn())

		vec, err := model.Embed("hello world")
		require.NoError(t, err)
		assert.Len(t, vec, SYNTH_HIDDEN_DIM)
	})

	t.Run("also accepts a direct .safetensors file path instead of a directory", func(t *testing.T) {
		dir := synthesizeHFCheckpointDir(t, true)
		sfPath := filepath.Join(dir, "model.safetensors")
		ctx, eng, _ := cpuTestEngine(t)

		model, _, closeFn, err := LoadFromHFDirectory(ctx, eng, sfPath, nil)
		require.NoError(t, err)
		defer model.Close()
		defer closeFn()

		assert.Equal(t, SYNTH_HIDDEN_DIM, model.HiddenDim())
	})

	t.Run("doLowerCaseOverride=true lowercases even when tokenizer_config.json says false", func(t *testing.T) {
		dir := synthesizeHFCheckpointDir(t, false)
		ctx, eng, _ := cpuTestEngine(t)
		override := true

		model, _, closeFn, err := LoadFromHFDirectory(ctx, eng, dir, &override)
		require.NoError(t, err)
		defer model.Close()
		defer closeFn()

		ids, err := model.TokenizeRaw("HELLO")
		require.NoError(t, err)
		require.Len(t, ids, 1)
		wantID := int32(indexOf(synthVocab, "hello"))
		assert.Equal(t, wantID, ids[0], "uppercase input should match the lowercase vocab entry when lowercasing is forced on")
	})

	t.Run("nil override falls back to tokenizer_config.json's do_lower_case=false", func(t *testing.T) {
		dir := synthesizeHFCheckpointDir(t, false)
		ctx, eng, _ := cpuTestEngine(t)

		model, _, closeFn, err := LoadFromHFDirectory(ctx, eng, dir, nil)
		require.NoError(t, err)
		defer model.Close()
		defer closeFn()

		ids, err := model.TokenizeRaw("HELLO")
		require.NoError(t, err)
		require.Len(t, ids, 1)
		wantUnk := int32(indexOf(synthVocab, "[UNK]"))
		assert.Equal(t, wantUnk, ids[0], "uppercase input should NOT match the lowercase vocab entry when lowercasing stays off")
	})

	t.Run("malformed tokenizer_config.json falls back to the default do_lower_case instead of erroring", func(t *testing.T) {
		dir := synthesizeHFCheckpointDir(t, true)
		require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte("not valid json"), 0o644))
		ctx, eng, _ := cpuTestEngine(t)

		model, _, closeFn, err := LoadFromHFDirectory(ctx, eng, dir, nil)
		require.NoError(t, err)
		defer model.Close()
		defer closeFn()
	})

	t.Run("missing directory errors", func(t *testing.T) {
		ctx, eng, _ := cpuTestEngine(t)
		_, _, _, err := LoadFromHFDirectory(ctx, eng, filepath.Join(t.TempDir(), "does-not-exist"), nil)
		assert.Error(t, err)
	})

	t.Run("missing model.safetensors errors", func(t *testing.T) {
		dir := t.TempDir()
		ctx, eng, _ := cpuTestEngine(t)
		_, _, _, err := LoadFromHFDirectory(ctx, eng, dir, nil)
		assert.Error(t, err)
	})

	t.Run("missing vocab.txt and spm.model errors", func(t *testing.T) {
		dir := t.TempDir()
		writeSynthSafetensors(t, dir)
		writeSynthConfigJSON(t, dir)
		ctx, eng, _ := cpuTestEngine(t)
		_, _, _, err := LoadFromHFDirectory(ctx, eng, dir, nil)
		assert.Error(t, err)
	})
}

func indexOf(vocab []string, tok string) int {
	for i, v := range vocab {
		if v == tok {
			return i
		}
	}
	return -1
}

func TestLoadTokenizerForDirectory(t *testing.T) {
	t.Run("builds a WordPieceTokenizer when vocab.txt is present", func(t *testing.T) {
		dir := t.TempDir()
		writeSynthVocabTxt(t, dir)

		tok, err := loadTokenizerForDirectory(dir, nil)
		require.NoError(t, err)
		assert.EqualValues(t, indexOf(synthVocab, "[CLS]"), tok.ClsID())
		assert.EqualValues(t, indexOf(synthVocab, "[SEP]"), tok.SepID())
	})

	t.Run("doLowerCaseOverride wins over tokenizer_config.json", func(t *testing.T) {
		dir := t.TempDir()
		writeSynthVocabTxt(t, dir)
		writeSynthTokenizerConfig(t, dir, false)
		override := true

		tok, err := loadTokenizerForDirectory(dir, &override)
		require.NoError(t, err)
		ids, err := tok.Encode("HELLO", false, false)
		require.NoError(t, err)
		require.Len(t, ids, 1)
		assert.EqualValues(t, indexOf(synthVocab, "hello"), ids[0])
	})

	t.Run("falls back to tokenizer_config.json when override is nil", func(t *testing.T) {
		dir := t.TempDir()
		writeSynthVocabTxt(t, dir)
		writeSynthTokenizerConfig(t, dir, true)

		tok, err := loadTokenizerForDirectory(dir, nil)
		require.NoError(t, err)
		ids, err := tok.Encode("HELLO", false, false)
		require.NoError(t, err)
		require.Len(t, ids, 1)
		assert.EqualValues(t, indexOf(synthVocab, "hello"), ids[0])
	})

	t.Run("defaults to do_lower_case=true when no tokenizer_config.json exists", func(t *testing.T) {
		dir := t.TempDir()
		writeSynthVocabTxt(t, dir)

		tok, err := loadTokenizerForDirectory(dir, nil)
		require.NoError(t, err)
		ids, err := tok.Encode("HELLO", false, false)
		require.NoError(t, err)
		require.Len(t, ids, 1)
		assert.EqualValues(t, indexOf(synthVocab, "hello"), ids[0])
	})

	t.Run("selects the spm.model path when vocab.txt is absent, propagating a real parse error for invalid bytes", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "spm.model"), []byte("not a real sentencepiece model"), 0o644))

		_, err := loadTokenizerForDirectory(dir, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "spm.model")
	})

	t.Run("errors when neither vocab.txt nor spm.model exists", func(t *testing.T) {
		dir := t.TempDir()
		_, err := loadTokenizerForDirectory(dir, nil)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "no vocab.txt or spm.model found")
	})
}

func TestLoadVocabTxt(t *testing.T) {
	t.Run("reads one token per line in order", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "vocab.txt")
		require.NoError(t, os.WriteFile(path, []byte("[PAD]\n[UNK]\r\nhello\nworld\n"), 0o644))

		vocab, err := loadVocabTxt(path)
		require.NoError(t, err)
		assert.Equal(t, []string{"[PAD]", "[UNK]", "hello", "world"}, vocab)
	})

	t.Run("empty file errors instead of returning an empty vocabulary", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "vocab.txt")
		require.NoError(t, os.WriteFile(path, []byte(""), 0o644))

		_, err := loadVocabTxt(path)
		assert.Error(t, err)
	})

	t.Run("nonexistent file errors", func(t *testing.T) {
		_, err := loadVocabTxt(filepath.Join(t.TempDir(), "missing.txt"))
		assert.Error(t, err)
	})
}

func TestReadDoLowerCase(t *testing.T) {
	writeCfg := func(t *testing.T, contents string) string {
		t.Helper()
		dir := t.TempDir()
		path := filepath.Join(dir, "tokenizer_config.json")
		require.NoError(t, os.WriteFile(path, []byte(contents), 0o644))
		return path
	}

	t.Run("reads do_lower_case=true", func(t *testing.T) {
		path := writeCfg(t, `{"do_lower_case": true}`)
		v, ok := readDoLowerCase(path)
		assert.True(t, ok)
		assert.True(t, v)
	})

	t.Run("reads do_lower_case=false", func(t *testing.T) {
		path := writeCfg(t, `{"do_lower_case": false}`)
		v, ok := readDoLowerCase(path)
		assert.True(t, ok)
		assert.False(t, v)
	})

	t.Run("missing file returns ok=false", func(t *testing.T) {
		v, ok := readDoLowerCase(filepath.Join(t.TempDir(), "missing.json"))
		assert.False(t, ok)
		assert.False(t, v)
	})

	t.Run("malformed JSON returns ok=false", func(t *testing.T) {
		path := writeCfg(t, `not valid json`)
		v, ok := readDoLowerCase(path)
		assert.False(t, ok)
		assert.False(t, v)
	})

	t.Run("JSON without the field returns ok=false", func(t *testing.T) {
		path := writeCfg(t, `{"model_max_length": 512}`)
		v, ok := readDoLowerCase(path)
		assert.False(t, ok)
		assert.False(t, v)
	})
}
