package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TODO: add comment
func TestResolveGenerationStopIDs(t *testing.T) {
	writeJSON := func(t *testing.T, dir, name, content string) {
		t.Helper()
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644))
	}

	t.Run("generation_config.json array (olmOCR-2/Qwen2.5-style)", func(t *testing.T) {
		dir := t.TempDir()
		writeJSON(t, dir, "generation_config.json", `{"eos_token_id": [151645, 151643], "temperature": 1e-6}`)
		ids, err := resolveGenerationStopIDs(dir)
		require.NoError(t, err)
		assert.ElementsMatch(t, []int32{151645, 151643}, ids)
	})

	t.Run("generation_config.json single integer", func(t *testing.T) {
		dir := t.TempDir()
		writeJSON(t, dir, "generation_config.json", `{"eos_token_id": 2}`)
		ids, err := resolveGenerationStopIDs(dir)
		require.NoError(t, err)
		assert.Equal(t, []int32{2}, ids)
	})

	t.Run("falls back to config.json when generation_config.json is absent", func(t *testing.T) {
		dir := t.TempDir()
		writeJSON(t, dir, "config.json", `{"eos_token_id": 151645, "hidden_size": 3584}`)
		ids, err := resolveGenerationStopIDs(dir)
		require.NoError(t, err)
		assert.Equal(t, []int32{151645}, ids)
	})

	t.Run("falls back to config.json when generation_config.json has no eos_token_id", func(t *testing.T) {
		dir := t.TempDir()
		writeJSON(t, dir, "generation_config.json", `{"temperature": 1.0}`)
		writeJSON(t, dir, "config.json", `{"eos_token_id": 7}`)
		ids, err := resolveGenerationStopIDs(dir)
		require.NoError(t, err)
		assert.Equal(t, []int32{7}, ids)
	})

	t.Run("neither file present: no error, no ids", func(t *testing.T) {
		dir := t.TempDir()
		ids, err := resolveGenerationStopIDs(dir)
		require.NoError(t, err)
		assert.Empty(t, ids)
	})
}

func tokenizerGGUFMeta() map[string]any {
	return map[string]any{
		"general.architecture":        "llama",
		"tokenizer.ggml.model":        "llama",
		"tokenizer.ggml.tokens":       []string{"<unk>", "<s>", "</s>", "[PAD]", "<|im_start|>", "hello", "world", "he", "llo"},
		"tokenizer.ggml.scores":       []float32{0, 0, 0, 0, 0, -1, -2, -3, -4},
		"tokenizer.ggml.bos_token_id": uint32(1),
		"tokenizer.ggml.eos_token_id": uint32(2),
		"general.alignment":           uint32(32),
	}
}

func parseTokenizerGGUF(t *testing.T, mutate func(map[string]any)) *gguf.Reader {
	t.Helper()
	meta := tokenizerGGUFMeta()
	if mutate != nil {
		mutate(meta)
	}
	r, err := gguf.ParseBytes(createTestGGUF(t, meta, nil))
	require.NoError(t, err)
	t.Cleanup(func() { r.Close() })
	return r
}

func TestLoadTokenizer(t *testing.T) {
	t.Run("builds a tokenizer from the metadata of a checkpoint", func(t *testing.T) {
		tok, err := LoadTokenizer(parseTokenizerGGUF(t, nil))
		require.NoError(t, err)
		require.NotNil(t, tok)
		assert.Equal(t, 9, tok.VocabSize())
		assert.Equal(t, int32(2), tok.EosID())
		assert.True(t, tok.IsStopToken(2))
	})
	t.Run("angle and square bracket tokens are special", func(t *testing.T) {
		tok, err := LoadTokenizer(parseTokenizerGGUF(t, nil))
		require.NoError(t, err)
		assert.Equal(t, int32(3), tok.LookupToken("[PAD]"))
		assert.Equal(t, int32(4), tok.LookupToken("<|im_start|>"))
		ids, err := tok.Encode("<|im_start|>", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{4}, ids, "a special token is one token and is not split into pieces")
	})
	t.Run("a checkpoint without a vocabulary is an error", func(t *testing.T) {
		tok, err := LoadTokenizer(parseTokenizerGGUF(t, func(m map[string]any) {
			delete(m, "tokenizer.ggml.tokens")
			delete(m, "tokenizer.ggml.scores")
		}))
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to extract tokenizer vocabulary")
		assert.Nil(t, tok)
	})
	t.Run("the BOS and EOS ids of the metadata override the defaults", func(t *testing.T) {
		tok, err := LoadTokenizer(parseTokenizerGGUF(t, func(m map[string]any) {
			m["tokenizer.ggml.eos_token_id"] = uint32(4)
		}))
		require.NoError(t, err)
		assert.Equal(t, int32(4), tok.EosID())
	})

	t.Run("a nil reader is an error", func(t *testing.T) {
		_, errTok := LoadTokenizer(nil)
		assert.Error(t, errTok)
	})
}

func Test_getQuantString(t *testing.T) {
	for _, tc := range []struct {
		typ  uint32
		want string
	}{{2, "q4_0"}, {12, "q4_k"}, {14, "q6_k"}, {8, "q8_0"}, {142, "pq2_0"}, {0, "q4_k"}, {999, "q4_k"}} {
		assert.Equal(t, tc.want, getQuantString(tc.typ), "type %d", tc.typ)
	}
}

func TestModelRunner_EnsureBuffers(t *testing.T) {
	t.Run("creates the runner and the activation pool on first use", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.vmRunner = nil
		require.NoError(t, mr.EnsureBuffers(1<<20))
		require.NotNil(t, mr.vmRunner)
		require.NotNil(t, mr.actPool)
		assert.Equal(t, int(mr.actPool.Size()), mr.actPoolSize)
		assert.GreaterOrEqual(t, mr.actPoolSize, 1<<20, "the pool holds at least the requested bytes")
	})
	t.Run("a non-positive size takes the default of four megabytes of floats", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.vmRunner = nil
		require.NoError(t, mr.EnsureBuffers(0))
		assert.GreaterOrEqual(t, mr.actPoolSize, 1048576*4)
	})
	t.Run("asking again with a smaller size keeps the pool", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		mr.vmRunner = nil
		require.NoError(t, mr.EnsureBuffers(2<<20))
		first := mr.actPoolSize
		require.NoError(t, mr.EnsureBuffers(1<<10))
		assert.GreaterOrEqual(t, mr.actPoolSize, first/2)
	})
}

func TestModelRunner_syncPLEBuffers(t *testing.T) {
	t.Run("nothing to do without a VM runner or an embedder", func(t *testing.T) {
		assert.NotPanics(t, func() {
			(&ModelRunner{}).syncPLEBuffers()
			mr := newSyntheticGemma4Runner(t)
			mr.vmRunner = nil
			mr.syncPLEBuffers()
		})
	})
	t.Run("hands the PLE tables to the VM runner", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		if mr.pleEmbedder == nil {
			t.Skip("the synthetic checkpoint has no PLE tensors")
		}
		require.NoError(t, mr.EnsureBuffers(1<<20))
		assert.NotPanics(t, mr.syncPLEBuffers)
	})
}

func TestModelRunner_ActPool(t *testing.T) {
	assert.Nil(t, (&ModelRunner{}).ActPool())
	mr := newSyntheticGemma4Runner(t)
	require.NoError(t, mr.EnsureBuffers(1<<20))
	assert.Equal(t, mr.actPool, mr.ActPool())
	assert.NotNil(t, mr.ActPool())
}

func TestModelRunner_DStatePtr(t *testing.T) {
	assert.Nil(t, (&ModelRunner{}).DStatePtr())
	g, _ := newCPUCtx(t)
	p, err := g.Driver.Alloc(64)
	require.NoError(t, err)
	defer g.Driver.Free(p)
	assert.Equal(t, p, (&ModelRunner{dStatePtr: p}).DStatePtr())
}

// TODO: add comment
func TestLoadTokenizerFromJSON(t *testing.T) {
	dir := t.TempDir()
	tokJSON := `{
		"vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "hello": 4},
		"added_tokens": [{"id": 5, "content": "<|endoftext|>", "special": true}]
	}`
	path := filepath.Join(dir, "tokenizer.json")
	require.NoError(t, os.WriteFile(path, []byte(tokJSON), 0o644))

	tok, err := LoadTokenizerFromJSON(path)
	require.NoError(t, err)
	require.NotNil(t, tok)

	assert.True(t, tok.IsStopToken(5))
	assert.Equal(t, int32(5), tok.EosID())
	assert.False(t, tok.IsStopToken(49407))

	t.Run("a missing file is an error", func(t *testing.T) {
		tok, err := LoadTokenizerFromJSON(filepath.Join(t.TempDir(), "absent.json"))
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to extract tokenizer vocabulary from JSON")
		assert.Nil(t, tok)
	})

	t.Run("an empty vocabulary is an error", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "tokenizer.json")
		require.NoError(t, os.WriteFile(path, []byte(`{"vocab": {}, "added_tokens": []}`), 0o644))
		tok, err := LoadTokenizerFromJSON(path)
		require.Error(t, err)
		assert.Nil(t, tok)
	})

	t.Run("bracket tokens are special", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "tokenizer.json")
		require.NoError(t, os.WriteFile(path, []byte(`{"vocab": {"[CLS]": 0, "a": 1, "<s>": 2, "plain": 3}, "added_tokens": []}`), 0o644))
		tok, err := LoadTokenizerFromJSON(path)
		require.NoError(t, err)
		assert.Equal(t, int32(0), tok.LookupToken("[CLS]"))
		assert.Equal(t, 4, tok.VocabSize())
	})

	t.Run("a flat vocabulary file", func(t *testing.T) {

		tmpDir := t.TempDir()
		vocabPath := filepath.Join(tmpDir, "vocab.json")
		require.NoError(t, os.WriteFile(vocabPath, []byte(`{"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4}`), 0644))
		tok, errTokJSON := LoadTokenizerFromJSON(vocabPath)
		require.NoError(t, errTokJSON)
		assert.NotNil(t, tok)
	})
}
