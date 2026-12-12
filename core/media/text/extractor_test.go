package text

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExtractFromGGUF(t *testing.T) {
	t.Run("complete metadata", func(t *testing.T) {
		reader := createExtractorTestGGUF(t, map[string]any{
			"tokenizer.ggml.model":            "llama",
			"tokenizer.ggml.tokens":           []string{"<unk>", "<s>", "</s>", "hello", "world"},
			"tokenizer.ggml.scores":           []float32{0, 0, 0, 0.5, 0.8},
			"tokenizer.ggml.merges":           []string{"h e", "l l"},
			"tokenizer.ggml.bos_token_id":     uint32(1),
			"tokenizer.ggml.eos_token_id":     uint32(2),
			"tokenizer.ggml.padding_token_id": uint32(3),
			"tokenizer.ggml.unknown_token_id": uint32(4),
		})
		vocab, err := ExtractFromGGUF(reader)
		require.NoError(t, err)
		require.NotNil(t, vocab)
		assert.Equal(t, 5, vocab.Size())
		assert.Equal(t, MODEL_TYPE_UNIGRAM, vocab.ModelType)
		assert.Equal(t, []float32{0, 0, 0, 0.5, 0.8}, vocab.Scores)
		assert.Equal(t, map[string]int{"h e": 0, "l l": 1}, vocab.BPEMerges)
		assert.Equal(t, 1, vocab.SpecialTokens.BOS)
		assert.Equal(t, 2, vocab.SpecialTokens.EOS)
		assert.Equal(t, 3, vocab.SpecialTokens.PAD)
		assert.Equal(t, 4, vocab.SpecialTokens.UNK)
		id, ok := vocab.LookupID("hello")
		assert.True(t, ok)
		assert.Equal(t, 3, id)
	})
	t.Run("nil reader", func(t *testing.T) {
		vocab, err := ExtractFromGGUF(nil)
		assert.ErrorContains(t, err, "reader is nil")
		assert.Nil(t, vocab)
	})
	t.Run("model type detection", func(t *testing.T) {
		tests := []struct {
			model string
			want  VocabModelType
		}{
			{"llama", MODEL_TYPE_UNIGRAM},
			{"UNIGRAM", MODEL_TYPE_UNIGRAM},
			{"gpt2", MODEL_TYPE_BPE},
			{"", MODEL_TYPE_BPE},
		}
		for _, tt := range tests {
			t.Run(tt.model, func(t *testing.T) {
				meta := map[string]any{"tokenizer.ggml.tokens": []string{"a"}}
				if tt.model != "" {
					meta["tokenizer.ggml.model"] = tt.model
				}
				vocab, err := ExtractFromGGUF(createExtractorTestGGUF(t, meta))
				require.NoError(t, err)
				assert.Equal(t, tt.want, vocab.ModelType)
			})
		}
	})
	t.Run("clip token key is used as fallback", func(t *testing.T) {
		reader := createExtractorTestGGUF(t, map[string]any{"clip.tokenizer.tokens": []string{"a</w>", "b</w>"}})
		vocab, err := ExtractFromGGUF(reader)
		require.NoError(t, err)
		assert.Equal(t, 2, vocab.Size())
	})
	t.Run("no tokens gives an empty vocabulary", func(t *testing.T) {
		vocab, err := ExtractFromGGUF(createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.model": "gpt2"}))
		require.NoError(t, err)
		assert.Equal(t, 0, vocab.Size())
	})
	t.Run("missing scores default to zero", func(t *testing.T) {
		reader := createExtractorTestGGUF(t, map[string]any{
			"tokenizer.ggml.tokens": []string{"a", "b", "c"},
			"tokenizer.ggml.scores": []float32{1.5},
		})
		vocab, err := ExtractFromGGUF(reader)
		require.NoError(t, err)
		assert.Equal(t, []float32{1.5, 0, 0}, vocab.Scores)
	})
	t.Run("special ids keep their defaults when absent", func(t *testing.T) {
		vocab, err := ExtractFromGGUF(createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"a"}}))
		require.NoError(t, err)
		assert.Equal(t, 49406, vocab.SpecialTokens.BOS)
		assert.Equal(t, 49407, vocab.SpecialTokens.EOS)
		assert.Equal(t, 0, vocab.SpecialTokens.UNK)
	})
}

func Test_applyAddedTokens(t *testing.T) {
	raw := func(s string) map[string]json.RawMessage {
		return map[string]json.RawMessage{"added_tokens": json.RawMessage(s)}
	}
	t.Run("adds tokens with their ids", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		applyAddedTokens(v, raw(`[{"id":3,"content":"<|im_start|>","special":true},{"id":4,"content":"<|im_end|>"}]`))
		require.Equal(t, 5, v.Size())
		assert.Equal(t, "<|im_start|>", v.IDToToken[3])
		assert.Equal(t, "<|im_end|>", v.IDToToken[4])
	})
	t.Run("no added_tokens key", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		applyAddedTokens(v, map[string]json.RawMessage{})
		assert.Equal(t, 0, v.Size())
	})
	t.Run("malformed added_tokens are ignored", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		applyAddedTokens(v, raw(`{"not":"an array"}`))
		assert.Equal(t, 0, v.Size())
	})
	t.Run("empty content is skipped", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		applyAddedTokens(v, raw(`[{"id":0,"content":""},{"id":1,"content":"x"}]`))
		assert.Equal(t, 2, v.Size())
		assert.Equal(t, "", v.IDToToken[0])
		assert.Equal(t, "x", v.IDToToken[1])
	})
	t.Run("an added token replaces the vocab entry with the same id", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("old", 1, 0)
		applyAddedTokens(v, raw(`[{"id":1,"content":"new"}]`))
		assert.Equal(t, "new", v.IDToToken[1])
	})
}

func TestExtractFromJSON(t *testing.T) {
	t.Run("direct token map", func(t *testing.T) {
		v, err := ExtractFromJSON(writeTempFile(t, "direct.json", `{"<unk>": 0, "<s>": 1, "hello": 2}`))
		require.NoError(t, err)
		assert.Equal(t, 3, v.Size())
		id, ok := v.LookupID("hello")
		assert.True(t, ok)
		assert.Equal(t, 2, id)
	})
	t.Run("nested vocab key", func(t *testing.T) {
		v, err := ExtractFromJSON(writeTempFile(t, "nested.json", `{"vocab": {"<unk>": 0, "world": 1}}`))
		require.NoError(t, err)
		assert.Equal(t, 2, v.Size())
	})
	t.Run("nested model vocab", func(t *testing.T) {
		v, err := ExtractFromJSON(writeTempFile(t, "model.json", `{"model": {"vocab": {"<unk>": 0, "deepmind": 1}}}`))
		require.NoError(t, err)
		assert.Equal(t, 2, v.Size())
	})
	t.Run("added tokens extend the vocabulary", func(t *testing.T) {
		p := writeTempFile(t, "tokenizer.json", `{
			"model": {"vocab": {"<unk>": 0, "hello": 1, "world": 2}},
			"added_tokens": [
				{"id": 3, "content": "<|im_start|>", "special": true},
				{"id": 4, "content": "<|im_end|>", "special": true}
			]
		}`)
		v, err := ExtractFromJSON(p)
		require.NoError(t, err)
		require.Greater(t, len(v.IDToToken), 4)
		assert.Equal(t, "<|im_start|>", v.IDToToken[3])
		assert.Equal(t, "<|im_end|>", v.IDToToken[4])
	})
	t.Run("added tokens also apply to the top level vocab key", func(t *testing.T) {
		p := writeTempFile(t, "t.json", `{"vocab": {"a": 0}, "added_tokens": [{"id": 1, "content": "<x>"}]}`)
		v, err := ExtractFromJSON(p)
		require.NoError(t, err)
		assert.Equal(t, 2, v.Size())
	})
	t.Run("a vocab that is not a map falls through to the model", func(t *testing.T) {
		p := writeTempFile(t, "t.json", `{"vocab": ["a"], "model": {"vocab": {"b": 0}}}`)
		v, err := ExtractFromJSON(p)
		require.NoError(t, err)
		assert.Equal(t, 1, v.Size())
		assert.Equal(t, "b", v.IDToToken[0])
	})
	t.Run("unrecognised json gives an empty vocabulary", func(t *testing.T) {
		for _, content := range []string{`{}`, `{"other": {}}`, `not json`, `[1,2]`, ``} {
			v, err := ExtractFromJSON(writeTempFile(t, "x.json", content))
			require.NoError(t, err, content)
			assert.Equal(t, 0, v.Size(), content)
		}
	})
	t.Run("model type is bpe", func(t *testing.T) {
		v, err := ExtractFromJSON(writeTempFile(t, "x.json", `{"a": 0}`))
		require.NoError(t, err)
		assert.Equal(t, MODEL_TYPE_BPE, v.ModelType)
	})
	t.Run("missing file", func(t *testing.T) {
		v, err := ExtractFromJSON(filepath.Join(t.TempDir(), "missing.json"))
		assert.ErrorContains(t, err, "failed to read tokenizer json file")
		assert.Nil(t, v)
	})
}

func TestExtractFromMerges(t *testing.T) {
	t.Run("ranks follow line order and comments are skipped", func(t *testing.T) {
		vocab := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		p := writeTempFile(t, "merges.txt", "# version: 0.2\nh e\n\n  l l  \n# comment\nhe ll\n")
		require.NoError(t, ExtractFromMerges(p, vocab))
		assert.Equal(t, map[string]int{"h e": 0, "l l": 1, "he ll": 2}, vocab.BPEMerges)
	})
	t.Run("windows line endings", func(t *testing.T) {
		vocab := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		require.NoError(t, ExtractFromMerges(writeTempFile(t, "m.txt", "a b\r\nc d\r\n"), vocab))
		assert.Equal(t, map[string]int{"a b": 0, "c d": 1}, vocab.BPEMerges)
	})
	t.Run("empty file", func(t *testing.T) {
		vocab := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		require.NoError(t, ExtractFromMerges(writeTempFile(t, "m.txt", ""), vocab))
		assert.Empty(t, vocab.BPEMerges)
	})
	t.Run("existing merges are kept", func(t *testing.T) {
		vocab := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		vocab.AddMerge("x y", 9)
		require.NoError(t, ExtractFromMerges(writeTempFile(t, "m.txt", "a b\n"), vocab))
		assert.Len(t, vocab.BPEMerges, 2)
		assert.Equal(t, 9, vocab.BPEMerges["x y"])
	})
	t.Run("nil vocabulary", func(t *testing.T) {
		err := ExtractFromMerges(writeTempFile(t, "m.txt", "a b\n"), nil)
		assert.ErrorContains(t, err, "vocab is nil")
	})
	t.Run("missing file", func(t *testing.T) {
		err := ExtractFromMerges(filepath.Join(t.TempDir(), "missing.txt"), NewUnifiedVocabulary(MODEL_TYPE_BPE))
		assert.ErrorContains(t, err, "failed to read merges file")
	})
}

func TestExtractCLIPVocabulary(t *testing.T) {
	t.Run("vocabulary and merges", func(t *testing.T) {
		vocabPath := writeTempFile(t, "vocab.json", `{"<unk>": 0, "hello": 1}`)
		mergesPath := writeTempFile(t, "merges.txt", "# version\nh e\nl l\n")
		v, err := ExtractCLIPVocabulary(vocabPath, mergesPath)
		require.NoError(t, err)
		assert.Equal(t, 2, v.Size())
		assert.Len(t, v.BPEMerges, 2)
	})
	t.Run("no merges path", func(t *testing.T) {
		v, err := ExtractCLIPVocabulary(writeTempFile(t, "vocab.json", `{"a": 0}`), "")
		require.NoError(t, err)
		assert.Equal(t, 1, v.Size())
		assert.Empty(t, v.BPEMerges)
	})
	t.Run("a missing merges file is ignored", func(t *testing.T) {
		v, err := ExtractCLIPVocabulary(writeTempFile(t, "vocab.json", `{"a": 0}`), filepath.Join(t.TempDir(), "nope.txt"))
		require.NoError(t, err)
		assert.Equal(t, 1, v.Size())
	})
	t.Run("a missing vocabulary file is an error", func(t *testing.T) {
		v, err := ExtractCLIPVocabulary(filepath.Join(t.TempDir(), "nope.json"), "")
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.Nil(t, v)
	})
}

func TestExtractWithFallback(t *testing.T) {
	fallback := func(called *bool) func(*UnifiedVocabulary) {
		return func(v *UnifiedVocabulary) {
			*called = true
			v.AddToken("fallback", 0, 0)
		}
	}
	t.Run("fallback is used when nothing else is available", func(t *testing.T) {
		called := false
		v := ExtractWithFallback(nil, "", fallback(&called))
		require.NotNil(t, v)
		assert.True(t, called)
		assert.Equal(t, 1, v.Size())
	})
	t.Run("no fallback function gives an empty vocabulary", func(t *testing.T) {
		v := ExtractWithFallback(nil, "", nil)
		require.NotNil(t, v)
		assert.Equal(t, 0, v.Size())
		assert.Equal(t, MODEL_TYPE_BPE, v.ModelType)
	})
	t.Run("gguf wins over json", func(t *testing.T) {
		called := false
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"<unk>", "<s>"}})
		jsonPath := writeTempFile(t, "v.json", `{"a": 0, "b": 1, "c": 2}`)
		v := ExtractWithFallback(reader, jsonPath, fallback(&called))
		assert.Equal(t, 2, v.Size())
		assert.False(t, called)
	})
	t.Run("a gguf without tokens falls through to json", func(t *testing.T) {
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.model": "gpt2"})
		jsonPath := writeTempFile(t, "v.json", `{"a": 0, "b": 1, "c": 2}`)
		v := ExtractWithFallback(reader, jsonPath, nil)
		assert.Equal(t, 3, v.Size())
	})
	t.Run("json only", func(t *testing.T) {
		called := false
		v := ExtractWithFallback(nil, writeTempFile(t, "v.json", `{"<unk>": 0, "test": 1}`), fallback(&called))
		assert.Equal(t, 2, v.Size())
		assert.False(t, called)
	})
	t.Run("an unreadable json falls back", func(t *testing.T) {
		called := false
		v := ExtractWithFallback(nil, filepath.Join(t.TempDir(), "missing.json"), fallback(&called))
		assert.True(t, called)
		assert.Equal(t, 1, v.Size())
	})
	t.Run("an empty json falls back", func(t *testing.T) {
		called := false
		v := ExtractWithFallback(nil, writeTempFile(t, "v.json", `{}`), fallback(&called))
		assert.True(t, called)
		assert.Equal(t, 1, v.Size())
	})
}
