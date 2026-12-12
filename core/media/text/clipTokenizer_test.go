package text

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newClipTestVocab: hello</w>=100 world</w>=101 !=102 un=103 seen</w>=104.
func newClipTestVocab() *UnifiedVocabulary {
	u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	u.AddToken("hello</w>", 100, 0)
	u.AddToken("world</w>", 101, 0)
	u.AddToken("!", 102, 0)
	u.AddToken("un", 103, 0)
	u.AddToken("seen</w>", 104, 0)
	return u
}

func newClipTestTokenizer() *CLIPTokenizer {
	tok := NewCLIPTokenizer()
	tok.SetVocabulary(newClipTestVocab())
	return tok
}

// isolateClipSearchPaths moves into an empty temp dir so the relative
// .cache/openai_clip lookups of the tokenizer cannot find a real vocabulary.
func isolateClipSearchPaths(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Chdir(dir)
	return dir
}

func writeClipCache(t *testing.T, dir, vocabJSON, merges string) {
	t.Helper()
	cache := filepath.Join(dir, ".cache", "openai_clip")
	require.NoError(t, os.MkdirAll(cache, 0o755))
	if vocabJSON != "" {
		require.NoError(t, os.WriteFile(filepath.Join(cache, "vocab.json"), []byte(vocabJSON), 0o644))
	}
	if merges != "" {
		require.NoError(t, os.WriteFile(filepath.Join(cache, "merges.txt"), []byte(merges), 0o644))
	}
}

func TestNewCLIPTokenizer(t *testing.T) {
	t.Run("defaults match the openai clip tokenizer", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		require.NotNil(t, tok)
		assert.Equal(t, 49406, tok.startTokenID)
		assert.Equal(t, 49407, tok.endTokenID)
		assert.Equal(t, 49407, tok.padTokenID)
		assert.Equal(t, 77, tok.maxSeqLen)
	})
	t.Run("vocabularies start empty", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		assert.Empty(t, tok.Vocab())
		require.NotNil(t, tok.uniVocab)
		assert.Equal(t, 0, tok.uniVocab.Size())
		assert.Equal(t, MODEL_TYPE_BPE, tok.uniVocab.ModelType)
	})
	t.Run("instances do not share state", func(t *testing.T) {
		a, b := NewCLIPTokenizer(), NewCLIPTokenizer()
		a.SetVocabulary(newClipTestVocab())
		assert.NotEmpty(t, a.Vocab())
		assert.Empty(t, b.Vocab())
	})
}

func TestCLIPTokenizer_Vocab(t *testing.T) {
	t.Run("empty before loading", func(t *testing.T) {
		assert.NotNil(t, NewCLIPTokenizer().Vocab())
		assert.Empty(t, NewCLIPTokenizer().Vocab())
	})
	t.Run("returns the live map", func(t *testing.T) {
		tok := newClipTestTokenizer()
		assert.Equal(t, 100, tok.Vocab()["hello</w>"])
		tok.Vocab()["extra"] = 5
		assert.Equal(t, 5, tok.vocab["extra"])
	})
}

func TestCLIPTokenizer_populateVocab(t *testing.T) {
	t.Run("nil and empty vocabularies are ignored", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		before := tok.uniVocab
		tok.populateVocab(nil)
		tok.populateVocab(NewUnifiedVocabulary(MODEL_TYPE_BPE))
		assert.Same(t, before, tok.uniVocab)
		assert.Empty(t, tok.Vocab())
	})
	t.Run("tokens and lowercase variants are registered", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("Cat", 7, 0)
		tok := NewCLIPTokenizer()
		tok.populateVocab(u)
		assert.Equal(t, 7, tok.vocab["Cat"])
		assert.Equal(t, 7, tok.vocab["cat"])
		assert.Same(t, u, tok.uniVocab)
	})
	t.Run("word end markers add a clean alias", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("Dog</w>", 8, 0)
		tok := NewCLIPTokenizer()
		tok.populateVocab(u)
		assert.Equal(t, 8, tok.vocab["Dog</w>"])
		assert.Equal(t, 8, tok.vocab["dog</w>"])
		assert.Equal(t, 8, tok.vocab["dog"])
	})
	t.Run("an alias does not override an existing token", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("a", 1, 0)
		u.AddToken("a</w>", 2, 0)
		tok := NewCLIPTokenizer()
		tok.populateVocab(u)
		assert.Equal(t, 1, tok.vocab["a"])
		assert.Equal(t, 2, tok.vocab["a</w>"])
	})
	t.Run("empty tokens are skipped", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("x", 3, 0)
		tok := NewCLIPTokenizer()
		tok.populateVocab(u)
		_, has := tok.vocab[""]
		assert.False(t, has)
	})
}

func TestCLIPTokenizer_SetVocabulary(t *testing.T) {
	t.Run("loads the vocabulary", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		u := newClipTestVocab()
		tok.SetVocabulary(u)
		assert.Same(t, u, tok.uniVocab)
		assert.Equal(t, 101, tok.Vocab()["world</w>"])
	})
	t.Run("nil keeps the current vocabulary", func(t *testing.T) {
		tok := newClipTestTokenizer()
		tok.SetVocabulary(nil)
		assert.Equal(t, 100, tok.Vocab()["hello</w>"])
	})
	t.Run("a second vocabulary is merged into the map", func(t *testing.T) {
		tok := newClipTestTokenizer()
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("new</w>", 200, 0)
		tok.SetVocabulary(u)
		assert.Equal(t, 200, tok.Vocab()["new</w>"])
		assert.Equal(t, 100, tok.Vocab()["hello</w>"])
	})
}

func TestCLIPTokenizer_SetVocabularyFiles(t *testing.T) {
	t.Run("delegates to InitFromFiles", func(t *testing.T) {
		vocabPath := writeTempFile(t, "vocab.json", `{"<start_of_text>": 49406, "cat</w>": 1000}`)
		mergesPath := writeTempFile(t, "merges.txt", "# version: 0.2\nc a\n")
		tok := NewCLIPTokenizer()
		tok.SetVocabularyFiles(vocabPath, mergesPath)
		assert.Equal(t, 1000, tok.Vocab()["cat</w>"])
		assert.Len(t, tok.uniVocab.BPEMerges, 1)
	})
	t.Run("missing files leave the tokenizer empty", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		tok.SetVocabularyFiles(filepath.Join(t.TempDir(), "x.json"), "")
		assert.Empty(t, tok.Vocab())
	})
}

func TestCLIPTokenizer_InitFromFiles(t *testing.T) {
	t.Run("vocabulary and merges are loaded", func(t *testing.T) {
		vocabPath := writeTempFile(t, "vocab.json", `{"<start_of_text>": 49406, "<end_of_text>": 49407, "cat</w>": 1000}`)
		mergesPath := writeTempFile(t, "merges.txt", "# version: 0.2\nc a\nca t</w>\n")
		tok := NewCLIPTokenizer()
		tok.InitFromFiles(vocabPath, mergesPath)
		assert.Equal(t, 1000, tok.Vocab()["cat</w>"])
		assert.Equal(t, 1000, tok.Vocab()["cat"])
		rank, ok := tok.uniVocab.LookupMergeRank("ca t</w>")
		assert.True(t, ok)
		assert.Equal(t, 1, rank)
	})
	t.Run("without a merges path only the vocabulary loads", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		tok.InitFromFiles(writeTempFile(t, "vocab.json", `{"a</w>": 5}`), "")
		assert.Equal(t, 5, tok.Vocab()["a</w>"])
		assert.Empty(t, tok.uniVocab.BPEMerges)
	})
	t.Run("a missing vocabulary file changes nothing", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		tok.InitFromFiles(filepath.Join(t.TempDir(), "missing.json"), "")
		assert.Empty(t, tok.Vocab())
	})
	t.Run("an empty vocabulary file changes nothing", func(t *testing.T) {
		tok := NewCLIPTokenizer()
		tok.InitFromFiles(writeTempFile(t, "vocab.json", `{}`), "")
		assert.Empty(t, tok.Vocab())
	})
}

func TestCLIPTokenizer_InitFromGGUF(t *testing.T) {
	t.Run("nothing available leaves the tokenizer empty", func(t *testing.T) {
		isolateClipSearchPaths(t)
		tok := NewCLIPTokenizer()
		tok.InitFromGGUF(nil)
		assert.Empty(t, tok.Vocab())
	})
	t.Run("the gguf vocabulary is used", func(t *testing.T) {
		isolateClipSearchPaths(t)
		reader := createExtractorTestGGUF(t, map[string]any{
			"tokenizer.ggml.tokens": []string{"<unk>", "cat</w>", "dog</w>"},
		})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUF(reader)
		assert.Equal(t, 1, tok.Vocab()["cat</w>"])
		assert.Equal(t, 2, tok.Vocab()["dog"])
	})
	t.Run("a cached openai clip vocabulary takes precedence", func(t *testing.T) {
		dir := isolateClipSearchPaths(t)
		writeClipCache(t, dir, `{"cached</w>": 9}`, "a b\n")
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"gguf</w>"}})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUF(reader)
		assert.Equal(t, 9, tok.Vocab()["cached</w>"])
		_, hasGGUF := tok.Vocab()["gguf</w>"]
		assert.False(t, hasGGUF)
	})
}

func TestCLIPTokenizer_InitFromGGUFWithFiles(t *testing.T) {
	t.Run("custom files are used first", func(t *testing.T) {
		isolateClipSearchPaths(t)
		vocabPath := writeTempFile(t, "vocab.json", `{"<start_of_text>": 49406, "<end_of_text>": 49407, "cat</w>": 1000}`)
		mergesPath := writeTempFile(t, "merges.txt", "# version: 0.2\nc a\n")
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(nil, vocabPath, mergesPath)
		assert.Equal(t, 1000, tok.Vocab()["cat</w>"])
		assert.Len(t, tok.uniVocab.BPEMerges, 1)
	})
	t.Run("custom files win over the gguf", func(t *testing.T) {
		isolateClipSearchPaths(t)
		vocabPath := writeTempFile(t, "vocab.json", `{"custom</w>": 1}`)
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"gguf</w>"}})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, vocabPath, "")
		_, hasGGUF := tok.Vocab()["gguf</w>"]
		assert.False(t, hasGGUF)
		assert.Equal(t, 1, tok.Vocab()["custom</w>"])
	})
	t.Run("a missing custom file falls through to the gguf", func(t *testing.T) {
		isolateClipSearchPaths(t)
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"gguf</w>"}})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, filepath.Join(t.TempDir(), "missing.json"), "")
		assert.Equal(t, 0, tok.Vocab()["gguf</w>"])
		_, has := tok.Vocab()["gguf</w>"]
		assert.True(t, has)
	})
	t.Run("an empty custom vocabulary falls through", func(t *testing.T) {
		isolateClipSearchPaths(t)
		vocabPath := writeTempFile(t, "vocab.json", `{}`)
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"gguf</w>"}})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, vocabPath, "")
		_, has := tok.Vocab()["gguf</w>"]
		assert.True(t, has)
	})
	t.Run("merges are taken from the cache when the gguf has none", func(t *testing.T) {
		dir := isolateClipSearchPaths(t)
		writeClipCache(t, dir, "", "a b\nc d\n")
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.tokens": []string{"x</w>"}})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, "", "")
		assert.Len(t, tok.uniVocab.BPEMerges, 2)
	})
	t.Run("gguf merges are kept", func(t *testing.T) {
		dir := isolateClipSearchPaths(t)
		writeClipCache(t, dir, "", "a b\nc d\ne f\n")
		reader := createExtractorTestGGUF(t, map[string]any{
			"tokenizer.ggml.tokens": []string{"x</w>"},
			"tokenizer.ggml.merges": []string{"x y"},
		})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, "", "")
		assert.Len(t, tok.uniVocab.BPEMerges, 1)
	})
	t.Run("a gguf without tokens leaves the tokenizer empty", func(t *testing.T) {
		isolateClipSearchPaths(t)
		reader := createExtractorTestGGUF(t, map[string]any{"tokenizer.ggml.model": "gpt2"})
		tok := NewCLIPTokenizer()
		tok.InitFromGGUFWithFiles(reader, "", "")
		assert.Empty(t, tok.Vocab())
	})
}

func TestCLIPTokenizer_Tokenize(t *testing.T) {
	tok := newClipTestTokenizer()
	t.Run("empty prompt", func(t *testing.T) {
		got := tok.Tokenize("")
		require.Len(t, got, 77)
		assert.Equal(t, 49406, got[0])
		assert.Equal(t, 49407, got[1])
		assert.Equal(t, 49407, got[76])
	})
	t.Run("whitespace only prompt", func(t *testing.T) {
		got := tok.Tokenize("  \t\n ")
		assert.Equal(t, []int{49406, 49407}, got[:2])
	})
	t.Run("words and trailing punctuation", func(t *testing.T) {
		got := tok.Tokenize("hello world!")
		require.Len(t, got, 77)
		assert.Equal(t, []int{49406, 100, 101, 102, 49407}, got[:5])
		assert.Equal(t, 49407, got[76])
	})
	t.Run("case is ignored", func(t *testing.T) {
		assert.Equal(t, tok.Tokenize("hello world"), tok.Tokenize("HeLLo WORLD"))
	})
	t.Run("extra whitespace is collapsed", func(t *testing.T) {
		assert.Equal(t, tok.Tokenize("hello world"), tok.Tokenize("  hello \t\n world  "))
	})
	t.Run("greedy subwords without merges", func(t *testing.T) {
		got := tok.Tokenize("unseen")
		assert.Equal(t, []int{49406, 103, 104, 49407}, got[:4])
	})
	t.Run("bpe merges are used when available", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("low", 10, 0)
		u.AddToken("er</w>", 11, 0)
		u.AddMerge("l o", 0)
		u.AddMerge("lo w", 1)
		u.AddMerge("e r</w>", 2)
		bpe := NewCLIPTokenizer()
		bpe.SetVocabulary(u)
		got := bpe.Tokenize("lower")
		assert.Equal(t, []int{49406, 10, 11, 49407}, got[:4])
	})
	t.Run("long prompts are truncated and always end with the end token", func(t *testing.T) {
		got := tok.Tokenize(strings.Repeat("hello ", 200))
		require.Len(t, got, 77)
		assert.Equal(t, 49406, got[0])
		for i := 1; i <= 75; i++ {
			assert.Equal(t, 100, got[i], "position %d", i)
		}
		assert.Equal(t, 49407, got[76])
	})
	t.Run("the padding fills the rest", func(t *testing.T) {
		got := tok.Tokenize("hello")
		for i := 3; i < 77; i++ {
			assert.Equal(t, 49407, got[i])
		}
	})
	t.Run("an empty vocabulary maps characters to the fallback id", func(t *testing.T) {
		got := NewCLIPTokenizer().Tokenize("ab")
		assert.Equal(t, []int{49406, 320, 320, 49407}, got[:4])
	})
}

func TestCLIPTokenizer_tokenizeWord(t *testing.T) {
	tok := newClipTestTokenizer()
	tests := []struct {
		name string
		word string
		want []int
	}{
		{"empty", "", nil},
		{"whole word with end marker", "hello", []int{100}},
		{"uppercase", "HELLO", []int{100}},
		{"trailing punctuation", "hello!", []int{100, 102}},
		{"leading punctuation", "!hello", []int{102, 100}},
		{"surrounding punctuation", "!hello!", []int{102, 100, 102}},
		{"only punctuation", "!!", []int{102, 102}},
		{"punctuation missing from the vocabulary is dropped", "hello?", []int{100}},
		{"greedy subwords", "unseen", []int{103, 104}},
		{"unknown characters map to 320", "zz", []int{320, 320}},
		{"known prefix then unknown character", "unz", []int{103, 320}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.tokenizeWord(tt.word))
		})
	}
	t.Run("punctuation with a word end marker entry", func(t *testing.T) {
		u := newClipTestVocab()
		u.AddToken(",</w>", 105, 0)
		w := NewCLIPTokenizer()
		w.SetVocabulary(u)
		assert.Equal(t, []int{100, 105}, w.tokenizeWord("hello,"))
	})
	t.Run("exact token without end marker", func(t *testing.T) {
		assert.Equal(t, []int{103}, tok.tokenizeWord("un"))
	})
	t.Run("bpe path skips subwords missing from the vocabulary", func(t *testing.T) {
		u := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		u.AddToken("a", 1, 0)
		u.AddMerge("a b</w>", 0)
		w := NewCLIPTokenizer()
		w.SetVocabulary(u)
		assert.Equal(t, []int{1}, w.tokenizeWord("axb"), "unknown pieces are dropped")
	})
}

func TestCLIPTokenizer_bpeTokenizeWord(t *testing.T) {
	newTok := func(merges map[string]int) *CLIPTokenizer {
		tok := NewCLIPTokenizer()
		for pair, rank := range merges {
			tok.uniVocab.AddMerge(pair, rank)
		}
		return tok
	}
	t.Run("empty word", func(t *testing.T) {
		assert.Nil(t, newTok(nil).bpeTokenizeWord(""))
	})
	t.Run("no merges leaves characters with an end marker on the last", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c</w>"}, newTok(nil).bpeTokenizeWord("abc"))
	})
	t.Run("single character", func(t *testing.T) {
		assert.Equal(t, []string{"a</w>"}, newTok(nil).bpeTokenizeWord("a"))
	})
	t.Run("merges apply in rank order", func(t *testing.T) {
		tok := newTok(map[string]int{"b c</w>": 0, "a b": 1})
		assert.Equal(t, []string{"a", "bc</w>"}, tok.bpeTokenizeWord("abc"))
	})
	t.Run("the other rank order gives the other split", func(t *testing.T) {
		tok := newTok(map[string]int{"a b": 0, "b c</w>": 1})
		assert.Equal(t, []string{"ab", "c</w>"}, tok.bpeTokenizeWord("abc"))
	})
	t.Run("merges chain into one token", func(t *testing.T) {
		tok := newTok(map[string]int{"l o": 0, "lo w</w>": 1})
		assert.Equal(t, []string{"low</w>"}, tok.bpeTokenizeWord("low"))
	})
	t.Run("full merge down to a single symbol", func(t *testing.T) {
		tok := newTok(map[string]int{"a b</w>": 0})
		assert.Equal(t, []string{"ab</w>"}, tok.bpeTokenizeWord("ab"))
	})
	t.Run("multibyte characters are single symbols", func(t *testing.T) {
		assert.Equal(t, []string{"é</w>"}, newTok(nil).bpeTokenizeWord("é"))
	})
}
