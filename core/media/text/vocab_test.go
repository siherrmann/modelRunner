package text

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newTagVocab builds a small vocabulary used by the Tokenize tests:
// 0 unk, 1 s, 2 image, 3 hello, 4 world, 5 dot, 6 Gworld, 7 a, 8 bang.
func newTagVocab() *UnifiedVocabulary {
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	v.SpecialTokens.BOS = 1
	v.SpecialTokens.UNK = 0
	v.AddToken("<unk>", 0, 0)
	v.AddToken("<s>", 1, 0)
	v.AddToken("<image>", 2, 0)
	v.AddToken("hello", 3, 0)
	v.AddToken("world", 4, 0)
	v.AddToken(".", 5, 0)
	v.AddToken("Ġworld", 6, 0)
	v.AddToken("a", 7, 0)
	v.AddToken("!", 8, 0)
	return v
}

func TestNewUnifiedVocabulary(t *testing.T) {
	t.Run("starts empty with the requested model type", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_WPM)
		require.NotNil(t, v)
		assert.Equal(t, MODEL_TYPE_WPM, v.ModelType)
		assert.NotNil(t, v.TokenToID)
		assert.NotNil(t, v.BPEMerges)
		assert.Empty(t, v.IDToToken)
		assert.Empty(t, v.Scores)
		assert.Equal(t, 0, v.Size())
	})
	t.Run("special token defaults are the CLIP ids", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		assert.Equal(t, SpecialTokens{BOS: 49406, EOS: 49407, PAD: 49407, UNK: 0, CLS: -1, SEP: -1, MASK: -1}, v.SpecialTokens)
	})
	t.Run("model type constants", func(t *testing.T) {
		assert.Equal(t, VocabModelType("bpe"), MODEL_TYPE_BPE)
		assert.Equal(t, VocabModelType("wpm"), MODEL_TYPE_WPM)
		assert.Equal(t, VocabModelType("unigram"), MODEL_TYPE_UNIGRAM)
		assert.Equal(t, VocabModelType("tiktoken"), MODEL_TYPE_TIKTOKEN)
	})
}

func TestUnifiedVocabulary_AddToken(t *testing.T) {
	t.Run("stores token score and reverse mapping", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("hello", 0, 0.5)
		assert.Equal(t, []string{"hello"}, v.IDToToken)
		assert.Equal(t, []float32{0.5}, v.Scores)
		assert.Equal(t, 0, v.TokenToID["hello"])
	})
	t.Run("negative id appends", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("a", -1, 0)
		v.AddToken("b", -1, 0)
		assert.Equal(t, []string{"a", "b"}, v.IDToToken)
		assert.Equal(t, 1, v.TokenToID["b"])
	})
	t.Run("sparse ids are padded with empty tokens", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("x", 3, 1.5)
		assert.Equal(t, []string{"", "", "", "x"}, v.IDToToken)
		assert.Equal(t, []float32{0, 0, 0, 1.5}, v.Scores)
		assert.Equal(t, 4, v.Size())
	})
	t.Run("registers a lowercase alias without the word end marker", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("Hello</w>", 5, 0)
		assert.Equal(t, 5, v.TokenToID["Hello</w>"])
		assert.Equal(t, 5, v.TokenToID["hello"])
	})
	t.Run("an alias never overwrites an existing token", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("hello", 0, 0)
		v.AddToken("Hello</w>", 1, 0)
		assert.Equal(t, 0, v.TokenToID["hello"])
		assert.Equal(t, 1, v.TokenToID["Hello</w>"])
	})
	t.Run("re-adding an id replaces its token and score", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("old", 0, 1)
		v.AddToken("new", 0, 2)
		assert.Equal(t, []string{"new"}, v.IDToToken)
		assert.Equal(t, []float32{2}, v.Scores)
	})
	t.Run("is safe for concurrent use", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				for j := 0; j < 50; j++ {
					v.AddToken(string(rune('a'+i))+string(rune('a'+j%26)), -1, 0)
					v.LookupID("a")
					v.Size()
				}
			}(i)
		}
		wg.Wait()
		assert.Equal(t, 400, v.Size())
	})
}

func TestUnifiedVocabulary_LookupID(t *testing.T) {
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	v.AddToken("hello", 0, 0)
	v.AddToken("world</w>", 1, 0)
	tests := []struct {
		name string
		tok  string
		want int
		ok   bool
	}{
		{"exact", "hello", 0, true},
		{"exact with marker", "world</w>", 1, true},
		{"case and marker insensitive fallback", "HELLO</w>", 0, true},
		{"marker fallback", "world", 1, true},
		{"missing", "nope", 0, false},
		{"empty", "", 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			id, ok := v.LookupID(tt.tok)
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.want, id)
		})
	}
}

func TestUnifiedVocabulary_LookupToken(t *testing.T) {
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	v.AddToken("hello", 0, 0)
	v.AddToken("world", 1, 0)
	tests := []struct {
		name string
		id   int
		want string
		ok   bool
	}{
		{"first", 0, "hello", true},
		{"last", 1, "world", true},
		{"negative", -1, "", false},
		{"past the end", 2, "", false},
		{"far past the end", 999, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok, ok := v.LookupToken(tt.id)
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.want, tok)
		})
	}
	t.Run("empty vocabulary", func(t *testing.T) {
		_, ok := NewUnifiedVocabulary(MODEL_TYPE_BPE).LookupToken(0)
		assert.False(t, ok)
	})
}

func TestUnifiedVocabulary_AddMerge(t *testing.T) {
	t.Run("stores the rank", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddMerge("he llo", 3)
		assert.Equal(t, 3, v.BPEMerges["he llo"])
	})
	t.Run("a later rank overwrites", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddMerge("a b", 1)
		v.AddMerge("a b", 7)
		assert.Equal(t, 7, v.BPEMerges["a b"])
		assert.Len(t, v.BPEMerges, 1)
	})
	t.Run("rank zero is stored", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddMerge("a b", 0)
		_, ok := v.BPEMerges["a b"]
		assert.True(t, ok)
	})
}

func TestUnifiedVocabulary_LookupMergeRank(t *testing.T) {
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	v.AddMerge("he llo", 1)
	v.AddMerge("a b", 0)
	t.Run("known pair", func(t *testing.T) {
		rank, ok := v.LookupMergeRank("he llo")
		assert.True(t, ok)
		assert.Equal(t, 1, rank)
	})
	t.Run("rank zero is found", func(t *testing.T) {
		rank, ok := v.LookupMergeRank("a b")
		assert.True(t, ok)
		assert.Equal(t, 0, rank)
	})
	t.Run("unknown pair", func(t *testing.T) {
		_, ok := v.LookupMergeRank("bad merge")
		assert.False(t, ok)
	})
}

func TestUnifiedVocabulary_Size(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		assert.Equal(t, 0, NewUnifiedVocabulary(MODEL_TYPE_BPE).Size())
	})
	t.Run("counts the id range", func(t *testing.T) {
		v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		v.AddToken("a", 0, 0)
		v.AddToken("b", 9, 0)
		assert.Equal(t, 10, v.Size())
	})
}

func TestUnifiedVocabulary_Tokenize(t *testing.T) {
	t.Run("words tags and punctuation", func(t *testing.T) {
		got := newTagVocab().Tokenize("<image> hello world. a")
		assert.Equal(t, []int{1, 2, 3, 6, 5, 7}, got)
	})
	t.Run("empty text yields only bos", func(t *testing.T) {
		assert.Equal(t, []int{1}, newTagVocab().Tokenize(""))
	})
	t.Run("a negative bos is omitted", func(t *testing.T) {
		v := newTagVocab()
		v.SpecialTokens.BOS = -1
		assert.Empty(t, v.Tokenize(""))
		assert.Equal(t, []int{3}, v.Tokenize("hello"))
	})
	t.Run("a leading newline suppresses the space lookup", func(t *testing.T) {
		v := newTagVocab()
		v.AddToken(" hello", 9, 0)
		assert.Equal(t, []int{1, 3}, v.Tokenize("\nhello"))
		assert.Equal(t, []int{1, 9}, v.Tokenize("hello"), "after bos the space variant is preferred")
	})
	t.Run("the first word of the text has no space variant without bos", func(t *testing.T) {
		v := newTagVocab()
		v.SpecialTokens.BOS = -1
		v.AddToken(" hello", 9, 0)
		assert.Equal(t, []int{3, 9}, v.Tokenize("hello hello"))
	})
	t.Run("unknown tags fall back to their inner text", func(t *testing.T) {
		v := newTagVocab()
		v.AddToken("foo", 9, 0)
		v.AddToken("Ġbar", 10, 0)
		assert.Equal(t, []int{1, 9, 10}, v.Tokenize("<foo><bar>"))
	})
	t.Run("an unterminated tag is plain text", func(t *testing.T) {
		assert.Equal(t, []int{1, 0, 7}, newTagVocab().Tokenize("<a"), "the angle bracket falls back to unk")
	})
	t.Run("text before a tag", func(t *testing.T) {
		assert.Equal(t, []int{1, 3, 2}, newTagVocab().Tokenize("hello<image>"))
	})
	t.Run("trailing punctuation is split off", func(t *testing.T) {
		assert.Equal(t, []int{1, 3, 8}, newTagVocab().Tokenize("hello!"))
	})
	t.Run("punctuation missing from the vocabulary is dropped", func(t *testing.T) {
		assert.Equal(t, []int{1, 3}, newTagVocab().Tokenize("hello?"))
	})
	t.Run("unknown words fall back to characters and unk", func(t *testing.T) {
		assert.Equal(t, []int{1, 7, 0, 0}, newTagVocab().Tokenize("azz"))
	})
	t.Run("whitespace only text", func(t *testing.T) {
		assert.Equal(t, []int{1}, newTagVocab().Tokenize("   "))
	})
	t.Run("multiple spaces collapse", func(t *testing.T) {
		assert.Equal(t, []int{1, 3, 6}, newTagVocab().Tokenize("hello    world"))
	})
}

func TestUnifiedVocabulary_Decode(t *testing.T) {
	v := NewUnifiedVocabulary(MODEL_TYPE_BPE)
	v.AddToken("<unk>", 0, 0)
	v.AddToken("<s>", 1, 0)
	v.AddToken("<image>", 2, 0)
	v.AddToken("Hello", 3, 0)
	v.AddToken("Ġworld", 4, 0)
	v.AddToken("<0x21>", 5, 0)
	v.AddToken("<|endoftext|>", 6, 0)
	v.AddToken("<fake_token_around_image>", 7, 0)
	v.AddToken("Ċ", 8, 0)
	v.AddToken("ĉ", 9, 0)
	v.AddToken("", 10, 0)
	v.AddToken("<0xZZ>", 11, 0)
	v.AddToken("Ã©", 12, 0)

	tests := []struct {
		name string
		ids  []int
		want string
	}{
		{"words, space marker and byte token", []int{3, 4, 5}, "Hello world!"},
		{"image and chat template tokens are skipped", []int{3, 2, 6, 7, 4}, "Hello world"},
		{"newline marker", []int{3, 8, 3}, "Hello\nHello"},
		{"byte alphabet control character", []int{9}, "\t"},
		{"empty token is skipped", []int{3, 10, 3}, "HelloHello"},
		{"out of range and negative ids are skipped", []int{-1, 3, 999}, "Hello"},
		{"empty input", nil, ""},
		{"byte level multibyte character", []int{12}, "é"},
		{"malformed byte token is decoded as text", []int{11}, "<0xZZ>"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, v.Decode(tt.ids))
		})
	}
	t.Run("runes outside the byte alphabet are kept as utf8", func(t *testing.T) {
		w := NewUnifiedVocabulary(MODEL_TYPE_BPE)
		w.AddToken("中", 0, 0)
		assert.Equal(t, "中", w.Decode([]int{0}))
	})
}
