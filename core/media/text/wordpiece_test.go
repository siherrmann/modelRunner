package text

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWordPieceTokenizer_InitFromVocab(t *testing.T) {
	t.Run("detects the special tokens", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(bertMiniVocab(), true))
		assert.Equal(t, len(bertMiniVocab()), tok.VocabSize())
		assert.Equal(t, int32(2), tok.ClsID())
		assert.Equal(t, int32(3), tok.SepID())
		assert.Equal(t, int32(0), tok.PadID())
		assert.Equal(t, int32(4), tok.MaskID())
		assert.Equal(t, int32(1), tok.UnkID())
	})
	t.Run("lowercasing also enables accent stripping and cjk spacing", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(bertMiniVocab(), true))
		assert.True(t, tok.doLowerCase)
		assert.True(t, tok.stripAccents)
		assert.True(t, tok.tokenizeCJK)
	})
	t.Run("cased mode disables lowercasing and stripping", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(bertMiniVocab(), false))
		assert.False(t, tok.doLowerCase)
		assert.False(t, tok.stripAccents)
		assert.True(t, tok.tokenizeCJK)
	})
	t.Run("cased and uncased differ on capitalised words", func(t *testing.T) {
		vocab := append(bertMiniVocab(), "Hello")
		casedID := int32(len(vocab) - 1)

		cased := &WordPieceTokenizer{}
		require.NoError(t, cased.InitFromVocab(vocab, false))
		ids, err := cased.Encode("Hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{casedID}, ids)

		uncased := &WordPieceTokenizer{}
		require.NoError(t, uncased.InitFromVocab(vocab, true))
		ids, err = uncased.Encode("Hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{5}, ids)
	})
	t.Run("missing special tokens default to minus one", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"hello", "world"}, true))
		assert.Equal(t, int32(-1), tok.ClsID())
		assert.Equal(t, int32(-1), tok.SepID())
		assert.Equal(t, int32(-1), tok.PadID())
		assert.Equal(t, int32(-1), tok.MaskID())
		assert.Equal(t, int32(-1), tok.UnkID())
		ids, err := tok.Encode("hello", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{0}, ids)
	})
	t.Run("empty vocabulary", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(nil, true))
		assert.Equal(t, 0, tok.VocabSize())
	})
}

func TestWordPieceTokenizer_InitFromVocabWithOptions(t *testing.T) {
	t.Run("options are stored", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocabWithOptions(bertMiniVocab(), true, false, false))
		assert.True(t, tok.doLowerCase)
		assert.False(t, tok.stripAccents)
		assert.False(t, tok.tokenizeCJK)
		assert.Equal(t, 100, tok.maxInputCharsPerWord)
	})
	t.Run("lowercase without accent stripping keeps accents", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocabWithOptions(bertMiniVocab(), true, false, true))
		ids, err := tok.Encode("café", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, ids, "the accented word is not in the vocabulary")
	})
	t.Run("accent stripping without lowercasing", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocabWithOptions(bertMiniVocab(), false, true, true))
		ids, err := tok.Encode("café", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{10}, ids)
	})
	t.Run("cjk spacing can be disabled", func(t *testing.T) {
		vocab := append(bertMiniVocab(), "中", "文")
		on := &WordPieceTokenizer{}
		require.NoError(t, on.InitFromVocabWithOptions(vocab, true, true, true))
		ids, err := on.Encode("中文", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{20, 21}, ids)

		off := &WordPieceTokenizer{}
		require.NoError(t, off.InitFromVocabWithOptions(vocab, true, true, false))
		ids, err = off.Encode("中文", false, false)
		require.NoError(t, err)
		assert.NotEqual(t, []int32{20, 21}, ids)
	})
	t.Run("re-initialisation replaces the vocabulary", func(t *testing.T) {
		tok := newBertMiniTokenizer(t)
		require.NoError(t, tok.InitFromVocabWithOptions([]string{"x"}, true, true, true))
		assert.Equal(t, 1, tok.VocabSize())
		assert.Equal(t, int32(-1), tok.ClsID())
		assert.Equal(t, int32(-1), tok.LookupToken("hello"))
	})
}

func TestWordPieceTokenizer_findSpecial(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	t.Run("present", func(t *testing.T) {
		assert.Equal(t, int32(2), tok.findSpecial("[CLS]"))
	})
	t.Run("absent", func(t *testing.T) {
		assert.Equal(t, int32(-1), tok.findSpecial("[NOPE]"))
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, int32(-1), (&WordPieceTokenizer{}).findSpecial("[CLS]"))
	})
}

func TestWordPieceTokenizer_ClsID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(2), newBertMiniTokenizer(t).ClsID()) })
	t.Run("absent", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), tok.ClsID())
	})
}

func TestWordPieceTokenizer_SepID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(3), newBertMiniTokenizer(t).SepID()) })
	t.Run("absent", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), tok.SepID())
	})
}

func TestWordPieceTokenizer_PadID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(0), newBertMiniTokenizer(t).PadID()) })
	t.Run("absent", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), tok.PadID())
	})
}

func TestWordPieceTokenizer_MaskID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(4), newBertMiniTokenizer(t).MaskID()) })
	t.Run("absent", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), tok.MaskID())
	})
}

func TestWordPieceTokenizer_UnkID(t *testing.T) {
	t.Run("present", func(t *testing.T) { assert.Equal(t, int32(1), newBertMiniTokenizer(t).UnkID()) })
	t.Run("absent", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), tok.UnkID())
	})
}

func TestWordPieceTokenizer_VocabSize(t *testing.T) {
	t.Run("counts the vocabulary", func(t *testing.T) {
		assert.Equal(t, len(bertMiniVocab()), newBertMiniTokenizer(t).VocabSize())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, 0, (&WordPieceTokenizer{}).VocabSize())
	})
}

func TestWordPieceTokenizer_LookupToken(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	tests := []struct {
		name  string
		token string
		want  int32
	}{
		{"word", "hello", 5},
		{"continuation piece", "##ing", 12},
		{"special", "[MASK]", 4},
		{"unknown", "nonexistent", -1},
		{"empty", "", -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupToken(tt.token))
		})
	}
}

func TestWordPieceTokenizer_LookupID(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	tests := []struct {
		name string
		id   int32
		want string
	}{
		{"word", 5, "hello"},
		{"first", 0, "[PAD]"},
		{"last", int32(len(bertMiniVocab()) - 1), "!"},
		{"negative", -1, ""},
		{"past the end", 999, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.LookupID(tt.id))
		})
	}
}

func TestWordPieceTokenizer_Encode(t *testing.T) {
	tok := newBertMiniTokenizer(t)

	t.Run("whole words with CLS/SEP framing", func(t *testing.T) {
		ids, err := tok.Encode("hello world", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 5, 6, 3}, ids)
	})
	t.Run("only CLS", func(t *testing.T) {
		ids, err := tok.Encode("hello", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 5}, ids)
	})
	t.Run("only SEP", func(t *testing.T) {
		ids, err := tok.Encode("hello", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 3}, ids)
	})
	t.Run("no framing", func(t *testing.T) {
		ids, err := tok.Encode("hello world", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 6}, ids)
	})
	t.Run("greedy subword splitting", func(t *testing.T) {
		ids, err := tok.Encode("playing unaffable", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{11, 12, 13, 14, 15}, ids)
	})
	t.Run("uppercase input lowercased before lookup", func(t *testing.T) {
		ids, err := tok.Encode("Hello WORLD", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 6}, ids)
	})
	t.Run("punctuation split into its own tokens", func(t *testing.T) {
		ids, err := tok.Encode("hello, world!", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 18, 6, 19}, ids)
	})
	t.Run("accent stripping", func(t *testing.T) {
		ids, err := tok.Encode("café", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{10}, ids)
	})
	t.Run("unknown word falls back to UNK", func(t *testing.T) {
		ids, err := tok.Encode("zzzznotinvocab", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, ids)
	})
	t.Run("word longer than max_input_chars_per_word becomes UNK", func(t *testing.T) {
		tok2 := newBertMiniTokenizer(t)
		tok2.maxInputCharsPerWord = 3
		ids, err := tok2.Encode("hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, ids)
	})
	t.Run("empty text with framing still yields CLS/SEP", func(t *testing.T) {
		ids, err := tok.Encode("", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 3}, ids)
	})
	t.Run("empty text without framing", func(t *testing.T) {
		ids, err := tok.Encode("", false, false)
		require.NoError(t, err)
		assert.Empty(t, ids)
	})
	t.Run("whitespace and control characters are ignored", func(t *testing.T) {
		ids, err := tok.Encode("  hello\t\x00 world\n", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{5, 6}, ids)
	})
	t.Run("a vocabulary without UNK maps unknown words to minus one", func(t *testing.T) {
		bare := &WordPieceTokenizer{}
		require.NoError(t, bare.InitFromVocab([]string{"hello"}, true))
		ids, err := bare.Encode("zzz", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{-1}, ids)
	})
}

func TestWordPieceTokenizer_EncodePair(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	t.Run("segments and type ids", func(t *testing.T) {
		ids, typeIDs, err := tok.EncodePair("hello", "world run")
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 5, 3, 6, 16, 3}, ids)
		assert.Equal(t, []int32{0, 0, 0, 1, 1, 1}, typeIDs)
	})
	t.Run("empty segments", func(t *testing.T) {
		ids, typeIDs, err := tok.EncodePair("", "")
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 3, 3}, ids)
		assert.Equal(t, []int32{0, 0, 1}, typeIDs)
	})
	t.Run("lengths always match", func(t *testing.T) {
		ids, typeIDs, err := tok.EncodePair("hello, world", "how are you")
		require.NoError(t, err)
		assert.Len(t, typeIDs, len(ids))
	})
	t.Run("without cls and sep only the pieces remain", func(t *testing.T) {
		bare := &WordPieceTokenizer{}
		require.NoError(t, bare.InitFromVocab([]string{"a", "b"}, true))
		ids, typeIDs, err := bare.EncodePair("a", "b")
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1}, ids)
		assert.Equal(t, []int32{0, 1}, typeIDs)
	})
	t.Run("unknown words use UNK", func(t *testing.T) {
		ids, _, err := tok.EncodePair("zzz", "hello")
		require.NoError(t, err)
		assert.Equal(t, []int32{2, 1, 3, 5, 3}, ids)
	})
}

func TestWordPieceTokenizer_pieceID(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	t.Run("known piece", func(t *testing.T) { assert.Equal(t, int32(12), tok.pieceID("##ing")) })
	t.Run("unknown piece maps to UNK", func(t *testing.T) { assert.Equal(t, int32(1), tok.pieceID("zzz")) })
	t.Run("no UNK in the vocabulary", func(t *testing.T) {
		bare := &WordPieceTokenizer{}
		require.NoError(t, bare.InitFromVocab([]string{"a"}, true))
		assert.Equal(t, int32(-1), bare.pieceID("zzz"))
	})
}

func TestWordPieceTokenizer_Decode(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	tests := []struct {
		name string
		ids  []int32
		want string
	}{
		{"joins subwords and drops framing tokens", []int32{2, 11, 12, 3}, "playing"},
		{"space-separates whole-word tokens", []int32{5, 6}, "hello world"},
		{"out-of-range ids are skipped", []int32{5, 9999, 6}, "hello world"},
		{"negative ids are skipped", []int32{-1, 5}, "hello"},
		{"padding is dropped", []int32{5, 0, 0}, "hello"},
		{"mask and unk are kept", []int32{5, 4, 1}, "hello [MASK] [UNK]"},
		{"empty", nil, ""},
		{"three piece word", []int32{13, 14, 15}, "unaffable"},
		{"only framing", []int32{2, 3}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, err := tok.Decode(tt.ids)
			require.NoError(t, err)
			assert.Equal(t, tt.want, out)
		})
	}
	t.Run("leading continuation piece does not glue the next word", func(t *testing.T) {
		out, err := tok.Decode([]int32{12, 5})
		require.NoError(t, err)
		assert.Equal(t, "ing hello", out)
	})
}

func TestWordPieceTokenizer_tokenizeToPieces(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	tests := []struct {
		name string
		in   string
		want []string
	}{
		{"words and subwords", "hello playing", []string{"hello", "play", "##ing"}},
		{"punctuation", "run, run!", []string{"run", ",", "run", "!"}},
		{"unknown words", "zzz hello", []string{"[UNK]", "hello"}},
		{"empty", "", nil},
		{"whitespace only", "  \t ", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.tokenizeToPieces(tt.in))
		})
	}
}

func TestWordPieceTokenizer_basicTokenize(t *testing.T) {
	t.Run("lowercases strips accents and splits punctuation", func(t *testing.T) {
		tok := newBertMiniTokenizer(t)
		assert.Equal(t, []string{"cafe", ",", "hello", "!"}, tok.basicTokenize("Café, HELLO!"))
	})
	t.Run("cased mode keeps case", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocab(bertMiniVocab(), false))
		assert.Equal(t, []string{"Hello", "WORLD"}, tok.basicTokenize("Hello WORLD"))
	})
	t.Run("cjk characters become separate words", func(t *testing.T) {
		tok := newBertMiniTokenizer(t)
		assert.Equal(t, []string{"a", "中", "文", "b"}, tok.basicTokenize("a中文b"))
	})
	t.Run("cjk spacing off keeps the run together", func(t *testing.T) {
		tok := &WordPieceTokenizer{}
		require.NoError(t, tok.InitFromVocabWithOptions(bertMiniVocab(), true, true, false))
		assert.Equal(t, []string{"a中文b"}, tok.basicTokenize("a中文b"))
	})
	t.Run("control characters are removed", func(t *testing.T) {
		tok := newBertMiniTokenizer(t)
		assert.Equal(t, []string{"ab"}, tok.basicTokenize("a\x00b"))
	})
	t.Run("empty", func(t *testing.T) {
		assert.Empty(t, newBertMiniTokenizer(t).basicTokenize(""))
	})
}

func TestWordPieceTokenizer_wordpieceSplit(t *testing.T) {
	tok := newBertMiniTokenizer(t)
	tests := []struct {
		name string
		word string
		want []string
	}{
		{"whole word", "hello", []string{"hello"}},
		{"two pieces", "playing", []string{"play", "##ing"}},
		{"three pieces", "unaffable", []string{"un", "##aff", "##able"}},
		{"unmatched suffix gives UNK", "playxyz", []string{"[UNK]"}},
		{"unknown word", "zzz", []string{"[UNK]"}},
		{"empty", "", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tok.wordpieceSplit(tt.word))
		})
	}
	t.Run("length limit", func(t *testing.T) {
		small := &WordPieceTokenizer{}
		require.NoError(t, small.InitFromVocab([]string{"a", "##a", "[UNK]"}, true))
		small.maxInputCharsPerWord = 3
		assert.Equal(t, []string{"a", "##a", "##a"}, small.wordpieceSplit("aaa"))
		assert.Equal(t, []string{"[UNK]"}, small.wordpieceSplit("aaaa"))
	})
	t.Run("the default limit is 100 characters", func(t *testing.T) {
		small := &WordPieceTokenizer{}
		require.NoError(t, small.InitFromVocab([]string{"a", "##a", "[UNK]"}, true))
		assert.Len(t, small.wordpieceSplit(strings.Repeat("a", 100)), 100)
		assert.Equal(t, []string{"[UNK]"}, small.wordpieceSplit(strings.Repeat("a", 101)))
	})
	t.Run("multibyte characters count as one", func(t *testing.T) {
		small := &WordPieceTokenizer{}
		require.NoError(t, small.InitFromVocab([]string{"é", "##é", "[UNK]"}, false))
		assert.Equal(t, []string{"é", "##é"}, small.wordpieceSplit("éé"))
	})
}

func Test_cleanText(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"plain", "hello", "hello"},
		{"nul removed", "a\x00b", "ab"},
		{"replacement rune removed", "a�b", "ab"},
		{"control removed", "a\x07b", "ab"},
		{"zero width space removed", "a​b", "ab"},
		{"tab newline cr become spaces", "a\tb\nc\rd", "a b c d"},
		{"no break space becomes space", "a b", "a b"},
		{"ideographic space becomes space", "a　b", "a b"},
		{"empty", "", ""},
		{"unicode letters are kept", "é中", "é中"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, cleanText(tt.in))
		})
	}
}

func Test_spaceAroundCJK(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"surrounds cjk characters", "a中b", "a 中 b"},
		{"consecutive cjk characters", "中文", " 中  文 "},
		{"no cjk", "hello", "hello"},
		{"empty", "", ""},
		{"hiragana is not cjk ideograph", "あ", "あ"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, spaceAroundCJK(tt.in))
		})
	}
}

func Test_splitOnPunctuation(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []string
	}{
		{"splits around punctuation", "hello,world!", []string{"hello", ",", "world", "!"}},
		{"no punctuation", "hello", []string{"hello"}},
		{"only punctuation", "...", []string{".", ".", "."}},
		{"apostrophe", "don't", []string{"don", "'", "t"}},
		{"empty", "", nil},
		{"leading punctuation", "(a", []string{"(", "a"}},
		{"unicode punctuation", "a¿b", []string{"a", "¿", "b"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, splitOnPunctuation(tt.in))
		})
	}
}

func Test_stripAccents(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"acute", "café", "cafe"},
		{"diaeresis", "naïve", "naive"},
		{"tilde", "niño", "nino"},
		{"no accents", "hello", "hello"},
		{"combining mark", "é", "e"},
		{"empty", "", ""},
		{"non decomposable letters stay", "ß", "ß"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, stripAccents(tt.in))
		})
	}
}

func Test_isWhitespaceRune(t *testing.T) {
	tests := []struct {
		name string
		r    rune
		want bool
	}{
		{"space", ' ', true}, {"tab", '\t', true}, {"newline", '\n', true}, {"carriage return", '\r', true},
		{"no break space", ' ', true}, {"ideographic space", '　', true},
		{"letter", 'a', false}, {"zero width space", '​', false}, {"digit", '1', false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isWhitespaceRune(tt.r))
		})
	}
}

func Test_isControlRune(t *testing.T) {
	tests := []struct {
		name string
		r    rune
		want bool
	}{
		{"nul", 0, true}, {"bell", 7, true}, {"zero width space", '​', true}, {"private use", '', true},
		{"tab is whitespace", '\t', false}, {"newline is whitespace", '\n', false}, {"carriage return is whitespace", '\r', false},
		{"letter", 'a', false}, {"space", ' ', false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isControlRune(tt.r))
		})
	}
}

func Test_isPunctuationRune(t *testing.T) {
	tests := []struct {
		name string
		r    rune
		want bool
	}{
		{"period", '.', true}, {"dollar is ascii symbol", '$', true}, {"bang", '!', true},
		{"caret", '^', true}, {"backtick", '`', true}, {"tilde", '~', true}, {"plus", '+', true},
		{"inverted question mark", '¿', true}, {"em dash", '—', true},
		{"letter", 'a', false}, {"space", ' ', false}, {"digit", '5', false}, {"cjk", '中', false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isPunctuationRune(tt.r))
		})
	}
}

func Test_isChineseChar(t *testing.T) {
	tests := []struct {
		name string
		r    rune
		want bool
	}{
		{"common ideograph", '中', true}, {"range start", 0x4E00, true}, {"range end", 0x9FFF, true},
		{"extension a start", 0x3400, true}, {"extension a end", 0x4DBF, true},
		{"extension b", 0x20000, true}, {"compatibility", 0xF900, true}, {"supplement", 0x2F800, true},
		{"gap after extension a", 0x4DC0, false}, {"after the main block", 0xA000, false},
		{"latin", 'a', false}, {"hiragana", 'あ', false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isChineseChar(tt.r))
		})
	}
}
