package tts

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/text"
)

func encodeForTest(t *testing.T, tok *text.UnigramTokenizer, s string) []int32 {
	t.Helper()
	ids, err := tok.Encode(s, false, false)
	require.NoError(t, err)
	return ids
}

func Test_prepareText(t *testing.T) {
	tests := []struct {
		name       string
		in         string
		want       string
		wantFrames int
	}{
		{"adds capital and period", "hello world", "Hello world.", 3},
		{"keeps existing capital and period", "Hello world.", "Hello world.", 3},
		{"no period after exclamation", "Hello world!", "Hello world!", 3},
		{"no period after question", "is it ready?", "Is it ready?", 3},
		{"trailing digit gets a period", "I have 5", "I have 5.", 3},
		{"trims surrounding whitespace", "  hi  ", "Hi.", 3},
		{"newline becomes space", "hello\nworld", "Hello world.", 3},
		{"carriage return becomes space", "hello\rworld", "Hello world.", 3},
		{"double space collapses", "hello  world", "Hello world.", 3},
		{"unicode first letter is upper-cased", "élan vital", "Élan vital.", 3},
		{"digit first char is untouched", "5 apples", "5 apples.", 3},
		{"exactly four words is short", "one two three four", "One two three four.", 3},
		{"five words is long", "one two three four five", "One two three four five.", 1},
		{"trailing comma gets no period", "well,", "Well,", 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, frames, err := prepareText(tt.in)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
			assert.Equal(t, tt.wantFrames, frames)
		})
	}

	for _, in := range []string{"", "   ", "\n\t "} {
		t.Run("rejects blank input "+in, func(t *testing.T) {
			got, frames, err := prepareText(in)
			assert.ErrorContains(t, err, "nothing to speak")
			assert.Empty(t, got)
			assert.Zero(t, frames)
		})
	}
}

func Test_maxGenFrames(t *testing.T) {
	cfg := EnglishConfig()
	tests := []struct {
		name   string
		cfg    Config
		tokens int
		want   int
	}{
		{"no tokens still gets the padding", cfg, 0, 25},
		{"three tokens is one second plus padding", cfg, 3, 38},
		{"fifty tokens", cfg, 50, 234},
		{"scales with frame rate", Config{FrameRate: 25}, 3, 75},
		{"tiny config", tinyConfig(), 6, 50},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, maxGenFrames(tt.cfg, tt.tokens))
		})
	}

	t.Run("is monotonic in token count", func(t *testing.T) {
		prev := 0
		for n := 0; n < 100; n++ {
			got := maxGenFrames(cfg, n)
			assert.GreaterOrEqual(t, got, prev)
			prev = got
		}
	})
}

func Test_splitIntoChunks(t *testing.T) {
	tok := newTinyTokenizer(t)

	tests := []struct {
		name string
		in   string
		max  int
		want []string
	}{
		{"single sentence", "Hello world.", 50, []string{"Hello world."}},
		{"unterminated text gets a period", "hello world", 50, []string{"Hello world."}},
		{"sentences are regrouped under the budget", "Hello world. This is a test.", 50,
			[]string{"Hello world. This is a test."}},
		{"exact budget still fits one chunk", "Hello world. This is a test.", 8,
			[]string{"Hello world. This is a test."}},
		{"one token over budget splits", "Hello world. This is a test.", 7,
			[]string{"Hello world.", "This is a test."}},
		{"an oversize sentence without clause marks stays whole", "This is a test.", 2,
			[]string{"This is a test."}},
		{"clause marks split an oversize sentence", "Hello world, this is a test.", 5,
			[]string{"Hello world,", "this is a test."}},
		{"decimal point is not a sentence end", "3.5 is a test. Hello world.", 6,
			[]string{"3.5 is a test.", "Hello world."}},
		{"exclamation and question both end sentences", "Yes! Hello world? This is a test.", 5,
			[]string{"Yes! Hello world?", "This is a test."}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := splitIntoChunks(tok, tt.in, tt.max)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}

	t.Run("blank text is an error", func(t *testing.T) {
		got, err := splitIntoChunks(tok, "  \n ", 50)
		assert.ErrorContains(t, err, "nothing to speak")
		assert.Nil(t, got)
	})

	t.Run("chunk text is never lost", func(t *testing.T) {
		in := "Hello world. This is a test. Yes! This is a test, hello world."
		for _, max := range []int{3, 5, 8, 50} {
			got, err := splitIntoChunks(tok, in, max)
			require.NoError(t, err)
			joined := ""
			for _, c := range got {
				joined += c + " "
			}
			for _, word := range []string{"Hello", "world", "This", "is", "a", "test", "Yes"} {
				assert.Contains(t, joined, word, "max=%d dropped %q", max, word)
			}
		}
	})
}

func Test_boundaryTokens(t *testing.T) {
	tok := newTinyTokenizer(t)

	t.Run("sentence enders", func(t *testing.T) {
		got, err := boundaryTokens(tok, ".!...?")
		require.NoError(t, err)
		set := map[int32]bool{}
		for _, id := range got {
			set[id] = true
		}
		assert.True(t, set[tok.LookupToken(".")])
		assert.True(t, set[tok.LookupToken("!")])
		assert.True(t, set[tok.LookupToken("?")])
		assert.False(t, set[tok.LookupToken("▁")], "the leading word-boundary marker is dropped")
		assert.Len(t, set, 3)
	})

	t.Run("clause enders", func(t *testing.T) {
		got, err := boundaryTokens(tok, ",;:")
		require.NoError(t, err)
		assert.Equal(t, []int32{tok.LookupToken(","), tok.LookupToken(";"), tok.LookupToken(":")}, got)
	})

	t.Run("empty punctuation yields nothing", func(t *testing.T) {
		got, err := boundaryTokens(tok, "")
		require.NoError(t, err)
		assert.Nil(t, got)
	})
}

func Test_findBoundaries(t *testing.T) {
	tok := newTinyTokenizer(t)
	period, bang, query := tok.LookupToken("."), tok.LookupToken("!"), tok.LookupToken("?")
	enders := []int32{period, bang, query}

	t.Run("no boundary tokens", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Hello world")
		assert.Equal(t, []int{0, len(ids)}, findBoundaries(ids, enders, tok, true))
	})

	t.Run("trailing boundary adds no extra segment", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Hello world.")
		assert.Equal(t, []int{0, len(ids)}, findBoundaries(ids, enders, tok, true))
	})

	t.Run("boundary in the middle", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Hello world. This is a test.")
		assert.Equal(t, []int{0, 3, len(ids)}, findBoundaries(ids, enders, tok, true))
	})

	t.Run("consecutive boundary tokens are one boundary", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Yes!? Hello world.")
		assert.Equal(t, []int{0, 3, len(ids)}, findBoundaries(ids, enders, tok, true))
	})

	t.Run("decimal point is skipped only when asked", func(t *testing.T) {
		ids := encodeForTest(t, tok, "3.5 is a test.")
		assert.Equal(t, []int{0, len(ids)}, findBoundaries(ids, enders, tok, true))
		assert.Equal(t, []int{0, 3, len(ids)}, findBoundaries(ids, enders, tok, false))
	})

	t.Run("empty ids", func(t *testing.T) {
		assert.Equal(t, []int{0, 0}, findBoundaries(nil, enders, tok, true))
	})

	t.Run("empty boundary set", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Hello world. This is a test.")
		assert.Equal(t, []int{0, len(ids)}, findBoundaries(ids, nil, tok, true))
	})
}

func Test_isDecimalBoundary(t *testing.T) {
	tok := newTinyTokenizer(t)

	t.Run("digit dot digit", func(t *testing.T) {
		ids := encodeForTest(t, tok, "3.5 is a test.")
		assert.True(t, isDecimalBoundary(tok, ids, 3))
	})

	t.Run("sentence end followed by a letter", func(t *testing.T) {
		ids := encodeForTest(t, tok, "Hello world. This is a test.")
		assert.False(t, isDecimalBoundary(tok, ids, 3))
	})

	t.Run("digit sentence end followed by a word", func(t *testing.T) {
		ids := encodeForTest(t, tok, "I have 5. This is a test.")
		at := -1
		for i, id := range ids {
			if tok.LookupID(id) == "▁This" {
				at = i
			}
		}
		require.Positive(t, at)
		assert.False(t, isDecimalBoundary(tok, ids, at))
	})

	t.Run("edges", func(t *testing.T) {
		ids := encodeForTest(t, tok, "3.5 is a test.")
		assert.False(t, isDecimalBoundary(tok, ids, 0), "empty prefix")
		assert.False(t, isDecimalBoundary(tok, ids, 1), "one-rune prefix")
		assert.False(t, isDecimalBoundary(tok, ids, len(ids)), "empty suffix")
	})

	t.Run("digit dot space digit is not a decimal", func(t *testing.T) {
		ids := encodeForTest(t, tok, "I have 3. 5 apples")
		at := -1
		for i := 1; i < len(ids); i++ {
			if tok.LookupID(ids[i-1]) == "." && tok.LookupID(ids[i]) == "▁" {
				at = i
			}
		}
		require.Positive(t, at)
		assert.False(t, isDecimalBoundary(tok, ids, at))
	})
}

func Test_segmentsFromBoundaries(t *testing.T) {
	tok := newTinyTokenizer(t)
	ids := encodeForTest(t, tok, "Hello world. This is a test.")

	t.Run("two segments", func(t *testing.T) {
		got := segmentsFromBoundaries(tok, ids, []int{0, 3, len(ids)})
		require.Len(t, got, 2)
		assert.Equal(t, segment{n: 3, text: "Hello world."}, got[0])
		assert.Equal(t, segment{n: 5, text: "This is a test."}, got[1])
	})

	t.Run("single span", func(t *testing.T) {
		got := segmentsFromBoundaries(tok, ids, []int{0, len(ids)})
		require.Len(t, got, 1)
		assert.Equal(t, len(ids), got[0].n)
		assert.Equal(t, "Hello world. This is a test.", got[0].text)
	})

	t.Run("fewer than two bounds yields nothing", func(t *testing.T) {
		assert.Empty(t, segmentsFromBoundaries(tok, ids, nil))
		assert.Empty(t, segmentsFromBoundaries(tok, ids, []int{0}))
	})

	t.Run("empty span", func(t *testing.T) {
		got := segmentsFromBoundaries(tok, ids, []int{2, 2})
		require.Len(t, got, 1)
		assert.Zero(t, got[0].n)
		assert.Empty(t, got[0].text)
	})
}

func Test_decodePieces(t *testing.T) {
	tok := newTinyTokenizer(t)

	t.Run("word boundary marker becomes a space and the first is trimmed", func(t *testing.T) {
		assert.Equal(t, "Hello world.", decodePieces(tok, encodeForTest(t, tok, "Hello world.")))
	})

	t.Run("byte pieces are reassembled into UTF-8", func(t *testing.T) {
		ids := []int32{tok.LookupToken("<0xC3>"), tok.LookupToken("<0xA9>")}
		assert.Equal(t, "é", decodePieces(tok, ids))
	})

	t.Run("byte run followed by a normal piece", func(t *testing.T) {
		ids := encodeForTest(t, tok, "café test")
		assert.Equal(t, "café test", decodePieces(tok, ids))
	})

	t.Run("trailing byte run is flushed", func(t *testing.T) {
		ids := []int32{tok.LookupToken("a"), tok.LookupToken("<0xC3>"), tok.LookupToken("<0xA9>")}
		assert.Equal(t, "aé", decodePieces(tok, ids))
	})

	t.Run("empty and unknown ids", func(t *testing.T) {
		assert.Empty(t, decodePieces(tok, nil))
		assert.Empty(t, decodePieces(tok, []int32{9999, -1}), "ids outside the vocabulary decode to nothing")
	})

	t.Run("round trip of every ascii word", func(t *testing.T) {
		for _, s := range []string{"hello world", "this is a test", "a b c", "1 2 3"} {
			assert.Equal(t, s, decodePieces(tok, encodeForTest(t, tok, s)))
		}
	})
}

func Test_parseBytePiece(t *testing.T) {
	tests := []struct {
		name   string
		piece  string
		want   byte
		wantOK bool
	}{
		{"upper hex", "<0xC3>", 0xC3, true},
		{"zero", "<0x00>", 0x00, true},
		{"max", "<0xFF>", 0xFF, true},
		{"lower hex", "<0xa9>", 0xA9, true},
		{"not hex digits", "<0xZZ>", 0, false},
		{"too short", "<0xC>", 0, false},
		{"too long", "<0xC3A>", 0, false},
		{"missing prefix", "[0xC3>", 0, false},
		{"missing suffix", "<0xC3)", 0, false},
		{"ordinary piece", "hello", 0, false},
		{"word marker", "▁a", 0, false},
		{"empty", "", 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := parseBytePiece(tt.piece)
			assert.Equal(t, tt.wantOK, ok)
			assert.Equal(t, tt.want, got)
		})
	}
}
