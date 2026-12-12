package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testSPVocab() []string {
	return []string{
		"<pad>", "<unk>", "<s>", "</s>",
		" Hello", " world", "!",
		"##ing",
		"<0x41>",
		"<0x42>",
	}
}

func TestNewSentencePieceDecoder(t *testing.T) {
	t.Run("stores vocab and blank id", func(t *testing.T) {
		vocab := testSPVocab()
		dec := NewSentencePieceDecoder(vocab, 3)
		require.NotNil(t, dec)
		assert.Equal(t, vocab, dec.Vocab)
		assert.Equal(t, 3, dec.BlankID)
	})

	t.Run("nil vocab is accepted", func(t *testing.T) {
		dec := NewSentencePieceDecoder(nil, 0)
		require.NotNil(t, dec)
		assert.Nil(t, dec.Vocab)
	})
}

func TestIsSpecialToken(t *testing.T) {
	tests := []struct {
		name string
		tok  string
		want bool
	}{
		{"empty", "", true},
		{"pad", "<pad>", true},
		{"bos", "<s>", true},
		{"eos", "</s>", true},
		{"unk", "<unk>", true},
		{"blank", "<blank>", true},
		{"endoftext", "<|endoftext|>", true},
		{"custom angle tag", "<custom_tag>", true},
		{"plain word", " Hello", false},
		{"byte fallback", "<0x41>", false},
		{"opening bracket only", "<abc", false},
		{"closing bracket only", "abc>", false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, IsSpecialToken(tc.tok))
		})
	}
}

func Test_isByteFallback(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want bool
	}{
		{"valid", "<0x41>", true},
		{"valid lowercase hex", "<0xff>", true},
		{"too short", "<0x4>", false},
		{"too long", "<0x411>", false},
		{"missing prefix", "[0x41]", false},
		{"missing suffix", "<0x41)", false},
		{"empty", "", false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, isByteFallback(tc.in))
		})
	}
}

func Test_parseByteFallback(t *testing.T) {
	t.Run("parses a valid byte", func(t *testing.T) {
		b, ok := parseByteFallback("<0x41>")
		assert.True(t, ok)
		assert.Equal(t, byte('A'), b)
	})

	t.Run("parses the extremes", func(t *testing.T) {
		b, ok := parseByteFallback("<0x00>")
		assert.True(t, ok)
		assert.Equal(t, byte(0), b)
		b, ok = parseByteFallback("<0xFF>")
		assert.True(t, ok)
		assert.Equal(t, byte(255), b)
	})

	t.Run("rejects non-hex digits", func(t *testing.T) {
		_, ok := parseByteFallback("<0xZZ>")
		assert.False(t, ok)
	})

	t.Run("rejects non byte-fallback strings", func(t *testing.T) {
		_, ok := parseByteFallback("hello")
		assert.False(t, ok)
	})
}

func TestSentencePieceDecoder_DecodeSubwordTokens(t *testing.T) {
	dec := NewSentencePieceDecoder(testSPVocab(), 0)
	require.NotNil(t, dec)

	t.Run("empty vocabulary or tokens", func(t *testing.T) {
		emptyDec := NewSentencePieceDecoder(nil, 0)
		assert.Equal(t, "", emptyDec.DecodeSubwordTokens([]int{1, 2}))
		assert.Equal(t, "", dec.DecodeSubwordTokens(nil))
	})

	t.Run("subword token decoding with spaces and wordpieces", func(t *testing.T) {
		assert.Equal(t, "Hello worlding!", dec.DecodeSubwordTokens([]int{4, 5, 7, 6}))
	})

	t.Run("byte fallback decoding", func(t *testing.T) {
		assert.Equal(t, "AB", dec.DecodeSubwordTokens([]int{8, 9}))
	})

	t.Run("special tokens and the blank id are skipped", func(t *testing.T) {
		assert.Equal(t, "Hello", dec.DecodeSubwordTokens([]int{0, 1, 2, 4, 3}))
	})

	t.Run("out-of-range ids are skipped", func(t *testing.T) {
		assert.Equal(t, "Hello", dec.DecodeSubwordTokens([]int{-1, 4, 999}))
	})

	t.Run("sentencepiece underline becomes a space and runs collapse", func(t *testing.T) {
		d := NewSentencePieceDecoder([]string{"<pad>", "\u2581the", "\u2581\u2581cat"}, 0)
		assert.Equal(t, "the cat", d.DecodeSubwordTokens([]int{1, 2}))
	})

	t.Run("multi-byte utf8 assembled from byte fallbacks", func(t *testing.T) {
		d := NewSentencePieceDecoder([]string{"<pad>", "<0xC3>", "<0xA4>"}, 0)
		assert.Equal(t, "\u00e4", d.DecodeSubwordTokens([]int{1, 2}))
	})

	t.Run("leading and trailing whitespace is trimmed", func(t *testing.T) {
		d := NewSentencePieceDecoder([]string{"<pad>", " a "}, 0)
		assert.Equal(t, "a", d.DecodeSubwordTokens([]int{1}))
	})
}
