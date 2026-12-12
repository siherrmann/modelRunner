package segment

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestSkipWhitespace(t *testing.T) {
	t.Run("no whitespace at idx returns idx unchanged", func(t *testing.T) {
		assert.Equal(t, 0, skipWhitespace("hello", 0))
	})

	t.Run("skips a single ASCII space", func(t *testing.T) {
		assert.Equal(t, 1, skipWhitespace(" x", 0))
	})

	t.Run("skips a run of mixed ASCII whitespace", func(t *testing.T) {
		assert.Equal(t, 3, skipWhitespace(" \t\nx", 0))
	})

	t.Run("idx already at end of string returns len(text)", func(t *testing.T) {
		assert.Equal(t, 5, skipWhitespace("hello", 5))
	})

	t.Run("string that is entirely whitespace advances to len(text)", func(t *testing.T) {
		text := "   "
		assert.Equal(t, len(text), skipWhitespace(text, 0))
	})

	t.Run("stops as soon as a non-whitespace rune is found", func(t *testing.T) {
		assert.Equal(t, 2, skipWhitespace("  a  b", 0))
	})

	t.Run("decodes multi-byte Unicode whitespace (NBSP) by rune, not by byte", func(t *testing.T) {
		text := " x"
		assert.Equal(t, 2, skipWhitespace(text, 0))
	})

	t.Run("does not advance past a non-space multi-byte rune", func(t *testing.T) {
		text := "é"
		assert.Equal(t, 0, skipWhitespace(text, 0))
	})
}

func TestLoadedSegment_Split(t *testing.T) {
	dir := newSyntheticSaTCheckpoint(t)
	g := newTestGpuer(t)
	s, err := LoadSegment(backend.DriverContext{Driver: g.Driver}, g.Engine, dir)
	require.NoError(t, err)
	defer s.Close()

	t.Run("DEFAULT_THRESHOLD is wtpsplit default 0.01", func(t *testing.T) {
		assert.Equal(t, float32(0.01), float32(DEFAULT_THRESHOLD))
	})

	t.Run("empty text returns no sentences and no error", func(t *testing.T) {
		sentences, err := s.Split("", DEFAULT_THRESHOLD)
		require.NoError(t, err)
		assert.Nil(t, sentences)
	})

	t.Run("no word crosses the threshold: the whole text is one sentence", func(t *testing.T) {
		text := "go go go"
		sentences, err := s.Split(text, DEFAULT_THRESHOLD)
		require.NoError(t, err)
		require.Len(t, sentences, 1)
		assert.Equal(t, Sentence{Text: text, Start: 0, End: len(text)}, sentences[0])
	})

	t.Run("a boundary word closes the sentence right after it, absorbing trailing whitespace", func(t *testing.T) {
		text := "go stop go"
		sentences, err := s.Split(text, DEFAULT_THRESHOLD)
		require.NoError(t, err)
		require.Len(t, sentences, 2)
		assert.Equal(t, Sentence{Text: "go stop ", Start: 0, End: 8}, sentences[0])
		assert.Equal(t, Sentence{Text: "go", Start: 8, End: 10}, sentences[1])
	})

	t.Run("a boundary word at the very end still produces one sentence spanning the whole text", func(t *testing.T) {
		text := "stop  "
		sentences, err := s.Split(text, DEFAULT_THRESHOLD)
		require.NoError(t, err)
		require.Len(t, sentences, 1)
		assert.Equal(t, Sentence{Text: text, Start: 0, End: len(text)}, sentences[0])
	})

	t.Run("an explicit higher threshold ignores the 0.5 'neutral' words and only splits on the saturating boundary word", func(t *testing.T) {
		text := "hello stop hello"
		sentences, err := s.Split(text, 0.9)
		require.NoError(t, err)
		require.Len(t, sentences, 2)
		assert.Equal(t, Sentence{Text: "hello stop ", Start: 0, End: 11}, sentences[0])
		assert.Equal(t, Sentence{Text: "hello", Start: 11, End: 16}, sentences[1])
	})

	t.Run("multiple boundary words produce multiple sentences in order", func(t *testing.T) {
		text := "go stop go stop go"
		sentences, err := s.Split(text, DEFAULT_THRESHOLD)
		require.NoError(t, err)
		require.Len(t, sentences, 3)
		assert.Equal(t, "go stop ", sentences[0].Text)
		assert.Equal(t, "go stop ", sentences[1].Text)
		assert.Equal(t, "go", sentences[2].Text)
		assert.Equal(t, 0, sentences[0].Start)
		assert.Equal(t, sentences[0].End, sentences[1].Start)
		assert.Equal(t, sentences[1].End, sentences[2].Start)
		assert.Equal(t, len(text), sentences[2].End)
	})

	t.Run("a text longer than one forward pass is split at its boundary words across the windows", func(t *testing.T) {
		first := strings.Repeat("go ", 10) + "stop "
		second := strings.Repeat("go ", 8) + "stop "
		text := first + second + "go go"
		sentences, err := s.Split(text, DEFAULT_THRESHOLD)
		require.NoError(t, err)
		require.Len(t, sentences, 3)
		assert.Equal(t, first, sentences[0].Text)
		assert.Equal(t, second, sentences[1].Text)
		assert.Equal(t, "go go", sentences[2].Text)
	})
}
