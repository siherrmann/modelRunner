package selector

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_newBuilder(t *testing.T) {
	t.Run("TokenisesThePieces", func(t *testing.T) {
		b, err := newBuilder(fakeTok{}, 4)
		require.NoError(t, err)
		assert.Equal(t, []int32{1}, b.bos)
		assert.Equal(t, []int32{'\n', '\n'}, b.sep)
		assert.Equal(t, []int32{'\n'}, b.nl)
		assert.Equal(t, 4, b.capTokens)
	})
	for _, tc := range []struct {
		name string
		tok  failTok
	}{
		{"BOSError", failTok{fail: "", failBOS: true}},
		{"SeparatorError", failTok{fail: SepText}},
		{"NewlineError", failTok{fail: NLText}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newBuilder(tc.tok, 4)
			assert.ErrorIs(t, err, errBoom)
		})
	}
	for _, tc := range []struct {
		name string
		tok  failTok
	}{
		{"EmptySeparator", failTok{empty: SepText, fail: "-"}},
		{"EmptyNewline", failTok{empty: NLText, fail: "-"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newBuilder(tc.tok, 4)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "empty separator / newline")
		})
	}
}

func Test_builder_text(t *testing.T) {
	t.Run("Cached", func(t *testing.T) {
		b, err := newBuilder(fakeTok{}, 4)
		require.NoError(t, err)
		a, err := b.text("ab")
		require.NoError(t, err)
		assert.Equal(t, []int32{'a', 'b'}, a)
		b.cache["ab"] = []int32{9}
		a, err = b.text("ab")
		require.NoError(t, err)
		assert.Equal(t, []int32{9}, a, "the second call reads the cache")
	})
	t.Run("Error", func(t *testing.T) {
		b, err := newBuilder(failTok{fail: "x"}, 4)
		require.NoError(t, err)
		_, err = b.text("x")
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("FullCacheIsDropped", func(t *testing.T) {
		b, err := newBuilder(fakeTok{}, 4)
		require.NoError(t, err)
		for i := 0; i <= 20000; i++ {
			b.cache[fmt.Sprint(i)] = nil
		}
		_, err = b.text("new")
		require.NoError(t, err)
		assert.Len(t, b.cache, 1)
	})
}

func Test_builder_layout(t *testing.T) {
	t.Run("Segments", func(t *testing.T) {
		b, err := newBuilder(fakeTok{}, 4)
		require.NoError(t, err)
		l, err := b.layout("q?", []Candidate{{ID: "a", Text: "abcdefgh"}, {ID: "b", Text: "xy"}})
		require.NoError(t, err)
		// BOS, a (cut to 4), "\n\n", b (2), "\n\n", question (2), "\n"
		assert.Equal(t, []int{0, 1, 5, 7, 9, 11}, l.segStart[:6]) // BOS, a, sep, b, sep, question
		assert.Equal(t, []int{2, 0, 2, 1, 2, 3}, l.segBucket[:6])
		assert.Equal(t, []int{1, 7}, l.start)
		assert.Equal(t, []int{4, 2}, l.length)
		assert.Equal(t, 11, l.qStart)
		assert.Equal(t, len(l.tokens)-1, l.qEnd)
		assert.Equal(t, int32(1), l.tokens[0], "BOS first")
	})
	t.Run("WithoutBOS", func(t *testing.T) {
		b, err := newBuilder(failTok{emptyBOS: true, fail: "-"}, 4)
		require.NoError(t, err)
		l, err := b.layout("q?", []Candidate{{ID: "a", Text: "abcdefgh"}})
		require.NoError(t, err)
		assert.Equal(t, []int{0, 4, 6}, l.segStart[:3], "candidate, separator, question")
		assert.Equal(t, []int{0, 1, 2}, l.segBucket[:3])
		assert.Equal(t, 6, l.qStart)
	})
	t.Run("RejectsEmptyCandidateAndQuestion", func(t *testing.T) {
		b, err := newBuilder(fakeTok{}, 8)
		require.NoError(t, err)
		_, err = b.layout("q", []Candidate{{ID: "a", Text: ""}})
		require.Error(t, err)
		_, err = b.layout("", []Candidate{{ID: "a", Text: "x"}})
		require.Error(t, err)
	})
	t.Run("QuestionError", func(t *testing.T) {
		b, err := newBuilder(failTok{fail: "q"}, 8)
		require.NoError(t, err)
		_, err = b.layout("q", []Candidate{{ID: "a", Text: "x"}})
		assert.ErrorIs(t, err, errBoom)
	})
	t.Run("CandidateError", func(t *testing.T) {
		b, err := newBuilder(failTok{fail: "x"}, 8)
		require.NoError(t, err)
		_, err = b.layout("q", []Candidate{{ID: "a", Text: "x"}})
		assert.ErrorIs(t, err, errBoom)
	})
}
