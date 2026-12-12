package encoder

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/media/text"
)

// fairseqTestVocab is a tiny real WordPiece vocabulary used as the "inner"
// tokenizer fairseqOffsetTokenizer wraps below. A real (fast, already-
// covered-elsewhere) text.WordPieceTokenizer is used instead of a mock:
// modelTokenizer is unexported (deliberately left out of .mockery.yml's
// generated-mock packages -- see that file's comment), and every method
// this wrapper calls (Encode/EncodePair/ClsID/SepID) is pure, deterministic
// logic a real tokenizer already exercises for real, so there is nothing a
// mock would add here beyond what real computed correctness already gives.
var fairseqTestVocab = []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo", "bar"}

// TODO: add comment
func newFairseqTestInner(t *testing.T) *text.WordPieceTokenizer {
	t.Helper()
	tok := &text.WordPieceTokenizer{}
	require.NoError(t, tok.InitFromVocab(fairseqTestVocab, true))
	return tok
}

func TestNewFairseqOffsetTokenizer(t *testing.T) {
	inner := newFairseqTestInner(t)
	require.EqualValues(t, 2, inner.ClsID())
	require.EqualValues(t, 3, inner.SepID())

	f := newFairseqOffsetTokenizer(inner)

	t.Run("ClsID is pinned to the fixed fairseq id 0, not the inner tokenizer's raw id", func(t *testing.T) {
		assert.EqualValues(t, 0, f.ClsID())
	})
	t.Run("SepID is pinned to the fixed fairseq id 2, not the inner tokenizer's raw id", func(t *testing.T) {
		assert.EqualValues(t, 2, f.SepID())
	})
}

func TestFairseqOffsetTokenizer_remap(t *testing.T) {
	inner := newFairseqTestInner(t)
	f := &fairseqOffsetTokenizer{inner: inner}

	t.Run("the inner tokenizer's [CLS] id remaps to 0", func(t *testing.T) {
		assert.EqualValues(t, 0, f.remap(inner.ClsID()))
	})
	t.Run("the inner tokenizer's [SEP] id remaps to 2", func(t *testing.T) {
		assert.EqualValues(t, 2, f.remap(inner.SepID()))
	})
	t.Run("every other id shifts by +1", func(t *testing.T) {
		for _, id := range []int32{0, 1, 4, 5, 6, 7, 8} {
			assert.EqualValuesf(t, id+1, f.remap(id), "remap(%d)", id)
		}
	})
}

func TestFairseqOffsetTokenizer_Encode(t *testing.T) {
	inner := newFairseqTestInner(t)
	f := newFairseqOffsetTokenizer(inner)

	t.Run("framed encode remaps CLS/SEP and shifts ordinary ids by one", func(t *testing.T) {
		got, err := f.Encode("hello world", true, true)
		require.NoError(t, err)

		innerIDs, err := inner.Encode("hello world", true, true)
		require.NoError(t, err)
		require.Equal(t, []int32{2, 5, 6, 3}, innerIDs, "sanity check on the raw ids this test's expectations are built from")

		assert.Equal(t, []int32{0, 6, 7, 2}, got)
	})

	t.Run("unframed encode still shifts ordinary ids by one", func(t *testing.T) {
		got, err := f.Encode("foo bar", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int32{8, 9}, got)
	})
}

func TestFairseqOffsetTokenizer_EncodePair(t *testing.T) {
	inner := newFairseqTestInner(t)
	f := newFairseqOffsetTokenizer(inner)

	ids, types, err := f.EncodePair("hello", "world")
	require.NoError(t, err)

	innerIDs, innerTypes, err := inner.EncodePair("hello", "world")
	require.NoError(t, err)
	require.Equal(t, []int32{2, 5, 3, 6, 3}, innerIDs, "sanity check on the raw ids this test's expectations are built from")

	t.Run("ids are remapped the same way Encode remaps them", func(t *testing.T) {
		assert.Equal(t, []int32{0, 6, 2, 7, 2}, ids)
	})
	t.Run("token_type_ids pass through unchanged -- only token ids get remapped", func(t *testing.T) {
		assert.Equal(t, innerTypes, types)
		assert.Equal(t, []int32{0, 0, 0, 1, 1}, types)
	})
}

func TestFairseqOffsetTokenizer_ClsID(t *testing.T) {
	f := newFairseqOffsetTokenizer(newFairseqTestInner(t))
	assert.EqualValues(t, 0, f.ClsID())
}

func TestFairseqOffsetTokenizer_SepID(t *testing.T) {
	f := newFairseqOffsetTokenizer(newFairseqTestInner(t))
	assert.EqualValues(t, 2, f.SepID())
}
