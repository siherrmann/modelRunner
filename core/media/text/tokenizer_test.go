package text

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var (
	_ Tokenizer = (*BPETokenizerWrapper)(nil)
	_ Tokenizer = (*WordPieceTokenizerWrapper)(nil)
)

func TestNewBPETokenizerWrapper(t *testing.T) {
	t.Run("wraps the tokenizer", func(t *testing.T) {
		bpe := newSPTestTokenizer(t, false)
		w := NewBPETokenizerWrapper(bpe)
		require.NotNil(t, w)
		assert.Same(t, bpe, w.bpe)
	})
	t.Run("nil tokenizer is accepted", func(t *testing.T) {
		w := NewBPETokenizerWrapper(nil)
		require.NotNil(t, w)
		assert.Nil(t, w.bpe)
	})
}

func TestBPETokenizerWrapper_Encode(t *testing.T) {
	ctx := context.Background()
	w := NewBPETokenizerWrapper(newSPTestTokenizer(t, false))
	t.Run("converts ids to int", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int{15}, got)
	})
	t.Run("adds bos", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int{1, 15}, got)
	})
	t.Run("adds eos", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int{15, 2}, got)
	})
	t.Run("adds bos and eos", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int{1, 15, 2}, got)
	})
	t.Run("special tokens in the text are parsed", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello</s>hello", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int{15, 2, 14}, got)
	})
	t.Run("no eos id means no eos is appended", func(t *testing.T) {
		bpe := &BPETokenizer{}
		require.NoError(t, bpe.InitFromGGUF([]string{"a", "b"}, []float32{0, 0}, nil, "gpt2"))
		got, err := NewBPETokenizerWrapper(bpe).Encode(ctx, "a", false, true)
		require.NoError(t, err)
		assert.Len(t, got, 1)
	})
	t.Run("empty text", func(t *testing.T) {
		got, err := w.Encode(ctx, "", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int{1, 2}, got, "bos for the empty text plus the appended eos")
	})
	t.Run("uninitialised tokenizer", func(t *testing.T) {
		got, err := NewBPETokenizerWrapper(nil).Encode(ctx, "hello", true, false)
		assert.ErrorContains(t, err, "tokenizer uninitialized")
		assert.Nil(t, got)
	})
}

func TestBPETokenizerWrapper_Decode(t *testing.T) {
	ctx := context.Background()
	w := NewBPETokenizerWrapper(newSPTestTokenizer(t, false))
	t.Run("converts ints back to text", func(t *testing.T) {
		got, err := w.Decode(ctx, []int{15, 3, 8})
		require.NoError(t, err)
		assert.Equal(t, " hello w", got)
	})
	t.Run("control tokens are dropped", func(t *testing.T) {
		got, err := w.Decode(ctx, []int{1, 14, 2})
		require.NoError(t, err)
		assert.Equal(t, "hello", got)
	})
	t.Run("empty input", func(t *testing.T) {
		got, err := w.Decode(ctx, nil)
		require.NoError(t, err)
		assert.Equal(t, "", got)
	})
	t.Run("encode then decode round trip", func(t *testing.T) {
		ids, err := w.Encode(ctx, "hello", true, true)
		require.NoError(t, err)
		got, err := w.Decode(ctx, ids)
		require.NoError(t, err)
		assert.Equal(t, " hello", got)
	})
	t.Run("uninitialised tokenizer", func(t *testing.T) {
		got, err := NewBPETokenizerWrapper(nil).Decode(ctx, []int{1, 2})
		assert.ErrorContains(t, err, "tokenizer uninitialized")
		assert.Equal(t, "", got)
	})
}

func TestBPETokenizerWrapper_VocabSize(t *testing.T) {
	t.Run("delegates to the tokenizer", func(t *testing.T) {
		assert.Equal(t, 16, NewBPETokenizerWrapper(newSPTestTokenizer(t, false)).VocabSize())
	})
	t.Run("nil tokenizer", func(t *testing.T) {
		assert.Equal(t, 0, NewBPETokenizerWrapper(nil).VocabSize())
	})
}

func TestNewWordPieceTokenizerWrapper(t *testing.T) {
	t.Run("wraps the tokenizer", func(t *testing.T) {
		wpm := newBertMiniTokenizer(t)
		w := NewWordPieceTokenizerWrapper(wpm)
		require.NotNil(t, w)
		assert.Same(t, wpm, w.wpm)
	})
	t.Run("nil tokenizer is accepted", func(t *testing.T) {
		w := NewWordPieceTokenizerWrapper(nil)
		require.NotNil(t, w)
		assert.Nil(t, w.wpm)
	})
}

func TestWordPieceTokenizerWrapper_Encode(t *testing.T) {
	ctx := context.Background()
	w := NewWordPieceTokenizerWrapper(newBertMiniTokenizer(t))
	t.Run("bos and eos map to cls and sep", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello world", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int{2, 5, 6, 3}, got)
	})
	t.Run("no framing", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello world", false, false)
		require.NoError(t, err)
		assert.Equal(t, []int{5, 6}, got)
	})
	t.Run("only the leading token", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", true, false)
		require.NoError(t, err)
		assert.Equal(t, []int{2, 5}, got)
	})
	t.Run("only the trailing token", func(t *testing.T) {
		got, err := w.Encode(ctx, "hello", false, true)
		require.NoError(t, err)
		assert.Equal(t, []int{5, 3}, got)
	})
	t.Run("empty text", func(t *testing.T) {
		got, err := w.Encode(ctx, "", true, true)
		require.NoError(t, err)
		assert.Equal(t, []int{2, 3}, got)
	})
	t.Run("uninitialised tokenizer", func(t *testing.T) {
		got, err := NewWordPieceTokenizerWrapper(nil).Encode(ctx, "x", false, false)
		assert.ErrorContains(t, err, "tokenizer uninitialized")
		assert.Nil(t, got)
	})
	t.Run("zero value wrapper", func(t *testing.T) {
		var zero WordPieceTokenizerWrapper
		_, err := zero.Encode(ctx, "x", false, false)
		assert.ErrorContains(t, err, "tokenizer uninitialized")
	})
}

func TestWordPieceTokenizerWrapper_Decode(t *testing.T) {
	ctx := context.Background()
	w := NewWordPieceTokenizerWrapper(newBertMiniTokenizer(t))
	t.Run("joins subwords and drops framing", func(t *testing.T) {
		got, err := w.Decode(ctx, []int{2, 11, 12, 3})
		require.NoError(t, err)
		assert.Equal(t, "playing", got)
	})
	t.Run("encode then decode round trip", func(t *testing.T) {
		ids, err := w.Encode(ctx, "hello world", true, true)
		require.NoError(t, err)
		got, err := w.Decode(ctx, ids)
		require.NoError(t, err)
		assert.Equal(t, "hello world", got)
	})
	t.Run("empty input", func(t *testing.T) {
		got, err := w.Decode(ctx, nil)
		require.NoError(t, err)
		assert.Equal(t, "", got)
	})
	t.Run("uninitialised tokenizer", func(t *testing.T) {
		got, err := NewWordPieceTokenizerWrapper(nil).Decode(ctx, []int{0})
		assert.ErrorContains(t, err, "tokenizer uninitialized")
		assert.Equal(t, "", got)
	})
}

func TestWordPieceTokenizerWrapper_VocabSize(t *testing.T) {
	t.Run("delegates to the tokenizer", func(t *testing.T) {
		assert.Equal(t, len(bertMiniVocab()), NewWordPieceTokenizerWrapper(newBertMiniTokenizer(t)).VocabSize())
	})
	t.Run("nil tokenizer", func(t *testing.T) {
		assert.Equal(t, 0, NewWordPieceTokenizerWrapper(nil).VocabSize())
		var zero WordPieceTokenizerWrapper
		assert.Equal(t, 0, zero.VocabSize())
	})
}
