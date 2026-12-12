package tokenrows

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewReader(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		mr := newTinyRunner(t)
		r, err := NewReader(mr, newModelFile(t, 10), ReaderOptions{})
		require.NoError(t, err)
		assert.Same(t, mr, r.mr)
		assert.Equal(t, 14, r.opt.Layer)
		assert.Equal(t, 1500, r.opt.MaxTokens)
		assert.Equal(t, 768, r.opt.QuestionTokens)
		assert.Equal(t, DefaultRowBatch, r.opt.Batch)
	})

	t.Run("KeepsGivenOptions", func(t *testing.T) {
		o := ReaderOptions{Layer: 3, MaxTokens: 9, QuestionTokens: 5, Batch: 2}
		r, err := NewReader(newTinyRunner(t), newModelFile(t, 10), o)
		require.NoError(t, err)
		assert.Equal(t, o, r.opt)
	})

	t.Run("MissingModelFile", func(t *testing.T) {
		r, err := NewReader(newTinyRunner(t), filepath.Join(t.TempDir(), "missing.gguf"), ReaderOptions{})
		assert.Nil(t, r)
		assert.ErrorContains(t, err, "tokenrows: model file")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestReader_Signature(t *testing.T) {
	t.Run("NamesFileSizeLayerAndCut", func(t *testing.T) {
		r, err := NewReader(nil, newModelFile(t, 123), ReaderOptions{Layer: 7, MaxTokens: 50})
		require.NoError(t, err)
		sig := r.Signature()
		assert.Contains(t, sig, "gguf=tiny.gguf|")
		assert.Contains(t, sig, "|bytes=123|")
		assert.Contains(t, sig, "|tap=7|")
		assert.Contains(t, sig, "|max=50|")
		assert.Contains(t, sig, "|v=2|")
		assert.NotContains(t, sig, string(filepath.Separator)+"tiny.gguf")
	})

	t.Run("DiffersByLayerAndSize", func(t *testing.T) {
		path := newModelFile(t, 10)
		a, err := NewReader(nil, path, ReaderOptions{})
		require.NoError(t, err)
		b, err := NewReader(nil, path, ReaderOptions{Layer: 15})
		require.NoError(t, err)
		c, err := NewReader(nil, newModelFile(t, 11), ReaderOptions{})
		require.NoError(t, err)
		assert.Contains(t, a.Signature(), "|tap=14|")
		assert.NotEqual(t, a.Signature(), b.Signature())
		assert.NotEqual(t, a.Signature(), c.Signature())
	})
}

func TestReader_encode(t *testing.T) {
	t.Run("PrependsBOS", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		seqs, err := r.encode([]string{"<a><b>", "<b><a><a>"}, 10, false)
		require.NoError(t, err)
		assert.Equal(t, [][]int32{{1, 3, 4}, {1, 4, 3, 3}}, seqs)
	})

	t.Run("CutsAtMaxTokens", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		seqs, err := r.encode([]string{"<a><b><a><b>"}, 3, false)
		require.NoError(t, err)
		assert.Equal(t, [][]int32{{1, 3, 4}}, seqs)
	})

	t.Run("KeepsTheEndAfterBOS", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		seqs, err := r.encode([]string{"<a><a><b><b>"}, 3, true)
		require.NoError(t, err)
		assert.Equal(t, [][]int32{{1, 4, 4}}, seqs)
	})

	t.Run("KeepEndUnderTheCapIsWhole", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		seqs, err := r.encode([]string{"<a><b>"}, 10, true)
		require.NoError(t, err)
		assert.Equal(t, [][]int32{{1, 3, 4}}, seqs)
	})

	t.Run("TooShort", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		seqs, err := r.encode([]string{"<a>", ""}, 10, false)
		assert.Nil(t, seqs)
		assert.ErrorContains(t, err, "tokenrows: text 1 reads as 1 tokens, needs 2")
	})

	t.Run("CutBelowTwo", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		_, err := r.encode([]string{"<a><b>"}, 1, false)
		assert.ErrorContains(t, err, "tokenrows: text 0 reads as 1 tokens, needs 2")
	})
}

func TestReader_Rows(t *testing.T) {
	t.Run("NoTexts", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.Rows(nil)
		require.NoError(t, err)
		assert.Nil(t, rows)
	})

	t.Run("TextTooShort", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.Rows([]string{""})
		assert.Nil(t, rows)
		assert.ErrorContains(t, err, "needs 2")
	})

	t.Run("UninitialisedRunner", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{Batch: 1})
		rows, err := r.Rows([]string{"<a><b>"})
		assert.Nil(t, rows)
		assert.ErrorContains(t, err, "tokenrows: prefill of 1 sequences")
	})

	t.Run("FlintModel", func(t *testing.T) {
		r := newFlintReader(t, ReaderOptions{Batch: 1})
		texts := []string{"abc def", "ghijk"}
		rows, err := r.Rows(texts)
		require.NoError(t, err)
		require.Len(t, rows, 2)
		for i, tr := range rows {
			ids, err := r.mr.Tokenizer.Encode(texts[i], true, true)
			require.NoError(t, err)
			assert.Equal(t, ids[1:], tr.Tokens, "every token but the first")
			require.NotEmpty(t, tr.Tokens)
			assert.Zero(t, len(tr.Rows)%len(tr.Tokens))
		}
		assert.Equal(t, len(rows[0].Rows)/len(rows[0].Tokens), len(rows[1].Rows)/len(rows[1].Tokens), "one width")
	})

	t.Run("FlintModelCutAtMaxTokens", func(t *testing.T) {
		r := newFlintReader(t, ReaderOptions{MaxTokens: 3})
		rows, err := r.Rows([]string{"abcdefgh"})
		require.NoError(t, err)
		assert.Len(t, rows[0].Tokens, 2)
	})
}

func TestReader_QuestionRows(t *testing.T) {
	t.Run("TextTooShort", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.QuestionRows("")
		assert.Equal(t, TextRows{}, rows)
		assert.ErrorContains(t, err, "needs 2")
	})

	t.Run("CutAtQuestionTokens", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{QuestionTokens: 1})
		_, err := r.QuestionRows("<a><b><a>")
		assert.ErrorContains(t, err, "tokenrows: text 0 reads as 1 tokens, needs 2")
	})

	t.Run("UninitialisedRunner", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.QuestionRows("<a><b>")
		assert.Equal(t, TextRows{}, rows)
		assert.ErrorContains(t, err, "tokenrows: prefill of 1 sequences")
	})

	t.Run("FlintModelKeepsTheEnd", func(t *testing.T) {
		r := newFlintReader(t, ReaderOptions{QuestionTokens: 4})
		ids, err := r.mr.Tokenizer.Encode("abcdefgh", true, true)
		require.NoError(t, err)
		rows, err := r.QuestionRows("abcdefgh")
		require.NoError(t, err)
		assert.Equal(t, ids[len(ids)-3:], rows.Tokens, "the first token, then the end")
		assert.NotEmpty(t, rows.Rows)
	})
}

func TestReader_hostRows(t *testing.T) {
	t.Run("SequenceTooShort", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.hostRows([][]int32{{1}}, 1)
		assert.Nil(t, rows)
		assert.ErrorContains(t, err, "tokenrows: sequence 0 has 1 tokens, needs 2")
	})

	t.Run("UninitialisedRunner", func(t *testing.T) {
		r := newTinyReader(t, ReaderOptions{})
		rows, err := r.hostRows([][]int32{{1, 3, 4}, {1, 4}}, 2)
		assert.Nil(t, rows)
		assert.ErrorContains(t, err, "tokenrows: prefill of 2 sequences")
	})

	t.Run("FlintModel", func(t *testing.T) {
		r := newFlintReader(t, ReaderOptions{})
		rows, err := r.hostRows([][]int32{{0, 3, 4}, {0, 5}}, 2)
		require.NoError(t, err)
		require.Len(t, rows, 2)
		assert.Equal(t, []int32{3, 4}, rows[0].Tokens)
		assert.Equal(t, []int32{5}, rows[1].Tokens)
		assert.Equal(t, 2*len(rows[1].Rows), len(rows[0].Rows))
	})
}
