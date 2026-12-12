package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_lengthOrder(t *testing.T) {
	t.Run("longest prompt first", func(t *testing.T) {
		prompts := [][]int32{{1}, {1, 2, 3}, {1, 2}}
		assert.Equal(t, []int{1, 2, 0}, lengthOrder(prompts))
	})
	t.Run("ties keep their given order", func(t *testing.T) {
		prompts := [][]int32{{1, 2}, {3}, {4, 5}, {6}}
		assert.Equal(t, []int{0, 2, 1, 3}, lengthOrder(prompts))
	})
	t.Run("empty and single batches", func(t *testing.T) {
		assert.Empty(t, lengthOrder(nil))
		assert.Equal(t, []int{0}, lengthOrder([][]int32{{1}}))
	})
	t.Run("the result is a permutation", func(t *testing.T) {
		prompts := [][]int32{{1}, {1, 2, 3, 4}, nil, {1, 2}, {1, 2, 3}}
		order := lengthOrder(prompts)
		seen := map[int]bool{}
		for _, o := range order {
			seen[o] = true
		}
		assert.Len(t, seen, len(prompts))
	})
}

func Test_inOrder(t *testing.T) {
	t.Run("element i is in[order[i]]", func(t *testing.T) {
		assert.Equal(t, []string{"c", "a", "b"}, inOrder([]string{"a", "b", "c"}, []int{2, 0, 1}))
	})
	t.Run("nil stays nil", func(t *testing.T) {
		assert.Nil(t, inOrder[int](nil, []int{0}))
	})
	t.Run("does not modify its input", func(t *testing.T) {
		in := []int{1, 2, 3}
		_ = inOrder(in, []int{2, 1, 0})
		assert.Equal(t, []int{1, 2, 3}, in)
	})
	t.Run("an empty non-nil slice stays empty", func(t *testing.T) {
		out := inOrder([]int{}, nil)
		require.NotNil(t, out)
		assert.Empty(t, out)
	})
}

func Test_backInOrder(t *testing.T) {
	t.Run("undoes inOrder", func(t *testing.T) {
		in := []string{"a", "b", "c", "d"}
		order := []int{3, 1, 0, 2}
		assert.Equal(t, in, backInOrder(inOrder(in, order), order))
	})
	t.Run("element order[i] of the result is in[i]", func(t *testing.T) {
		assert.Equal(t, []string{"b", "c", "a"}, backInOrder([]string{"a", "b", "c"}, []int{2, 0, 1}))
	})
	t.Run("nil stays nil", func(t *testing.T) {
		assert.Nil(t, backInOrder[int](nil, []int{0}))
	})
	t.Run("an input shorter than the order skips the missing rows", func(t *testing.T) {
		assert.Equal(t, []int{9}, backInOrder([]int{9}, []int{0, 1}))
	})
}

func Test_orderedOnToken(t *testing.T) {
	t.Run("nil callback stays nil", func(t *testing.T) {
		assert.Nil(t, orderedOnToken(nil, []int{0}))
	})
	t.Run("maps engine rows back to the callers row numbers", func(t *testing.T) {
		var seqs []int
		var texts []string
		cb := orderedOnToken(func(seq int, text string) {
			seqs = append(seqs, seq)
			texts = append(texts, text)
		}, []int{2, 0, 1})
		cb(0, "a")
		cb(1, "b")
		cb(2, "c")
		assert.Equal(t, []int{2, 0, 1}, seqs)
		assert.Equal(t, []string{"a", "b", "c"}, texts)
	})
	t.Run("out of range rows pass through unchanged", func(t *testing.T) {
		var seqs []int
		cb := orderedOnToken(func(seq int, _ string) { seqs = append(seqs, seq) }, []int{1, 0})
		cb(-1, "")
		cb(5, "")
		assert.Equal(t, []int{-1, 5}, seqs)
	})
}

func Test_restoreOrder(t *testing.T) {
	t.Run("texts and truncation flags return to the callers order", func(t *testing.T) {
		stats := &BatchedStats{Truncated: []bool{true, false, false}}
		out := restoreOrder([]string{"x", "y", "z"}, stats, []int{2, 0, 1})
		assert.Equal(t, []string{"y", "z", "x"}, out)
		assert.Equal(t, []bool{false, false, true}, stats.Truncated)
	})
	t.Run("nil stats is fine", func(t *testing.T) {
		assert.Equal(t, []string{"b", "a"}, restoreOrder([]string{"a", "b"}, nil, []int{1, 0}))
	})
	t.Run("a result of the wrong length is returned as is", func(t *testing.T) {
		texts := []string{"only"}
		assert.Equal(t, texts, restoreOrder(texts, nil, []int{1, 0}))
	})
	t.Run("a truncation list of another length is left alone", func(t *testing.T) {
		stats := &BatchedStats{Truncated: []bool{true}}
		restoreOrder([]string{"a", "b"}, stats, []int{1, 0})
		assert.Equal(t, []bool{true}, stats.Truncated)
	})
}
