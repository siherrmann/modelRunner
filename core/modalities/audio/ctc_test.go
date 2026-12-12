package audio

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCTCDecodeIDs(t *testing.T) {
	vocab := []string{"<pad>", "h", "e", "l", "o", " "}
	blankID := 0

	t.Run("empty ids", func(t *testing.T) {
		assert.Equal(t, "", CTCDecodeIDs(nil, vocab, blankID))
	})

	t.Run("standard decoding with blanks and repeated tokens", func(t *testing.T) {
		ids := []int32{1, 1, 2, 0, 3, 3, 0, 3, 4}
		assert.Equal(t, "hello", CTCDecodeIDs(ids, vocab, blankID))
	})

	t.Run("all blank frames give empty text", func(t *testing.T) {
		assert.Equal(t, "", CTCDecodeIDs([]int32{0, 0}, vocab, blankID))
	})

	t.Run("a blank separates a repeated token into two emissions", func(t *testing.T) {
		assert.Equal(t, "ll", CTCDecodeIDs([]int32{3, 0, 3}, vocab, blankID))
	})

	t.Run("blank id other than zero", func(t *testing.T) {
		v := []string{"a", "b", "<blank>"}
		assert.Equal(t, "ab", CTCDecodeIDs([]int32{0, 2, 1, 1}, v, 2))
	})
}
