package model

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestValidate(t *testing.T) {
	t.Run("a valid object passes", func(t *testing.T) {
		assert.NoError(t, Validate(&Model{Kind: KIND_COMPLETION, Path: "/m.gguf"}, TAG_CREATE))
	})

	t.Run("a broken tag wraps ErrInvalid and names the field", func(t *testing.T) {
		err := Validate(&Model{Kind: "video", Path: "/m.gguf"}, TAG_CREATE)
		assert.ErrorIs(t, err, ErrInvalid)
		assert.ErrorContains(t, err, "kind")
	})

	t.Run("a block size wider than the diffusion tile is invalid", func(t *testing.T) {
		assert.NoError(t, Validate(&Model{Kind: KIND_COMPLETION, Path: "/m", BlockSize: 64, BlockSteps: 8}, TAG_CREATE))
		err := Validate(&Model{Kind: KIND_COMPLETION, Path: "/m", BlockSize: 65, BlockSteps: 8}, TAG_CREATE)
		assert.ErrorIs(t, err, ErrInvalid)
		assert.ErrorContains(t, err, "blockSize")
		assert.ErrorIs(t, Validate(&Model{Kind: KIND_COMPLETION, Path: "/m", BlockSteps: -1}, TAG_CREATE), ErrInvalid)
	})

	t.Run("only the tag of the action is checked", func(t *testing.T) {
		assert.NoError(t, Validate(&Model{ID: "m"}, TAG_UPDATE))
		assert.ErrorIs(t, Validate(&Model{}, TAG_UPDATE), ErrInvalid)
	})

	t.Run("a filter is checked by the list tag", func(t *testing.T) {
		assert.NoError(t, Validate(&ModelFilter{}, TAG_LIST))
		assert.ErrorIs(t, Validate(&ModelFilter{Kind: "video"}, TAG_LIST), ErrInvalid)
	})
}
