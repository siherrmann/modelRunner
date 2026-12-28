package gguf

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestReader_Hadamard(t *testing.T) {
	read := func(key string, value any) error {
		meta := map[string]any{
			"prism.hadamard.block_size": uint32(4), "prism.hadamard.sign_mode": "explicit", "prism.hadamard.axis": "input-last-dimension",
			"prism.hadamard.sign_widths": []uint32{4}, "prism.hadamard.sign_values": []int32{1, -1, 1, -1}, "prism.hadamard.weight_names": []string{"blk.0.attn_q.weight"},
		}
		if key != "" {
			meta["prism.hadamard."+key] = value
		}
		_, err := parseSynthetic(t, meta, nil).Hadamard()
		return err
	}
	t.Run("accepts the stated sign mode and axis", func(t *testing.T) {
		require.NoError(t, read("", nil))
	})
	t.Run("refuses signs that are not stored", func(t *testing.T) {
		assert.ErrorContains(t, read("sign_mode", "seeded"), `unsupported sign_mode "seeded"`)
	})
	t.Run("refuses another axis", func(t *testing.T) {
		assert.ErrorContains(t, read("axis", "output"), `unsupported axis "output"`)
	})
	t.Run("refuses signs that belong to no width", func(t *testing.T) {
		assert.ErrorContains(t, read("sign_values", []int32{1, 1, 1, 1, -1}), "sign_values has 5 entries, sign_widths sum to 4")
	})
}
