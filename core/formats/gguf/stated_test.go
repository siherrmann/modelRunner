package gguf

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// The stated values are read with the general.architecture prefix, exactly as the checkpoint has them, next to the derived fields.
func TestModelConfigStatedValues(t *testing.T) {
	cfg := cfgOf(t, map[string]any{
		"general.architecture":                    "gemma4",
		"gemma4.block_count":                      uint32(6),
		"gemma4.embedding_length":                 uint32(32),
		"gemma4.attention.head_count":             uint32(4),
		"gemma4.attention.key_length":             uint32(16),
		"gemma4.attention.key_length_swa":         uint32(8),
		"gemma4.rope.dimension_count":             uint32(16),
		"gemma4.rope.dimension_count_swa":         uint32(8),
		"gemma4.rope.freq_base_swa":               float32(1e4),
		"gemma4.attention.sliding_window_pattern": []bool{true, true, true, true, true, false},
		"gemma4.attention.rope_pattern":           []bool{true, false, true, true, true, true},
		"gemma4.full_attention_interval":          uint32(3),
		"gemma4.leading_dense_block_count":        uint32(1),
	}, nil)
	require.Equal(t, uint32(16), cfg.KeyLength)
	require.Equal(t, uint32(8), cfg.KeyLengthSWA)
	require.Equal(t, uint32(16), cfg.RopeDimensionCount)
	require.Equal(t, uint32(8), cfg.RopeDimensionCountSWA)
	require.Equal(t, float32(1e4), cfg.RopeThetaSWA)
	require.Equal(t, []bool{true, true, true, true, true, false}, cfg.SlidingWindowPattern)
	require.Equal(t, []bool{true, false, true, true, true, true}, cfg.RopePattern)
	require.Equal(t, uint32(3), cfg.FullAttentionInterval)
	require.Equal(t, uint32(1), cfg.LeadingDenseBlocks)

	empty := cfgOf(t, map[string]any{"general.architecture": "llama", "llama.block_count": uint32(1)}, nil)
	require.Zero(t, empty.KeyLength)
	require.Nil(t, empty.SlidingWindowPattern, "absent keys stay zero")
}

// llama.cpp writes the attention softcap as <arch>.attn_logit_softcapping (Gemma 2).
func TestModelConfigAttnSoftcapKey(t *testing.T) {
	cfg := cfgOf(t, map[string]any{"general.architecture": "gemma2", "gemma2.block_count": uint32(1), "gemma2.attn_logit_softcapping": float32(50)}, nil)
	require.Equal(t, float32(50), cfg.AttnSoftcapping)
}

func TestReaderHadamard(t *testing.T) {
	meta := func() map[string]any {
		return map[string]any{
			"general.architecture":                "qwen35",
			"prism.hadamard.block_size":           uint32(4),
			"prism.hadamard.transform":            "normalized-sylvester-walsh-hadamard",
			"prism.hadamard.sign_widths":          []uint32{4, 8},
			"prism.hadamard.sign_values":          []int32{1, -1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1},
			"prism.hadamard.weight_names":         []string{"blk.0.attn_q.weight"},
			"prism.hadamard.inverse_weight_names": []string{"token_embd.weight"},
			"prism.hadamard.gdn_v_grouped":        true,
		}
	}
	h, err := parseSynthetic(t, meta(), nil).Hadamard()
	require.NoError(t, err)
	require.Equal(t, 4, h.Block)
	require.Equal(t, []int{4, 8}, h.Widths)
	require.Equal(t, []float32{1, -1, 1, -1}, h.Signs[4])
	require.Equal(t, []float32{1, 1, -1, -1, 1, 1, 1, -1}, h.Signs[8])
	require.True(t, h.Folded["blk.0.attn_q.weight"])
	require.Equal(t, 4, h.Blocks["blk.0.attn_q.weight"], "no block_sizes: the global block")
	require.True(t, h.InverseEmbed)

	v3 := meta()
	v3["prism.hadamard.weight_names"] = []string{"blk.0.attn_q.weight", "blk.0.ffn_up.weight"}
	v3["prism.hadamard.block_sizes"] = []uint32{8, 0}
	h3, err := parseSynthetic(t, v3, nil).Hadamard()
	require.NoError(t, err)
	require.Equal(t, map[string]int{"blk.0.attn_q.weight": 8, "blk.0.ffn_up.weight": 4}, h3.Blocks, "0 stands for the global block")
	require.True(t, h.GDNVGrouped)

	small := meta()
	small["prism.hadamard.block_size"] = uint32(8)
	small["prism.hadamard.block_sizes"] = []uint32{4}
	hs, err := parseSynthetic(t, small, nil).Hadamard()
	require.NoError(t, err, "a width below the global block is fine when a smaller block is in use")
	require.Equal(t, []int{4, 8}, hs.Widths)

	none, err := parseSynthetic(t, map[string]any{"general.architecture": "llama"}, nil).Hadamard()
	require.NoError(t, err)
	require.Nil(t, none, "not a folded checkpoint")

	for name, mutate := range map[string]func(m map[string]any){
		"transform":     func(m map[string]any) { m["prism.hadamard.transform"] = "other" },
		"sign count":    func(m map[string]any) { m["prism.hadamard.sign_values"] = []int32{1, 1} },
		"block":         func(m map[string]any) { m["prism.hadamard.sign_widths"] = []uint32{6, 6} },
		"inverse":       func(m map[string]any) { m["prism.hadamard.inverse_weight_names"] = []string{"output.weight"} },
		"missing signs": func(m map[string]any) { delete(m, "prism.hadamard.sign_values") },
		"block count":   func(m map[string]any) { m["prism.hadamard.block_sizes"] = []uint32{4, 4} },
		"odd block":     func(m map[string]any) { m["prism.hadamard.block_sizes"] = []uint32{6} },
	} {
		m := meta()
		mutate(m)
		_, err := parseSynthetic(t, m, nil).Hadamard()
		require.Error(t, err, name)
	}
}
