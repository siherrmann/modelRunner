package vlm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// olmOCR-2-7B-1025's real vision_config, verbatim from its published
// config.json -- the same shape TestLoadQwen25VLVisionConfig_RealMMProj pins
// for the GGUF path in qwen25vlVisionConfig_test.go, so this test can assert
// the two loaders land on identical Qwen25VLVisionConfig values.

func writeConfigJSON(t *testing.T, dir, contents string) string {
	t.Helper()
	path := filepath.Join(dir, "config.json")
	require.NoError(t, os.WriteFile(path, []byte(contents), 0o644))
	return path
}

func TestLoadQwen25VLVisionConfigFromHF(t *testing.T) {
	const olmocrHFVisionConfigJSON = `{
	"vision_config": {
		"depth": 32,
		"fullatt_block_indexes": [7, 15, 23, 31],
		"hidden_act": "silu",
		"hidden_size": 1280,
		"intermediate_size": 3420,
		"num_heads": 16,
		"out_hidden_size": 3584,
		"patch_size": 14,
		"window_size": 112
	}
}`
	t.Run("ValidConfigMatchesRealOlmOCR2Shape", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, olmocrHFVisionConfigJSON)

		cfg, err := LoadQwen25VLVisionConfigFromHF(dir)
		require.NoError(t, err)

		assert.Equal(t, 1280, cfg.EmbeddingDim)
		assert.Equal(t, 32, cfg.Depth)
		assert.Equal(t, 16, cfg.NumHeads)
		assert.Equal(t, 3420, cfg.InterDim)
		assert.Equal(t, 14, cfg.PatchSize)
		assert.Equal(t, 3584, cfg.OutHiddenDim)
		assert.InDelta(t, 1e-6, cfg.NormEps, 1e-7)
		assert.Equal(t, 112, cfg.WindowSize)
		assert.Equal(t, 80, cfg.HeadDim())
		assert.Equal(t, 8, cfg.WAPattern)

		full := cfg.FullAttentionLayers()
		require.Len(t, full, 32)
		for i, want := range map[int]bool{7: true, 15: true, 23: true, 31: true} {
			assert.Equal(t, want, full[i], "layer %d", i)
		}
	})

	t.Run("AcceptsConfigPathAsDirectoryOrDirectFile", func(t *testing.T) {
		dir := t.TempDir()
		path := writeConfigJSON(t, dir, olmocrHFVisionConfigJSON)

		fromDir, err := LoadQwen25VLVisionConfigFromHF(dir)
		require.NoError(t, err)
		fromFile, err := LoadQwen25VLVisionConfigFromHF(path)
		require.NoError(t, err)
		assert.Equal(t, fromDir, fromFile)
	})

	t.Run("MissingWindowSizeFallsBackToDefault", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23, 31],
				"hidden_act": "silu", "hidden_size": 1280,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14
			}
		}`)
		cfg, err := LoadQwen25VLVisionConfigFromHF(dir)
		require.NoError(t, err)
		assert.Equal(t, DEFAULT_QWEN_25_VL_WINDOW_SIZE, cfg.WindowSize)
	})

	t.Run("RejectsMissingFile", func(t *testing.T) {
		_, err := LoadQwen25VLVisionConfigFromHF(filepath.Join(t.TempDir(), "does-not-exist.json"))
		assert.Error(t, err)
	})

	t.Run("RejectsMalformedJSON", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{ this is not valid json `)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsMissingVisionConfigSection", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"hidden_size": 1280}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsNonSiluHiddenAct", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23, 31],
				"hidden_act": "gelu", "hidden_size": 1280,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsHiddenSizeNotDivisibleByNumHeads", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23, 31],
				"hidden_act": "silu", "hidden_size": 1281,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsHeadDimNotMultipleOfFour", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23, 31],
				"hidden_act": "silu", "hidden_size": 8,
				"intermediate_size": 16, "num_heads": 4,
				"out_hidden_size": 8, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsEmptyFullattBlockIndexes", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [],
				"hidden_act": "silu", "hidden_size": 1280,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})

	t.Run("RejectsDepthNotEvenlyDivisibleByFullattBlockIndexesCount", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23],
				"hidden_act": "silu", "hidden_size": 1280,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err, "32 is not evenly divided by 3 indexes")
	})

	t.Run("RejectsUnevenlySpacedFullattBlockIndexes", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{
			"vision_config": {
				"depth": 32, "fullatt_block_indexes": [7, 15, 23, 30],
				"hidden_act": "silu", "hidden_size": 1280,
				"intermediate_size": 3420, "num_heads": 16,
				"out_hidden_size": 3584, "patch_size": 14, "window_size": 112
			}
		}`)
		_, err := LoadQwen25VLVisionConfigFromHF(dir)
		assert.Error(t, err)
	})
}

func TestReadMRoPESectionsFromHFConfig(t *testing.T) {
	t.Run("valid config returns the first two sections", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"rope_scaling": {"mrope_section": [16, 24, 24]}}`)
		got, err := readMRoPESectionsFromHFConfig(dir)
		require.NoError(t, err)
		assert.Equal(t, [2]int{16, 24}, got)
	})
	t.Run("exactly two sections is accepted", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"rope_scaling": {"mrope_section": [8, 12]}}`)
		got, err := readMRoPESectionsFromHFConfig(dir)
		require.NoError(t, err)
		assert.Equal(t, [2]int{8, 12}, got)
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := readMRoPESectionsFromHFConfig(filepath.Join(t.TempDir(), "nonexistent"))
		assert.Error(t, err)
	})
	t.Run("malformed json", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{ not json `)
		_, err := readMRoPESectionsFromHFConfig(dir)
		assert.Error(t, err)
	})
	t.Run("in the text part, as Qwen 4 has it", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"text_config": {"rope_parameters": {"mrope_section": [24, 20, 20]}}}`)
		got, err := readMRoPESectionsFromHFConfig(dir)
		require.NoError(t, err)
		assert.Equal(t, [2]int{24, 20}, got)
	})
	t.Run("missing rope scaling", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"hidden_size": 1280}`)
		_, err := readMRoPESectionsFromHFConfig(dir)
		assert.Error(t, err)
	})
	t.Run("fewer than two sections", func(t *testing.T) {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"rope_scaling": {"mrope_section": [16]}}`)
		_, err := readMRoPESectionsFromHFConfig(dir)
		assert.Error(t, err)
	})
}
