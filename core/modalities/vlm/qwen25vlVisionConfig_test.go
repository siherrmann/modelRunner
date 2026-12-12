package vlm

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
)

// OLMOCR_MM_PROJ_PATH is the real downloaded olmOCR-2-7B-1025 mmproj GGUF.
// Tests that need it skip (not fail) when it is not present: this repo's
// models live outside version control.
const OLMOCR_MM_PROJ_PATH = "../../../.cache/mmproj-olmocr-2-7b-1025-f16.gguf"

func openOlmocrMMProj(t *testing.T) *gguf.Reader {
	t.Helper()
	if _, err := os.Stat(OLMOCR_MM_PROJ_PATH); err != nil {
		t.Skipf("olmOCR-2 mmproj not available at %s: %v", OLMOCR_MM_PROJ_PATH, err)
	}
	return openGGUFReader(t, OLMOCR_MM_PROJ_PATH)
}

func openOlmocrMMProjMapped(t *testing.T) (*mmproj.File, *Qwen25VLVisionConfig, *mmproj.Provider) {
	t.Helper()
	if _, err := os.Stat(OLMOCR_MM_PROJ_PATH); err != nil {
		t.Skipf("olmOCR-2 mmproj not available at %s: %v", OLMOCR_MM_PROJ_PATH, err)
	}
	f, cfg, p, err := OpenQwen25VLMMProj(OLMOCR_MM_PROJ_PATH)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f, cfg, p
}

func TestLoadQwen25VLVisionConfig(t *testing.T) {
	t.Run("nil reader", func(t *testing.T) {
		cfg, err := LoadQwen25VLVisionConfig(nil)
		assert.Nil(t, cfg)
		assert.ErrorContains(t, err, "nil reader")
	})
	t.Run("synthetic mmproj", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, nil)
		cfg, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.NoError(t, err)
		want := tinyQwenCfg()
		assert.Equal(t, want.EmbeddingDim, cfg.EmbeddingDim)
		assert.Equal(t, want.Depth, cfg.Depth)
		assert.Equal(t, want.NumHeads, cfg.NumHeads)
		assert.Equal(t, want.InterDim, cfg.InterDim)
		assert.Equal(t, want.PatchSize, cfg.PatchSize)
		assert.Equal(t, want.OutHiddenDim, cfg.OutHiddenDim)
		assert.Equal(t, want.WAPattern, cfg.WAPattern)
		assert.InDelta(t, 1e-6, cfg.NormEps, 1e-12)
		assert.Equal(t, DEFAULT_QWEN_25_VL_WINDOW_SIZE, cfg.WindowSize)
	})
	t.Run("missing epsilon defaults to 1e-6", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) {
			delete(m, "clip.vision.attention.layer_norm_epsilon")
		})
		cfg, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.NoError(t, err)
		assert.InDelta(t, 1e-6, cfg.NormEps, 1e-12)
	})
	t.Run("wrong architecture", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["general.architecture"] = "llama" })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "general.architecture=clip")
	})
	t.Run("wrong projector type", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.projector_type"] = "idefics3" })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "qwen2.5vl_merger")
	})
	t.Run("requires silu", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.use_silu"] = false })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "use_silu")
	})
	t.Run("missing required metadata", func(t *testing.T) {
		for _, key := range []string{"embedding_length", "block_count", "attention.head_count", "feed_forward_length", "patch_size", "projection_dim", "n_wa_pattern"} {
			key := key
			t.Run(key, func(t *testing.T) {
				path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { delete(m, "clip.vision."+key) })
				_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
				require.Error(t, err)
				assert.ErrorContains(t, err, key)
			})
		}
	})
	t.Run("embedding not divisible by heads", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.vision.embedding_length"] = uint32(15) })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "not divisible by head_count")
	})
	t.Run("zero heads", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.vision.attention.head_count"] = uint32(0) })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		assert.Error(t, err)
	})
	t.Run("head dim must be a multiple of four", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.vision.embedding_length"] = uint32(18) })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "multiple of 4")
	})
	t.Run("depth must divide by the window pattern", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.vision.n_wa_pattern"] = uint32(3) })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		require.Error(t, err)
		assert.ErrorContains(t, err, "n_wa_pattern")
	})
	t.Run("zero window pattern", func(t *testing.T) {
		path, _ := syntheticQwenMMProj(t, 2, func(m map[string]any) { m["clip.vision.n_wa_pattern"] = uint32(0) })
		_, err := LoadQwen25VLVisionConfig(openGGUFReader(t, path))
		assert.Error(t, err)
	})
	t.Run("real olmOCR-2 mmproj", func(t *testing.T) {
		cfg, err := LoadQwen25VLVisionConfig(openOlmocrMMProj(t))
		require.NoError(t, err)
		assert.Equal(t, 1280, cfg.EmbeddingDim)
		assert.Equal(t, 32, cfg.Depth)
		assert.Equal(t, 16, cfg.NumHeads)
		assert.Equal(t, 3420, cfg.InterDim)
		assert.Equal(t, 14, cfg.PatchSize)
		assert.Equal(t, 3584, cfg.OutHiddenDim)
		assert.Equal(t, 8, cfg.WAPattern)
		assert.InDelta(t, 1e-6, cfg.NormEps, 1e-7)
		assert.Equal(t, 112, cfg.WindowSize)
		assert.Equal(t, 80, cfg.HeadDim())

		full := cfg.FullAttentionLayers()
		require.Len(t, full, 32)
		for i, want := range map[int]bool{7: true, 15: true, 23: true, 31: true} {
			assert.Equal(t, want, full[i], "layer %d", i)
		}
	})
}

func TestQwen25VLVisionConfig_HeadDim(t *testing.T) {
	assert.Equal(t, 80, (&Qwen25VLVisionConfig{EmbeddingDim: 1280, NumHeads: 16}).HeadDim())
	assert.Equal(t, 0, (&Qwen25VLVisionConfig{EmbeddingDim: 1280}).HeadDim(), "zero heads must not divide by zero")
}

func TestQwen25VLVisionConfig_FullAttentionLayers(t *testing.T) {
	t.Run("real config pattern", func(t *testing.T) {
		got := (&Qwen25VLVisionConfig{Depth: 32, WAPattern: 8}).FullAttentionLayers()
		require.Len(t, got, 32)
		want := map[int]bool{7: true, 15: true, 23: true, 31: true}
		for i, isFull := range got {
			assert.Equal(t, want[i], isFull, "layer %d", i)
		}
	})
	t.Run("every layer full when the pattern is one", func(t *testing.T) {
		for _, v := range (&Qwen25VLVisionConfig{Depth: 3, WAPattern: 1}).FullAttentionLayers() {
			assert.True(t, v)
		}
	})
	t.Run("zero depth", func(t *testing.T) {
		assert.Empty(t, (&Qwen25VLVisionConfig{WAPattern: 4}).FullAttentionLayers())
	})
}
