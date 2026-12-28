package vlm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

const (
	qwen3VLTestConfig = `{"image_token_id": 1, "video_token_id": 9, "vision_start_token_id": 2,
		"text_config": {"rope_parameters": {"mrope_section": [3, 3, 2]}},
		"vision_config": {"depth": 2, "deepstack_visual_indexes": [], "hidden_act": "gelu_pytorch_tanh", "hidden_size": 16, "intermediate_size": 24,
			"num_heads": 2, "num_position_embeddings": 25, "out_hidden_size": 64}}`
	qwen3VLTestPreprocessor = `{"size": {"longest_edge": 256, "shortest_edge": 16}, "patch_size": 2, "temporal_patch_size": 2, "merge_size": 2,
		"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}`
)

func writeQwen3VLConfig(t *testing.T, dir, config, preprocessor string) string {
	t.Helper()
	writeConfigJSON(t, dir, config)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "preprocessor_config.json"), []byte(preprocessor), 0o644))
	return dir
}

func TestQwen3VLVisionConfig_HeadDim(t *testing.T) {
	t.Run("width over heads", func(t *testing.T) { assert.Equal(t, 8, tinyQwen3VL.HeadDim()) })
}

func TestLoadQwen3VLCheckpoint(t *testing.T) {
	t.Run("reads both files", func(t *testing.T) {
		c, err := LoadQwen3VLCheckpoint(writeQwen3VLConfig(t, t.TempDir(), qwen3VLTestConfig, qwen3VLTestPreprocessor))
		require.NoError(t, err)
		half := []float32{0.5, 0.5, 0.5}
		assert.Equal(t, &Qwen3VLCheckpoint{
			Vision:        Qwen3VLVisionConfig{EmbeddingDim: 16, Depth: 2, NumHeads: 2, InterDim: 24, PositionGrid: 5, Merge: 2, OutHiddenDim: 64},
			Preprocess:    mediaimage.Qwen2VLPreprocessConfig{PatchSize: 2, TemporalPatchSize: 2, MergeSize: 2, MinPixels: 16, MaxPixels: 256, ImageMean: half, ImageStd: half},
			Positions:     MRoPEConfig{SpatialMergeSize: 2, ImageTokenID: 1, VideoTokenID: 9, VisionStartTokenID: 2},
			MRoPESections: [2]int{3, 3},
		}, c)
	})
	for name, change := range map[string][2]string{
		"no tower":                     {`"vision_config"`, `"other"`},
		"heads do not divide":          {`"num_heads": 2`, `"num_heads": 3`},
		"position table not square":    {`"num_position_embeddings": 25`, `"num_position_embeddings": 24`},
		"another activation":           {"gelu_pytorch_tanh", "silu"},
		"deepstack":                    {`"deepstack_visual_indexes": []`, `"deepstack_visual_indexes": [1]`},
		"no split of the frequencies":  {"mrope_section", "x"},
		"not json":                     {`{"image_token_id"`, `"image_token_id"`},
		"preprocessor without a patch": {`"patch_size": 2, "temporal`, `"temporal`},
		"preprocessor without a mean":  {"image_mean", "x"},
	} {
		t.Run(name, func(t *testing.T) {
			config, pre := strings.Replace(qwen3VLTestConfig, change[0], change[1], 1), strings.Replace(qwen3VLTestPreprocessor, change[0], change[1], 1)
			require.True(t, config != qwen3VLTestConfig || pre != qwen3VLTestPreprocessor)
			_, err := LoadQwen3VLCheckpoint(writeQwen3VLConfig(t, t.TempDir(), config, pre))
			assert.ErrorContains(t, err, "qwen3vl")
		})
	}
	t.Run("missing files", func(t *testing.T) {
		_, err := LoadQwen3VLCheckpoint(t.TempDir())
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}
