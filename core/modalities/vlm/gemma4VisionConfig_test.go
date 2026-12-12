package vlm

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

// gemma4ConfigMap returns a synthetic config.json document; variant overrides
// are applied by mutate on the decoded map before it is written.
func gemma4ConfigMap(textHidden, hidden, layers, heads, headDim, inter, patch, softTokens int) map[string]any {
	return map[string]any{
		"model_type":                   "gemma4",
		"vision_soft_tokens_per_image": softTokens,
		"text_config":                  map[string]any{"hidden_size": textHidden},
		"vision_config": map[string]any{
			"model_type":              "gemma4_vision",
			"hidden_size":             hidden,
			"num_hidden_layers":       layers,
			"num_attention_heads":     heads,
			"head_dim":                headDim,
			"intermediate_size":       inter,
			"patch_size":              patch,
			"pooling_kernel_size":     3,
			"position_embedding_size": 10240,
			"default_output_length":   softTokens,
			"rms_norm_eps":            1e-6,
			"rope_parameters":         map[string]any{"rope_theta": 100.0, "rope_type": "default"},
		},
	}
}

func writeGemma4Config(t *testing.T, doc map[string]any) string {
	t.Helper()
	b, err := json.Marshal(doc)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "config.json")
	require.NoError(t, os.WriteFile(path, b, 0o644))
	return path
}

func TestGemma4VisionSpecFromConfigJSON(t *testing.T) {
	visionOf := func(m map[string]any) map[string]any { return m["vision_config"].(map[string]any) }

	t.Run("valid configs", func(t *testing.T) {
		cases := []struct {
			name string
			doc  map[string]any
			want VisionEncoderSpec
		}{
			{
				name: "E4B like",
				doc:  gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 280),
				want: VisionEncoderSpec{HiddenDim: 768, NumLayers: 16, NumHeads: 12, HeadDim: 64, IntermediateSize: 3072, PatchSize: 16,
					PoolingKernelSize: 3, RMSNormEps: 1e-6, RopeTheta: 100, LLMHiddenDim: 2560, PositionEmbeddingSize: 10240, MaxSoftTokens: 280},
			},
			{
				name: "E2B like smaller text width and tower",
				doc:  gemma4ConfigMap(1536, 512, 12, 8, 64, 2048, 14, 140),
				want: VisionEncoderSpec{HiddenDim: 512, NumLayers: 12, NumHeads: 8, HeadDim: 64, IntermediateSize: 2048, PatchSize: 14,
					PoolingKernelSize: 3, RMSNormEps: 1e-6, RopeTheta: 100, LLMHiddenDim: 1536, PositionEmbeddingSize: 10240, MaxSoftTokens: 140},
			},
			{
				name: "soft tokens fall back to default_output_length",
				doc: func() map[string]any {
					d := gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 70)
					delete(d, "vision_soft_tokens_per_image")
					return d
				}(),
				want: VisionEncoderSpec{HiddenDim: 768, NumLayers: 16, NumHeads: 12, HeadDim: 64, IntermediateSize: 3072, PatchSize: 16,
					PoolingKernelSize: 3, RMSNormEps: 1e-6, RopeTheta: 100, LLMHiddenDim: 2560, PositionEmbeddingSize: 10240, MaxSoftTokens: 70},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				spec, err := Gemma4VisionSpecFromConfigJSON(writeGemma4Config(t, tc.doc))
				require.NoError(t, err)
				assert.Equal(t, tc.want, *spec)
			})
		}
	})

	t.Run("invalid configs name the field", func(t *testing.T) {
		cases := []struct {
			name    string
			mutate  func(m map[string]any)
			wantErr string
		}{
			{"wrong model type", func(m map[string]any) { m["model_type"] = "llama" }, "model_type"},
			{"wrong vision model type", func(m map[string]any) { visionOf(m)["model_type"] = "siglip" }, "vision_config.model_type"},
			{"missing text hidden size", func(m map[string]any) { delete(m, "text_config") }, "text_config.hidden_size"},
			{"missing vision hidden size", func(m map[string]any) { delete(visionOf(m), "hidden_size") }, "vision_config.hidden_size"},
			{"zero layers", func(m map[string]any) { visionOf(m)["num_hidden_layers"] = 0 }, "vision_config.num_hidden_layers"},
			{"negative heads", func(m map[string]any) { visionOf(m)["num_attention_heads"] = -1 }, "vision_config.num_attention_heads"},
			{"missing head dim", func(m map[string]any) { delete(visionOf(m), "head_dim") }, "vision_config.head_dim"},
			{"missing intermediate size", func(m map[string]any) { delete(visionOf(m), "intermediate_size") }, "vision_config.intermediate_size"},
			{"missing patch size", func(m map[string]any) { delete(visionOf(m), "patch_size") }, "vision_config.patch_size"},
			{"missing pooling kernel", func(m map[string]any) { delete(visionOf(m), "pooling_kernel_size") }, "vision_config.pooling_kernel_size"},
			{"missing position table size", func(m map[string]any) { delete(visionOf(m), "position_embedding_size") }, "vision_config.position_embedding_size"},
			{"missing soft tokens everywhere", func(m map[string]any) {
				delete(m, "vision_soft_tokens_per_image")
				delete(visionOf(m), "default_output_length")
			}, "default_output_length"},
			{"missing eps", func(m map[string]any) { delete(visionOf(m), "rms_norm_eps") }, "vision_config.rms_norm_eps"},
			{"missing rope theta", func(m map[string]any) { delete(visionOf(m), "rope_parameters") }, "rope_theta"},
			{"heads times head dim differs from hidden size", func(m map[string]any) { visionOf(m)["head_dim"] = 32 }, "head_dim"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				doc := gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 280)
				tc.mutate(doc)
				spec, err := Gemma4VisionSpecFromConfigJSON(writeGemma4Config(t, doc))
				assert.Nil(t, spec)
				require.Error(t, err)
				assert.ErrorContains(t, err, tc.wantErr)
			})
		}
	})

	t.Run("unreadable and malformed files", func(t *testing.T) {
		_, err := Gemma4VisionSpecFromConfigJSON(filepath.Join(t.TempDir(), "missing.json"))
		require.Error(t, err)
		assert.ErrorContains(t, err, "gemma4 config")

		bad := filepath.Join(t.TempDir(), "config.json")
		require.NoError(t, os.WriteFile(bad, []byte("{not json"), 0o644))
		_, err = Gemma4VisionSpecFromConfigJSON(bad)
		require.Error(t, err)
		assert.ErrorContains(t, err, "invalid JSON")
	})

	t.Run("real E4B checkpoint config matches the preset", func(t *testing.T) {
		const realConfig = "../../../.cache/gemma-4-E4B-it/config.json"
		if _, err := os.Stat(realConfig); err != nil {
			t.Skipf("real checkpoint config not available: %v", err)
		}
		spec, err := Gemma4VisionSpecFromConfigJSON(realConfig)
		require.NoError(t, err)
		v := model.PresetGemma4E4B().Vision
		assert.Equal(t, v.VisionDim, spec.HiddenDim)
		assert.Equal(t, v.NumVisionLayers, spec.NumLayers)
		assert.Equal(t, v.NumHeads, spec.NumHeads)
		assert.Equal(t, v.HeadDim, spec.HeadDim)
		assert.Equal(t, v.IntermediateSize, spec.IntermediateSize)
		assert.Equal(t, v.PatchSize, spec.PatchSize)
		assert.Equal(t, v.PoolingKernelSize, spec.PoolingKernelSize)
		assert.Equal(t, v.RopeTheta, spec.RopeTheta)
		assert.Equal(t, v.LLMHiddenDim, spec.LLMHiddenDim)
		assert.Equal(t, v.PositionEmbeddingSize, spec.PositionEmbeddingSize)
		assert.Equal(t, v.MaxSoftTokens, spec.MaxSoftTokens)
	})
}
