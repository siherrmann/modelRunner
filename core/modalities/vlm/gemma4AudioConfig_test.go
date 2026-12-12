package vlm

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gemma4AudioConfigDoc returns a synthetic config.json with the E4B audio_config block.
func gemma4AudioConfigDoc() map[string]any {
	doc := gemma4ConfigMap(2560, 768, 16, 12, 64, 3072, 16, 280)
	doc["audio_config"] = map[string]any{
		"model_type":                "gemma4_audio",
		"hidden_size":               1024,
		"num_hidden_layers":         12,
		"num_attention_heads":       8,
		"output_proj_dims":          1536,
		"conv_kernel_size":          5,
		"attention_chunk_size":      12,
		"attention_context_left":    13,
		"attention_context_right":   0,
		"attention_logit_cap":       50.0,
		"residual_weight":           0.5,
		"gradient_clipping":         1e10,
		"rms_norm_eps":              1e-6,
		"subsampling_conv_channels": []int{128, 32},
		"use_clipped_linears":       true,
	}
	return doc
}

func TestGemma4AudioSpecFromConfigJSON(t *testing.T) {
	audioOf := func(m map[string]any) map[string]any { return m["audio_config"].(map[string]any) }

	t.Run("E4B like config", func(t *testing.T) {
		spec, err := Gemma4AudioSpecFromConfigJSON(writeGemma4Config(t, gemma4AudioConfigDoc()))
		require.NoError(t, err)
		assert.Equal(t, 1024, spec.HiddenDim)
		assert.Equal(t, 12, spec.NumLayers)
		assert.Equal(t, 8, spec.NumHeads)
		assert.Equal(t, 128, spec.HeadDim)
		assert.Equal(t, 4096, spec.IntermediateSize, "FFN is 4x the conformer width")
		assert.Equal(t, Gemma4AudioMelBins, spec.NumMelBins)
		assert.Equal(t, 5, spec.ConvKernelSize)
		assert.Equal(t, 1536, spec.OutputDim)
		assert.Equal(t, 2560, spec.LLMHiddenDim, "text_config.hidden_size")
		assert.InDelta(t, 1e-6, spec.RMSNormEps, 1e-12)
		assert.Equal(t, [2]int{128, 32}, spec.ConvChannels)
		assert.Equal(t, 12, spec.ChunkSize)
		assert.Equal(t, 13, spec.ContextLeft)
		assert.Equal(t, 0, spec.ContextRight)
		assert.Equal(t, float32(50), spec.LogitCap)
		assert.Equal(t, float32(0.5), spec.ResidualWeight)
		assert.Equal(t, float32(1e10), spec.GradClip)
		assert.True(t, spec.UseClippedLinears)
	})

	t.Run("a smaller tower is described by its own config", func(t *testing.T) {
		doc := gemma4AudioConfigDoc()
		a := audioOf(doc)
		a["hidden_size"], a["num_hidden_layers"], a["num_attention_heads"] = 512, 6, 4
		a["use_clipped_linears"] = false
		spec, err := Gemma4AudioSpecFromConfigJSON(writeGemma4Config(t, doc))
		require.NoError(t, err)
		assert.Equal(t, 512, spec.HiddenDim)
		assert.Equal(t, 128, spec.HeadDim)
		assert.Equal(t, 2048, spec.IntermediateSize)
		assert.Equal(t, 6, spec.NumLayers)
		assert.False(t, spec.UseClippedLinears)
	})

	t.Run("matches the mmproj spec on the shared fields", func(t *testing.T) {
		const realConfig = "../../../.cache/gemma-4-E4B-it/config.json"
		if _, err := os.Stat(realConfig); err != nil {
			t.Skipf("real checkpoint config not available: %v", err)
		}
		fromJSON, err := Gemma4AudioSpecFromConfigJSON(realConfig)
		require.NoError(t, err)
		fromMMProj, err := Gemma4AudioSpecFromMMProj(requireGemma4MMProj(t))
		require.NoError(t, err)
		assert.Equal(t, *fromJSON, *fromMMProj, "the two readers must describe the same tower")
	})

	t.Run("errors", func(t *testing.T) {
		cases := []struct {
			name    string
			mutate  func(doc map[string]any)
			wantErr string
		}{
			{"wrong model type", func(d map[string]any) { d["model_type"] = "gemma3" }, "expected \"gemma4\""},
			{"no audio block", func(d map[string]any) { delete(d, "audio_config") }, "no audio tower"},
			{"wrong audio model type", func(d map[string]any) { audioOf(d)["model_type"] = "whisper" }, "gemma4_audio"},
			{"missing text width", func(d map[string]any) { d["text_config"] = map[string]any{} }, "text_config.hidden_size"},
			{"missing hidden size", func(d map[string]any) { delete(audioOf(d), "hidden_size") }, "audio_config.hidden_size"},
			{"missing layers", func(d map[string]any) { audioOf(d)["num_hidden_layers"] = 0 }, "num_hidden_layers"},
			{"missing heads", func(d map[string]any) { delete(audioOf(d), "num_attention_heads") }, "num_attention_heads"},
			{"missing output dims", func(d map[string]any) { delete(audioOf(d), "output_proj_dims") }, "output_proj_dims"},
			{"missing conv kernel", func(d map[string]any) { delete(audioOf(d), "conv_kernel_size") }, "conv_kernel_size"},
			{"missing chunk", func(d map[string]any) { delete(audioOf(d), "attention_chunk_size") }, "attention_chunk_size"},
			{"missing left context", func(d map[string]any) { delete(audioOf(d), "attention_context_left") }, "attention_context_left"},
			{"negative right context", func(d map[string]any) { audioOf(d)["attention_context_right"] = -1 }, "attention_context_right"},
			{"one conv channel", func(d map[string]any) { audioOf(d)["subsampling_conv_channels"] = []int{128} }, "subsampling_conv_channels"},
			{"zero conv channel", func(d map[string]any) { audioOf(d)["subsampling_conv_channels"] = []int{128, 0} }, "subsampling_conv_channels"},
			{"missing eps", func(d map[string]any) { delete(audioOf(d), "rms_norm_eps") }, "rms_norm_eps"},
			{"missing logit cap", func(d map[string]any) { delete(audioOf(d), "attention_logit_cap") }, "attention_logit_cap"},
			{"missing residual weight", func(d map[string]any) { delete(audioOf(d), "residual_weight") }, "residual_weight"},
			{"missing gradient clipping", func(d map[string]any) { delete(audioOf(d), "gradient_clipping") }, "gradient_clipping"},
			{"heads do not divide the width", func(d map[string]any) { audioOf(d)["num_attention_heads"] = 7 }, "not divisible"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				doc := gemma4AudioConfigDoc()
				tc.mutate(doc)
				spec, err := Gemma4AudioSpecFromConfigJSON(writeGemma4Config(t, doc))
				assert.Nil(t, spec)
				assert.ErrorContains(t, err, tc.wantErr)
			})
		}
	})

	t.Run("unreadable and malformed files", func(t *testing.T) {
		_, err := Gemma4AudioSpecFromConfigJSON(t.TempDir() + "/missing.json")
		assert.Error(t, err)
		bad := t.TempDir() + "/config.json"
		require.NoError(t, os.WriteFile(bad, []byte("{not json"), 0o644))
		_, err = Gemma4AudioSpecFromConfigJSON(bad)
		assert.ErrorContains(t, err, "invalid JSON")
	})
}
