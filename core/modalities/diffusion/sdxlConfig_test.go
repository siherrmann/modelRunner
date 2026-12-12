package diffusion

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// sdxlConfigFiles are the config files of the SDXL base 1.0 diffusers folder.
func sdxlConfigFiles() map[string]string {
	return map[string]string{
		"model_index.json": `{"_class_name": "StableDiffusionXLPipeline", "force_zeros_for_empty_prompt": true}`,
		"unet/config.json": `{"addition_embed_type": "text_time", "addition_time_embed_dim": 256, "cross_attention_dim": 2048,
			"projection_class_embeddings_input_dim": 2816, "block_out_channels": [320, 640, 1280], "layers_per_block": 2,
			"transformer_layers_per_block": [1, 2, 10], "attention_head_dim": [5, 10, 20], "in_channels": 4, "use_linear_projection": true}`,
		"text_encoder/config.json": `{"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
			"hidden_act": "quick_gelu", "max_position_embeddings": 77}`,
		"text_encoder_2/config.json": `{"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 20, "intermediate_size": 5120,
			"hidden_act": "gelu", "projection_dim": 1280, "max_position_embeddings": 77}`,
		"vae/config.json":                 `{"scaling_factor": 0.13025, "latent_channels": 4, "block_out_channels": [128, 256, 512, 512]}`,
		"scheduler/scheduler_config.json": `{"beta_schedule": "scaled_linear", "beta_start": 0.00085, "beta_end": 0.012, "num_train_timesteps": 1000, "prediction_type": "epsilon"}`,
	}
}

// writeSDXLFolder writes the config files, applying edit to the file contents first.
func writeSDXLFolder(t *testing.T, edit func(files map[string]string)) string {
	t.Helper()
	files := sdxlConfigFiles()
	if edit != nil {
		edit(files)
	}
	dir := t.TempDir()
	for name, content := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
		require.NoError(t, os.WriteFile(p, []byte(content), 0o644))
	}
	return dir
}

func TestDefaultSDXLConfig(t *testing.T) {
	cfg := DefaultSDXLConfig()
	assert.Equal(t, UNetConfig{HeadDim: 64, ContextDim: 2048, AddEmbedIn: 2816}, cfg.UNet)
	assert.Equal(t, 768, cfg.CLIP1.Hidden)
	assert.Equal(t, 12, cfg.CLIP1.Layers)
	assert.False(t, cfg.CLIP1.ExactGELU)
	assert.True(t, cfg.CLIP1.Penultimate)
	assert.Equal(t, 1280, cfg.CLIP2.Hidden)
	assert.Equal(t, 32, cfg.CLIP2.Layers)
	assert.Equal(t, 20, cfg.CLIP2.Heads)
	assert.True(t, cfg.CLIP2.ExactGELU)
	assert.Equal(t, 1280, cfg.CLIP2.ProjDim)
	assert.Equal(t, cfg.UNet.ContextDim, cfg.CLIP1.Hidden+cfg.CLIP2.Hidden)
	assert.Equal(t, 1280+6*cfg.AddTimeEmbedDim, cfg.UNet.AddEmbedIn)
	assert.Equal(t, float32(0.13025), cfg.VAEScale)
	assert.Equal(t, 0, cfg.CLIP2PadToken)
	assert.True(t, cfg.ForceZerosForEmptyPrompt)
}

func TestLoadSDXLConfig(t *testing.T) {
	t.Run("the SDXL base folder yields the default configuration", func(t *testing.T) {
		cfg, err := LoadSDXLConfig(writeSDXLFolder(t, nil))
		require.NoError(t, err)
		want := DefaultSDXLConfig()
		want.TransformerDepth = []int{1, 2, 10}
		assert.Equal(t, want, cfg)
	})

	t.Run("the force_zeros flag of the pipeline is honoured", func(t *testing.T) {
		cfg, err := LoadSDXLConfig(writeSDXLFolder(t, func(f map[string]string) {
			f["model_index.json"] = `{"_class_name": "StableDiffusionXLPipeline", "force_zeros_for_empty_prompt": false}`
		}))
		require.NoError(t, err)
		assert.False(t, cfg.ForceZerosForEmptyPrompt)
	})

	errCases := []struct {
		name string
		edit func(f map[string]string)
		want string
	}{
		{"missing model_index.json", func(f map[string]string) { delete(f, "model_index.json") }, "model_index.json"},
		{"another pipeline class", func(f map[string]string) { f["model_index.json"] = `{"_class_name": "StableDiffusionPipeline"}` }, "StableDiffusionXLPipeline"},
		{"unparsable json", func(f map[string]string) { f["unet/config.json"] = `{` }, "config.json"},
		{"no text_time addition", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], "text_time", "text", 1)
		}, "addition_embed_type"},
		{"other block widths", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], "[320, 640, 1280]", "[128, 256, 512]", 1)
		}, "block_out_channels"},
		{"other layer count", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], `"layers_per_block": 2`, `"layers_per_block": 3`, 1)
		}, "layers_per_block"},
		{"other input channels", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], `"in_channels": 4`, `"in_channels": 9`, 1)
		}, "in_channels"},
		{"no cross attention width", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], `"cross_attention_dim": 2048`, `"cross_attention_dim": 0`, 1)
		}, "cross_attention_dim"},
		{"no projection input width", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], `"projection_class_embeddings_input_dim": 2816`, `"projection_class_embeddings_input_dim": 0`, 1)
		}, "projection_class_embeddings_input_dim"},
		{"projection width that is not pooled plus six time ids", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], "2816", "2560", 1)
		}, "pooled 1280"},
		{"uneven head widths", func(f map[string]string) {
			f["unet/config.json"] = strings.Replace(f["unet/config.json"], "[5, 10, 20]", "[5, 10, 10]", 1)
		}, "head width"},
		{"text encoder with an unknown activation", func(f map[string]string) {
			f["text_encoder/config.json"] = strings.Replace(f["text_encoder/config.json"], "quick_gelu", "relu", 1)
		}, "hidden_act"},
		{"text encoder with a different context length", func(f map[string]string) {
			f["text_encoder/config.json"] = strings.Replace(f["text_encoder/config.json"], "77", "256", 1)
		}, "max_position_embeddings"},
		{"text encoder with an invalid shape", func(f map[string]string) {
			f["text_encoder/config.json"] = strings.Replace(f["text_encoder/config.json"], `"num_attention_heads": 12`, `"num_attention_heads": 5`, 1)
		}, "invalid transformer shape"},
		{"second text encoder without a projection", func(f map[string]string) {
			f["text_encoder_2/config.json"] = strings.Replace(f["text_encoder_2/config.json"], `"projection_dim": 1280,`, "", 1)
		}, "projection_dim"},
		{"text widths that do not add up to the context width", func(f map[string]string) {
			f["text_encoder/config.json"] = strings.Replace(f["text_encoder/config.json"], `"hidden_size": 768`, `"hidden_size": 504`, 1)
		}, "do not add up"},
		{"missing vae config", func(f map[string]string) { delete(f, "vae/config.json") }, "vae"},
		{"other vae layout", func(f map[string]string) {
			f["vae/config.json"] = strings.Replace(f["vae/config.json"], "[128, 256, 512, 512]", "[64, 128]", 1)
		}, "vae"},
		{"invalid vae scaling factor", func(f map[string]string) {
			f["vae/config.json"] = strings.Replace(f["vae/config.json"], "0.13025", "0", 1)
		}, "scaling_factor"},
		{"a scheduler that is not scaled linear", func(f map[string]string) {
			f["scheduler/scheduler_config.json"] = strings.Replace(f["scheduler/scheduler_config.json"], "scaled_linear", "linear", 1)
		}, "beta_schedule"},
		{"a scheduler that predicts v", func(f map[string]string) {
			f["scheduler/scheduler_config.json"] = strings.Replace(f["scheduler/scheduler_config.json"], "epsilon", "v_prediction", 1)
		}, "prediction_type"},
		{"missing scheduler config", func(f map[string]string) { delete(f, "scheduler/scheduler_config.json") }, "scheduler"},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadSDXLConfig(writeSDXLFolder(t, tc.edit))
			require.Error(t, err)
			assert.ErrorContains(t, err, tc.want)
		})
	}

	t.Run("a number of training steps of 0 falls back to 1000", func(t *testing.T) {
		cfg, err := LoadSDXLConfig(writeSDXLFolder(t, func(f map[string]string) {
			f["scheduler/scheduler_config.json"] = strings.Replace(f["scheduler/scheduler_config.json"], `"num_train_timesteps": 1000`, `"num_train_timesteps": 0`, 1)
		}))
		require.NoError(t, err)
		assert.Equal(t, 1000, cfg.NumTrainSteps)
	})
}

func Test_readJSONFile(t *testing.T) {
	dir := t.TempDir()
	t.Run("parses a file", func(t *testing.T) {
		p := filepath.Join(dir, "a.json")
		require.NoError(t, os.WriteFile(p, []byte(`{"scaling_factor": 0.5}`), 0o644))
		var v sdxlVAEJSON
		require.NoError(t, readJSONFile(p, &v))
		assert.Equal(t, 0.5, v.Scaling)
	})
	t.Run("a missing file", func(t *testing.T) {
		var v sdxlVAEJSON
		assert.Error(t, readJSONFile(filepath.Join(dir, "none.json"), &v))
	})
	t.Run("invalid json names the file", func(t *testing.T) {
		p := filepath.Join(dir, "bad.json")
		require.NoError(t, os.WriteFile(p, []byte("{"), 0o644))
		var v sdxlVAEJSON
		assert.ErrorContains(t, readJSONFile(p, &v), "bad.json")
	})
}

func Test_findSDXLWeights(t *testing.T) {
	t.Run("the fp16 file is preferred", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "unet"), 0o755))
		for _, n := range []string{"diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"} {
			require.NoError(t, os.WriteFile(filepath.Join(dir, "unet", n), nil, 0o644))
		}
		got, err := findSDXLWeights(dir, "unet")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "unet", "diffusion_pytorch_model.fp16.safetensors"), got)
	})
	t.Run("the fp32 file is the fallback", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "text_encoder"), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoder", "model.safetensors"), nil, 0o644))
		got, err := findSDXLWeights(dir, "text_encoder")
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "text_encoder", "model.safetensors"), got)
	})
	t.Run("a pickle checkpoint is not accepted and the error says so", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "vae"), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "diffusion_pytorch_model.bin"), nil, 0o644))
		_, err := findSDXLWeights(dir, "vae")
		assert.ErrorContains(t, err, "pickle")
	})
	t.Run("an unknown component", func(t *testing.T) {
		_, err := findSDXLWeights(t.TempDir(), "controlnet")
		assert.ErrorContains(t, err, "unknown component")
	})
}
