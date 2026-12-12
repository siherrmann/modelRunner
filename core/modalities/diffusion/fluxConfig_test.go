package diffusion

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultFluxConfig(t *testing.T) {
	c := DefaultFluxConfig()
	assert.Equal(t, 24, c.Spec.Heads)
	assert.Equal(t, 128, c.Spec.HeadDim)
	assert.Equal(t, 3072, c.Spec.Dim())
	assert.Equal(t, 4*3072, c.Spec.MLPHidden)
	assert.Equal(t, 64, c.Spec.InChannels)
	assert.Equal(t, 4096, c.Spec.JointDim)
	assert.Equal(t, 768, c.Spec.PooledDim)
	assert.Equal(t, 256, c.Spec.TimeDim)
	assert.Equal(t, 19, c.DoubleLayers)
	assert.Equal(t, 38, c.SingleLayers)
	assert.Equal(t, []int{16, 56, 56}, c.AxesDims)
	assert.Equal(t, 128, c.AxesDims[0]+c.AxesDims[1]+c.AxesDims[2]-0, "the axes add up to the head width")
	assert.Equal(t, 10000.0, c.RopeTheta)
	assert.InDelta(t, 0.3611, float64(c.VAEScale), 1e-6)
	assert.InDelta(t, 0.1159, float64(c.VAEShift), 1e-6)
	assert.Equal(t, 16, c.LatentChannels)
	assert.Equal(t, 4*c.LatentChannels, c.Spec.InChannels, "2x2 patches of the latent channels")
	assert.Equal(t, 256, c.TextLen)
	assert.Equal(t, 4, c.Steps)
	assert.NoError(t, c.Spec.Validate())
}

func TestLoadFluxConfig(t *testing.T) {
	t.Run("the schnell configuration files give the default configuration", func(t *testing.T) {
		got, err := LoadFluxConfig(writeFluxConfigFolder(t, nil))
		require.NoError(t, err)
		assert.Equal(t, DefaultFluxConfig(), got)
	})

	t.Run("the scheduler configuration is read, including dynamic shifting", func(t *testing.T) {
		dir := writeFluxConfigFolder(t, map[string]string{"scheduler/scheduler_config.json": `{"_class_name": "FlowMatchEulerDiscreteScheduler",
			"base_image_seq_len": 128, "max_image_seq_len": 8192, "base_shift": 0.25, "max_shift": 2, "shift": 3,
			"num_train_timesteps": 500, "use_dynamic_shifting": true}`})
		got, err := LoadFluxConfig(dir)
		require.NoError(t, err)
		assert.Equal(t, FluxSchedulerConfig{NumTrainTimesteps: 500, Shift: 3, UseDynamicShifting: true, BaseSeqLen: 128, MaxSeqLen: 8192, BaseShift: 0.25, MaxShift: 2}, got.Scheduler)
	})

	t.Run("the rotary axes and theta can be set by the transformer config", func(t *testing.T) {
		dir := writeFluxConfigFolder(t, map[string]string{"transformer/config.json": `{"_class_name": "FluxTransformer2DModel",
			"attention_head_dim": 64, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 8, "num_layers": 2,
			"num_single_layers": 3, "pooled_projection_dim": 768, "axes_dims_rope": [8, 28, 28], "rope_theta": 500}`})
		got, err := LoadFluxConfig(dir)
		require.NoError(t, err)
		assert.Equal(t, []int{8, 28, 28}, got.AxesDims)
		assert.Equal(t, 500.0, got.RopeTheta)
		assert.Equal(t, 2, got.DoubleLayers)
		assert.Equal(t, 3, got.SingleLayers)
		assert.Equal(t, 8*64, got.Spec.Dim())
		assert.Equal(t, 4*8*64, got.Spec.MLPHidden)
	})

	for _, tc := range []struct {
		name  string
		files map[string]string
		want  string
	}{
		{"a missing file", map[string]string{"vae/config.json": ""}, "vae"},
		{"not a flux pipeline", map[string]string{"model_index.json": `{"_class_name": "StableDiffusionXLPipeline"}`}, "only FluxPipeline"},
		{"not a flux transformer", map[string]string{"transformer/config.json": `{"_class_name": "UNet2DConditionModel"}`}, "only FluxTransformer2DModel"},
		{"a guidance-distilled dev style model", map[string]string{"transformer/config.json": `{"_class_name": "FluxTransformer2DModel", "guidance_embeds": true,
			"attention_head_dim": 128, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24, "num_layers": 19, "pooled_projection_dim": 768}`}, "guidance_embeds"},
		{"another patch size", map[string]string{"transformer/config.json": `{"_class_name": "FluxTransformer2DModel", "patch_size": 2,
			"attention_head_dim": 128, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24, "num_layers": 19, "pooled_projection_dim": 768}`}, "patch_size"},
		{"an empty transformer", map[string]string{"transformer/config.json": `{"_class_name": "FluxTransformer2DModel"}`}, "invalid shape"},
		{"rotary axes that do not add up", map[string]string{"transformer/config.json": `{"_class_name": "FluxTransformer2DModel", "axes_dims_rope": [16, 56, 40],
			"attention_head_dim": 128, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24, "num_layers": 19, "pooled_projection_dim": 768}`}, "rotary axes"},
		{"another scheduler", map[string]string{"scheduler/scheduler_config.json": `{"_class_name": "EulerDiscreteScheduler"}`}, "FlowMatchEulerDiscreteScheduler"},
		{"a vae whose latents do not match the transformer", map[string]string{"vae/config.json": `{"block_out_channels": [128, 256, 512, 512], "latent_channels": 4, "scaling_factor": 0.18215}`}, "latent_channels"},
		{"another vae block layout", map[string]string{"vae/config.json": `{"block_out_channels": [64, 128], "latent_channels": 16, "scaling_factor": 0.3611}`}, "block_out_channels"},
		{"a vae with quant convolutions", map[string]string{"vae/config.json": `{"block_out_channels": [128, 256, 512, 512], "latent_channels": 16, "scaling_factor": 0.3611, "use_quant_conv": true}`}, "quant_conv"},
		{"a vae without mid attention", map[string]string{"vae/config.json": `{"block_out_channels": [128, 256, 512, 512], "latent_channels": 16, "scaling_factor": 0.3611, "mid_block_add_attention": false}`}, "mid-block attention"},
		{"a vae without a scaling factor", map[string]string{"vae/config.json": `{"block_out_channels": [128, 256, 512, 512], "latent_channels": 16}`}, "scaling_factor"},
		{"a text encoder of the wrong width", map[string]string{"text_encoder/config.json": `{"hidden_size": 1024, "num_hidden_layers": 12, "num_attention_heads": 16, "intermediate_size": 4096}`}, "pooled_projection_dim"},
		{"a text encoder with an invalid shape", map[string]string{"text_encoder/config.json": `{"hidden_size": 768, "num_hidden_layers": 0, "num_attention_heads": 12, "intermediate_size": 3072}`}, "invalid transformer shape"},
		{"a text encoder with another context length", map[string]string{"text_encoder/config.json": `{"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "max_position_embeddings": 128}`}, "max_position_embeddings"},
		{"a text encoder with another activation", map[string]string{"text_encoder/config.json": `{"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "hidden_act": "relu"}`}, "hidden_act"},
	} {
		t.Run(tc.name+" is an error", func(t *testing.T) {
			_, err := LoadFluxConfig(writeFluxConfigFolder(t, tc.files))
			require.Error(t, err)
			assert.ErrorContains(t, err, tc.want)
		})
	}

	t.Run("the exact GELU of an OpenCLIP-style text encoder is selected by hidden_act gelu", func(t *testing.T) {
		got, err := LoadFluxConfig(writeFluxConfigFolder(t, map[string]string{"text_encoder/config.json": `{"hidden_size": 768,
			"num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "hidden_act": "gelu"}`}))
		require.NoError(t, err)
		assert.True(t, got.CLIP.ExactGELU)
	})
}
