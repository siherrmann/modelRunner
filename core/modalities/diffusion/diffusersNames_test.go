package diffusion

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

func Test_diffusersUNetToLDM(t *testing.T) {
	cases := []struct {
		name string
		path string
		want []string
	}{
		{"conv_in", "conv_in", []string{"input_blocks.0.0"}},
		{"conv_out", "conv_out", []string{"out.2"}},
		{"conv_norm_out", "conv_norm_out", []string{"out.0"}},
		{"time embedding 1", "time_embedding.linear_1", []string{"time_embed.0"}},
		{"time embedding 2", "time_embedding.linear_2", []string{"time_embed.2"}},
		{"first down resnet conv1", "down_blocks.0.resnets.0.conv1", []string{"input_blocks.1.0.in_layers.2"}},
		{"second down block, second resnet, time proj", "down_blocks.1.resnets.1.time_emb_proj", []string{"input_blocks.5.0.emb_layers.1"}},
		{"down resnet shortcut", "down_blocks.1.resnets.0.conv_shortcut", []string{"input_blocks.4.0.skip_connection"}},
		{"down resnet norms", "down_blocks.2.resnets.0.norm1", []string{"input_blocks.7.0.in_layers.0"}},
		{"down attention keeps its inner name", "down_blocks.0.attentions.1.transformer_blocks.0.attn2.to_k", []string{"input_blocks.2.1.transformer_blocks.0.attn2.to_k"}},
		{"down attention proj_in", "down_blocks.2.attentions.1.proj_in", []string{"input_blocks.8.1.proj_in"}},
		{"downsampler", "down_blocks.1.downsamplers.0.conv", []string{"input_blocks.6.0.op"}},
		{"mid resnets", "mid_block.resnets.1.conv2", []string{"middle_block.2.out_layers.3"}},
		{"mid first resnet", "mid_block.resnets.0.norm2", []string{"middle_block.0.out_layers.0"}},
		{"mid attention", "mid_block.attentions.0.transformer_blocks.0.ff.net.2", []string{"middle_block.1.transformer_blocks.0.ff.net.2"}},
		{"up resnet", "up_blocks.1.resnets.2.conv1", []string{"output_blocks.5.0.in_layers.2"}},
		{"up attention", "up_blocks.3.attentions.2.proj_out", []string{"output_blocks.11.1.proj_out"}},
		{"upsampler offers both layouts", "up_blocks.0.upsamplers.0.conv", []string{"output_blocks.2.2.conv", "output_blocks.2.1.conv"}},
		{"not a unet module", "text_model.encoder.layers.0", nil},
		{"unknown path", "something.else", nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, diffusersUNetToLDM(tc.path))
		})
	}
}

func Test_kohyaModulePath(t *testing.T) {
	cases := map[string]string{
		"down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q":     "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q",
		"up_blocks_2_resnets_1_time_emb_proj":                            "up_blocks.2.resnets.1.time_emb_proj",
		"down_blocks_0_attentions_0_transformer_blocks_0_ff_net_0_proj":  "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj",
		"mid_block_resnets_1_conv_shortcut":                              "mid_block.resnets.1.conv_shortcut",
		"down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_out_0": "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0",
		"text_model_encoder_layers_3_self_attn_out_proj":                 "text_model.encoder.layers.3.self_attn.out_proj",
		"input_blocks_1_1_proj_in":                                       "input_blocks.1.1.proj_in",
		"conv_in":                                                        "conv_in",
	}
	for in, want := range cases {
		t.Run(in, func(t *testing.T) {
			assert.Equal(t, want, kohyaModulePath(in))
		})
	}
}

func Test_parseLoRAKey(t *testing.T) {
	t.Run("kohya unet down/up/alpha", func(t *testing.T) {
		base := "lora_unet_down_blocks_0_resnets_0_conv1"
		k, ok := parseLoRAKey(base + ".lora_down.weight")
		require.True(t, ok)
		assert.Equal(t, loraKey{Module: "unet.down_blocks.0.resnets.0.conv1", Kind: "down"}, k)
		k, ok = parseLoRAKey(base + ".lora_up.weight")
		require.True(t, ok)
		assert.Equal(t, "up", k.Kind)
		k, ok = parseLoRAKey(base + ".alpha")
		require.True(t, ok)
		assert.Equal(t, loraKey{Module: "unet.down_blocks.0.resnets.0.conv1", Kind: "alpha"}, k)
	})

	t.Run("kohya text encoder", func(t *testing.T) {
		k, ok := parseLoRAKey("lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight")
		require.True(t, ok)
		assert.Equal(t, "text_encoder.text_model.encoder.layers.0.mlp.fc1", k.Module)
	})

	t.Run("diffusers peft names keep their dotted module", func(t *testing.T) {
		k, ok := parseLoRAKey("unet.down_blocks.0.attentions.0.proj_in.lora_A.weight")
		require.True(t, ok)
		assert.Equal(t, loraKey{Module: "unet.down_blocks.0.attentions.0.proj_in", Kind: "down"}, k)
		k, ok = parseLoRAKey("unet.down_blocks.0.attentions.0.proj_in.lora_B.weight")
		require.True(t, ok)
		assert.Equal(t, "up", k.Kind)
		k, ok = parseLoRAKey("base_model.model.unet.conv_in.lora_a.weight")
		require.True(t, ok)
		assert.Equal(t, "unet.conv_in", k.Module)
	})

	t.Run("generic names and non-lora tensors", func(t *testing.T) {
		k, ok := parseLoRAKey("blk.lora_a.weight")
		require.True(t, ok)
		assert.Equal(t, "blk", k.Module)
		_, ok = parseLoRAKey("model.diffusion_model.out.2.weight")
		assert.False(t, ok)
		_, ok = parseLoRAKey(".alpha")
		assert.False(t, ok, "an empty module name is not a LoRA tensor")
	})
}

func Test_loraTargets(t *testing.T) {
	t.Run("unet modules map to ldm weight names", func(t *testing.T) {
		part, names, err := loraTargets("unet.down_blocks.1.resnets.0.conv2")
		require.NoError(t, err)
		assert.Equal(t, "unet", part)
		assert.Equal(t, []string{"input_blocks.4.0.out_layers.3.weight"}, names)
	})

	t.Run("an ldm module path is accepted as is", func(t *testing.T) {
		part, names, err := loraTargets("unet.input_blocks.1.1.proj_in")
		require.NoError(t, err)
		assert.Equal(t, "unet", part)
		assert.Equal(t, []string{"input_blocks.1.1.proj_in.weight"}, names)
	})

	t.Run("text encoder projections map to the checkpoint names", func(t *testing.T) {
		part, names, err := loraTargets("text_encoder.text_model.encoder.layers.5.self_attn.q_proj")
		require.NoError(t, err)
		assert.Equal(t, "text_encoder", part)
		assert.Equal(t, []string{"cond_stage_model.transformer.text_model.encoder.layers.5.self_attn.q_proj.weight"}, names)
		_, names, err = loraTargets("text_encoder.encoder.layers.0.mlp.fc2")
		require.NoError(t, err)
		assert.Equal(t, []string{"cond_stage_model.transformer.text_model.encoder.layers.0.mlp.fc2.weight"}, names)
	})

	t.Run("unsupported modules are reported by name", func(t *testing.T) {
		_, _, err := loraTargets("unet.nonsense.layer")
		assert.ErrorContains(t, err, `"unet.nonsense.layer"`)
		_, _, err = loraTargets("text_encoder.text_model.embeddings.token_embedding")
		assert.ErrorContains(t, err, "token_embedding")
		_, _, err = loraTargets("transformer.blocks.0.attn")
		assert.ErrorContains(t, err, "unet./text_encoder.")
	})
}

func Test_newRenamedProvider(t *testing.T) {
	inner := &mockTensorProvider{
		names: []string{"down_blocks.0.resnets.0.conv1.weight", "conv_in.bias", "controlnet_mid_block.weight"},
		tensors: map[string][]float32{
			"down_blocks.0.resnets.0.conv1.weight": {1},
			"conv_in.bias":                         {2},
			"controlnet_mid_block.weight":          {3},
		},
	}
	p := newRenamedProvider(inner)
	require.NotNil(t, p)
	assert.ElementsMatch(t, []string{"input_blocks.1.0.in_layers.2.weight", "input_blocks.0.0.bias", "controlnet_mid_block.weight"}, p.TensorNames())
	assert.Equal(t, "down_blocks.0.resnets.0.conv1.weight", p.toOrig["input_blocks.1.0.in_layers.2.weight"])
}

func Test_renamedProvider_HasTensor(t *testing.T) {
	p := newRenamedProvider(&mockTensorProvider{
		names:   []string{"conv_in.weight"},
		tensors: map[string][]float32{"conv_in.weight": {1}},
	})
	assert.True(t, p.HasTensor("input_blocks.0.0.weight"))
	assert.False(t, p.HasTensor("conv_in.weight"), "the original name is hidden")
	assert.False(t, p.HasTensor("absent"))
}

func Test_renamedProvider_TensorNames(t *testing.T) {
	p := newRenamedProvider(&mockTensorProvider{
		names:   []string{"mid_block.resnets.0.conv1.weight"},
		tensors: map[string][]float32{"mid_block.resnets.0.conv1.weight": {1}},
	})
	assert.Equal(t, []string{"middle_block.0.in_layers.2.weight"}, p.TensorNames())
}

func Test_renamedProvider_GetTensorFloat32(t *testing.T) {
	p := newRenamedProvider(&mockTensorProvider{
		names:   []string{"time_embedding.linear_1.weight"},
		tensors: map[string][]float32{"time_embedding.linear_1.weight": {1, 2, 3}},
	})

	t.Run("a renamed tensor is read from the original", func(t *testing.T) {
		v, err := p.GetTensorFloat32("time_embed.0.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, v)
	})

	t.Run("an unknown name is an error", func(t *testing.T) {
		_, err := p.GetTensorFloat32("time_embedding.linear_1.weight")
		assert.ErrorContains(t, err, "not found")
	})
}

func Test_tensorDims(t *testing.T) {
	path := filepath.Join(t.TempDir(), "x.safetensors")
	require.NoError(t, safetensors.WriteFile(path, []safetensors.Entry{
		{Name: "a", DType: "F32", Shape: []int64{2, 3}, Data: make([]byte, 24)},
	}))
	r, err := safetensors.ParseFile(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })

	t.Run("a safetensors reader reports shapes", func(t *testing.T) {
		dims, ok := tensorDims(r, "a")
		require.True(t, ok)
		assert.Equal(t, []int{2, 3}, dims)
		_, ok = tensorDims(r, "missing")
		assert.False(t, ok)
	})

	t.Run("a provider without shapes reports none", func(t *testing.T) {
		_, ok := tensorDims(&mockTensorProvider{}, "a")
		assert.False(t, ok)
	})

}

func Test_diffusersVAEToLDM(t *testing.T) {
	cases := map[string]string{
		"post_quant_conv.weight":                                   "first_stage_model.post_quant_conv.weight",
		"decoder.conv_in.bias":                                     "first_stage_model.decoder.conv_in.bias",
		"decoder.conv_out.weight":                                  "first_stage_model.decoder.conv_out.weight",
		"decoder.conv_norm_out.weight":                             "first_stage_model.decoder.norm_out.weight",
		"decoder.mid_block.resnets.0.conv1.weight":                 "first_stage_model.decoder.mid.block_1.conv1.weight",
		"decoder.mid_block.resnets.1.norm2.bias":                   "first_stage_model.decoder.mid.block_2.norm2.bias",
		"decoder.mid_block.attentions.0.group_norm.weight":         "first_stage_model.decoder.mid.attn_1.norm.weight",
		"decoder.mid_block.attentions.0.to_q.weight":               "first_stage_model.decoder.mid.attn_1.q.weight",
		"decoder.mid_block.attentions.0.to_k.bias":                 "first_stage_model.decoder.mid.attn_1.k.bias",
		"decoder.mid_block.attentions.0.to_v.weight":               "first_stage_model.decoder.mid.attn_1.v.weight",
		"decoder.mid_block.attentions.0.to_out.0.weight":           "first_stage_model.decoder.mid.attn_1.proj_out.weight",
		"decoder.mid_block.attentions.0.to_out.0.bias":             "first_stage_model.decoder.mid.attn_1.proj_out.bias",
		"decoder.up_blocks.0.resnets.1.conv1.weight":               "first_stage_model.decoder.up.3.block.1.conv1.weight",
		"decoder.up_blocks.2.resnets.0.conv_shortcut.weight":       "first_stage_model.decoder.up.1.block.0.nin_shortcut.weight",
		"decoder.up_blocks.3.resnets.2.norm1.bias":                 "first_stage_model.decoder.up.0.block.2.norm1.bias",
		"decoder.up_blocks.1.upsamplers.0.conv.weight":             "first_stage_model.decoder.up.2.upsample.conv.weight",
		"encoder.conv_in.weight":                                   "encoder.conv_in.weight",
		"quant_conv.weight":                                        "quant_conv.weight",
		"decoder.up_blocks.0.resnets.0.conv2.bias":                 "first_stage_model.decoder.up.3.block.0.conv2.bias",
		"decoder.mid_block.attentions.0.some_future_tensor.weight": "first_stage_model.decoder.mid.attn_1.some_future_tensor.weight",
	}
	for in, want := range cases {
		t.Run(in, func(t *testing.T) {
			assert.Equal(t, want, diffusersVAEToLDM(in))
		})
	}
}

func Test_vaeResnetInner(t *testing.T) {
	assert.Equal(t, "nin_shortcut.weight", vaeResnetInner("conv_shortcut.weight"))
	assert.Equal(t, "conv1.weight", vaeResnetInner("conv1.weight"))
	assert.Equal(t, "norm2.bias", vaeResnetInner("norm2.bias"))
}

func Test_newMappedProvider(t *testing.T) {
	inner := &memProvider{tensors: map[string][]float32{"a.x": {1}, "b.y": {2, 3}}}
	p := newMappedProvider(inner, func(n string) string { return "m." + n })
	t.Run("every tensor is exposed under the mapped name", func(t *testing.T) {
		assert.True(t, p.HasTensor("m.a.x"))
		assert.False(t, p.HasTensor("a.x"))
		assert.ElementsMatch(t, []string{"m.a.x", "m.b.y"}, p.TensorNames())
	})
	t.Run("reads go to the original tensor", func(t *testing.T) {
		got, err := p.GetTensorFloat32("m.b.y")
		require.NoError(t, err)
		assert.Equal(t, []float32{2, 3}, got)
	})
}

func TestNewVAERenamedProvider(t *testing.T) {
	inner := &memProvider{tensors: map[string][]float32{
		"decoder.up_blocks.0.resnets.0.conv1.weight":     {1},
		"decoder.mid_block.attentions.0.to_out.0.weight": {2},
		"post_quant_conv.bias":                           {3},
	}}
	p := newVAERenamedProvider(inner)
	for _, name := range []string{
		"first_stage_model.decoder.up.3.block.0.conv1.weight",
		"first_stage_model.decoder.mid.attn_1.proj_out.weight",
		"first_stage_model.post_quant_conv.bias",
	} {
		assert.True(t, p.HasTensor(name), name)
	}
	got, err := p.GetTensorFloat32("first_stage_model.decoder.mid.attn_1.proj_out.weight")
	require.NoError(t, err)
	assert.Equal(t, []float32{2}, got)
}

func TestRenamedProvider_GetTensorInfo(t *testing.T) {
	t.Run("forwards the shape of the original tensor", func(t *testing.T) {
		inner := &shapedProvider{memProvider: memProvider{tensors: map[string][]float32{"time_embedding.linear_1.weight": make([]float32, 6)}},
			dims: map[string][]uint64{"time_embedding.linear_1.weight": {2, 3}}}
		p := newRenamedProvider(inner)
		info, ok := p.GetTensorInfo("time_embed.0.weight")
		require.True(t, ok)
		assert.Equal(t, []uint64{2, 3}, info.Dims)
	})
	t.Run("an unknown tensor", func(t *testing.T) {
		p := newRenamedProvider(&shapedProvider{memProvider: memProvider{tensors: map[string][]float32{}}, dims: map[string][]uint64{}})
		_, ok := p.GetTensorInfo("nope")
		assert.False(t, ok)
	})
	t.Run("an inner provider that does not report shapes", func(t *testing.T) {
		inner := &memProvider{tensors: map[string][]float32{"conv_in.weight": {1}}}
		_, ok := newRenamedProvider(inner).GetTensorInfo("input_blocks.0.0.weight")
		assert.False(t, ok)
	})
}
