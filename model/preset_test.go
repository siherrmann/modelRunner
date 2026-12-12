package model

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPresetSD15(t *testing.T) {
	s := PresetSD15()
	require.NotNil(t, s)
	require.NotNil(t, s.UNet)
	require.NotNil(t, s.Vision)
	assert.Equal(t, FAMILY_DIFFUSION, s.Family)
	assert.Equal(t, "sd15", s.Architecture)
	assert.Equal(t, NORM_GROUP_NORM, s.NormType)
	assert.Nil(t, s.DiT)
	assert.Equal(t, []int{1, 2, 4, 4}, s.UNet.ChannelMult)
	assert.Equal(t, 768, s.UNet.ContextDim)
	t.Run("returns independent copies", func(t *testing.T) {
		s.UNet.ChannelMult[0] = 99
		assert.Equal(t, 1, PresetSD15().UNet.ChannelMult[0])
	})
}

func TestPresetSDXL(t *testing.T) {
	s := PresetSDXL()
	require.NotNil(t, s)
	require.NotNil(t, s.UNet)
	assert.Equal(t, FAMILY_DIFFUSION, s.Family)
	assert.Equal(t, "sdxl", s.Architecture)
	assert.Equal(t, 2048, s.UNet.ContextDim)
	assert.Equal(t, []int{0, 2, 10}, s.UNet.TransformerDepth)
	assert.Len(t, s.UNet.ChannelMult, len(s.UNet.TransformerDepth))
	assert.Nil(t, s.Vision)
}

func TestPresetFlux1(t *testing.T) {
	s := PresetFlux1()
	require.NotNil(t, s)
	require.NotNil(t, s.DiT)
	assert.Equal(t, FAMILY_DIFFUSION, s.Family)
	assert.Equal(t, "flux1", s.Architecture)
	assert.Nil(t, s.UNet)
	assert.Equal(t, POS_EMBED_RO_PE_3_D, s.PosEmbedType)
	assert.Equal(t, s.BlockCount, s.DiT.DoubleBlocks+s.DiT.SingleBlocks)
	assert.Equal(t, s.HiddenDim, s.HeadCount*s.HeadDim)
	assert.Equal(t, 768, s.DiT.VectorDim, "the pooled CLIP-L vector is 768 wide")
}

func TestPresetSmolVLM(t *testing.T) {
	s := PresetSmolVLM()
	require.NotNil(t, s)
	require.NotNil(t, s.Vision)
	assert.Equal(t, FAMILY_VLM, s.Family)
	assert.Equal(t, "smolvlm", s.Architecture)
	assert.Equal(t, 9, s.HeadCount)
	assert.Equal(t, 3, s.KVHeadCount)
	assert.Equal(t, s.HiddenDim, s.HeadCount*s.HeadDim)
}

func TestPresetLLaMA3(t *testing.T) {
	s := PresetLLaMA3()
	require.NotNil(t, s)
	assert.Equal(t, FAMILY_LLM, s.Family)
	assert.Equal(t, "llama", s.Architecture)
	assert.Equal(t, NORM_RMS_NORM, s.NormType)
	assert.Equal(t, ACT_SWI_GLU, s.ActType)
	assert.Equal(t, 8, s.KVHeadCount)
	assert.Equal(t, s.HiddenDim, s.HeadCount*s.HeadDim)
	assert.Nil(t, s.Vision)
}

func TestPresetNemotronSpeech(t *testing.T) {
	s := PresetNemotronSpeech()
	require.NotNil(t, s)
	require.NotNil(t, s.Audio)
	assert.Equal(t, FAMILY_AUDIO, s.Family)
	assert.Equal(t, s.BlockCount, s.Audio.EncoderLayers)
	assert.Equal(t, s.HiddenDim, s.Audio.EncoderDim)
	assert.Equal(t, s.Audio.VocabSize-1, s.Audio.BlankID)
	assert.Empty(t, s.Audio.HeadType, "default head is CTC")
}

func TestPresetNemotron35ASRStreaming(t *testing.T) {
	s := PresetNemotron35ASRStreaming()
	require.NotNil(t, s)
	require.NotNil(t, s.Audio)
	assert.Equal(t, FAMILY_AUDIO, s.Family)
	assert.Equal(t, "rnnt", s.Audio.HeadType)
	assert.Equal(t, s.BlockCount, s.Audio.EncoderLayers)
	assert.Equal(t, s.Audio.VocabSize-1, s.Audio.BlankID)
	assert.Equal(t, 57, s.Audio.SlidingWindow)
	assert.Equal(t, s.Audio.RightContext, s.Audio.NumLookaheadTokens)
	assert.Less(t, s.Audio.DefaultPromptID, s.Audio.NumPrompts)
}

func TestPresetGemma4E4B(t *testing.T) {
	s := PresetGemma4E4B()
	require.NotNil(t, s)
	require.NotNil(t, s.Vision)
	assert.Equal(t, FAMILY_VLM, s.Family)
	assert.Equal(t, "gemma4", s.Architecture)
	assert.Equal(t, ACT_GE_GLU, s.ActType)
	assert.Equal(t, 2, s.KVHeadCount)
	assert.Equal(t, s.HiddenDim, s.Vision.LLMHiddenDim)
	assert.Equal(t, 262144, s.VocabularySize)
}

func TestInferFromMetadata(t *testing.T) {
	g := func(a string) map[string]string { return map[string]string{"general.architecture": a} }
	cases := []struct {
		name     string
		meta     map[string]string
		wantArch string
		wantFam  Family
		wantErr  bool
	}{
		{"nemotron3_5 arch", g("nemotron3_5_asr"), "nemotron3_5_asr", FAMILY_AUDIO, false},
		{"rnnt head type wins", map[string]string{"general.architecture": "llama", "asr.head_type": "RNNT"}, "nemotron3_5_asr", FAMILY_AUDIO, false},
		{"name based asr", map[string]string{"general.architecture": "x", "general.name": "Nemotron-3.5-ASR"}, "nemotron3_5_asr", FAMILY_AUDIO, false},
		{"streaming arch", g("foo_streaming"), "nemotron3_5_asr", FAMILY_AUDIO, false},
		{"fastconformer", g("fastconformer"), "nemotron_speech", FAMILY_AUDIO, false},
		{"asr exact", g("asr"), "nemotron_speech", FAMILY_AUDIO, false},
		{"parakeet", g("parakeet"), "nemotron_speech", FAMILY_AUDIO, false},
		{"sdxl before sd", g("sdxl"), "sdxl", FAMILY_DIFFUSION, false},
		{"stable diffusion xl", g("stable-diffusion-xl"), "sdxl", FAMILY_DIFFUSION, false},
		{"flux", g("flux"), "flux1", FAMILY_DIFFUSION, false},
		{"sd", g("sd"), "sd15", FAMILY_DIFFUSION, false},
		{"gemma4 reaches its preset", g("gemma4"), "gemma4", FAMILY_VLM, false},
		{"substring sd does not misroute", g("wisdom"), "sd15", FAMILY_DIFFUSION, true},
		{"substring stt does not misroute", g("mystte"), "sd15", FAMILY_DIFFUSION, true},
		{"stable diffusion", g("stable-diffusion"), "sd15", FAMILY_DIFFUSION, false},
		{"smolvlm", g("smolvlm"), "smolvlm", FAMILY_VLM, false},
		{"generic vlm", g("somevlm"), "smolvlm", FAMILY_VLM, false},
		{"llama keeps arch", g("llama"), "llama", FAMILY_LLM, false},
		{"qwen keeps arch lowercased", g("Qwen2"), "qwen2", FAMILY_LLM, false},
		{"mistral keeps arch", g("mistral"), "mistral", FAMILY_LLM, false},
		{"fallback key architecture", map[string]string{"architecture": "flux"}, "flux1", FAMILY_DIFFUSION, false},
		{"general key preferred", map[string]string{"general.architecture": "llama", "architecture": "flux"}, "llama", FAMILY_LLM, false},
		{"unknown falls back with error", map[string]string{"architecture": "unknown_future_arch"}, "sd15", FAMILY_DIFFUSION, true},
		{"empty metadata", map[string]string{}, "sd15", FAMILY_DIFFUSION, true},
		{"nil metadata", nil, "sd15", FAMILY_DIFFUSION, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := InferFromMetadata(tc.meta)
			require.NotNil(t, spec)
			if tc.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
			assert.Equal(t, tc.wantFam, spec.Family)
			assert.Equal(t, tc.wantArch, spec.Architecture)
		})
	}

	t.Run("error mentions architecture", func(t *testing.T) {
		_, err := InferFromMetadata(map[string]string{"architecture": "Zork"})
		assert.ErrorContains(t, err, "zork")
	})

	t.Run("llama spec is a fresh copy", func(t *testing.T) {
		a, _ := InferFromMetadata(g("llama"))
		a.BlockCount = 1
		b, _ := InferFromMetadata(g("llama"))
		assert.Equal(t, 32, b.BlockCount)
	})

	t.Run("family constants have stable values", func(t *testing.T) {
		assert.Equal(t, Family("llm"), FAMILY_LLM)
		assert.Equal(t, Family("diffusion"), FAMILY_DIFFUSION)
		assert.Equal(t, Family("vlm"), FAMILY_VLM)
		assert.Equal(t, Family("audio"), FAMILY_AUDIO)
		assert.Equal(t, Family("rerank"), FAMILY_RERANK)
	})

	t.Run("enum constants are distinct", func(t *testing.T) {
		seen := map[NormType]bool{}
		for _, v := range []NormType{NORM_LAYER_NORM, NORM_RMS_NORM, NORM_GROUP_NORM, NORM_ADA_LAYER_NORM, NORM_ADA_LAYER_NORM_ZERO} {
			assert.False(t, seen[v], "duplicate norm type %q", v)
			assert.NotEmpty(t, string(v))
			seen[v] = true
		}
		seenAct := map[ActType]bool{}
		for _, v := range []ActType{ACT_GELU, ACT_GELU_TANH, ACT_SI_LU, ACT_SWI_GLU, ACT_GE_GLU} {
			assert.False(t, seenAct[v], "duplicate activation type %q", v)
			assert.NotEmpty(t, string(v))
			seenAct[v] = true
		}
		seenPos := map[PosEmbedType]bool{}
		for _, v := range []PosEmbedType{POS_EMBED_NONE, POS_EMBED_RO_PE_1_D, POS_EMBED_RO_PE_2_D, POS_EMBED_RO_PE_3_D, POS_EMBED_LEARNED, POS_EMBED_SINUSOIDAL} {
			assert.False(t, seenPos[v], "duplicate pos-embed type %q", v)
			seenPos[v] = true
		}
	})
}

func TestPresetFlint(t *testing.T) {
	spec, err := InferFromMetadata(map[string]string{"general.architecture": "flint"})
	if err != nil {
		t.Fatal(err)
	}
	if spec.Architecture != "flint" || spec.BlockCount != 49 || spec.HeadCount != 32 || spec.KVHeadCount != 4 || spec.GetHeadDim() != 128 {
		t.Fatalf("unexpected flint preset: %+v", spec)
	}
	if spec.Metadata["moe.experts"] != "256" || spec.Metadata["moe.router"] != "sigmoid" {
		t.Fatalf("flint preset lost its routed-expert facts: %v", spec.Metadata)
	}
}
