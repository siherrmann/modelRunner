// Built-in presets and metadata inference.
package model

import (
	"fmt"
	"strings"
)

// TODO: add comment
func PresetSD15() *ModelSpec {
	return &ModelSpec{
		Family:       FAMILY_DIFFUSION,
		Architecture: "sd15",
		BlockCount:   16,
		HiddenDim:    768,
		HeadCount:    8,
		HeadDim:      64,
		NormType:     NORM_GROUP_NORM,
		NormEPS:      1e-5,
		ActType:      ACT_SI_LU,
		PosEmbedType: POS_EMBED_SINUSOIDAL,
		UNet: &UNetSpec{
			InChannels:           4,
			OutChannels:          4,
			ModelChannels:        320,
			ChannelMult:          []int{1, 2, 4, 4},
			NumResBlocks:         2,
			AttentionResolutions: []int{4, 2, 1},
			TransformerDepth:     []int{1, 1, 1, 1},
			ContextDim:           768,
			NumHeads:             8,
			HeadDim:              64,
		},
		Vision: &VisionSpec{
			VisionDim:       768,
			PatchSize:       14,
			ImageSize:       224,
			NumVisionLayers: 12,
			NumHeads:        12,
		},
	}
}

// TODO: add comment
func PresetSDXL() *ModelSpec {
	return &ModelSpec{
		Family:       FAMILY_DIFFUSION,
		Architecture: "sdxl",
		BlockCount:   32,
		HiddenDim:    2048,
		HeadCount:    32,
		HeadDim:      64,
		NormType:     NORM_GROUP_NORM,
		NormEPS:      1e-5,
		ActType:      ACT_SI_LU,
		PosEmbedType: POS_EMBED_SINUSOIDAL,
		UNet: &UNetSpec{
			InChannels:           4,
			OutChannels:          4,
			ModelChannels:        320,
			ChannelMult:          []int{1, 2, 4},
			NumResBlocks:         2,
			AttentionResolutions: []int{2, 1},
			TransformerDepth:     []int{0, 2, 10},
			ContextDim:           2048,
			NumHeads:             32,
			HeadDim:              64,
		},
	}
}

// TODO: add comment
func PresetFlux1() *ModelSpec {
	return &ModelSpec{
		Family:       FAMILY_DIFFUSION,
		Architecture: "flux1",
		BlockCount:   57,
		HiddenDim:    3072,
		HeadCount:    24,
		HeadDim:      128,
		NormType:     NORM_ADA_LAYER_NORM_ZERO,
		NormEPS:      1e-6,
		ActType:      ACT_GELU_TANH,
		PosEmbedType: POS_EMBED_RO_PE_3_D,
		DiT: &DiTSpec{
			DoubleBlocks: 19,
			SingleBlocks: 38,
			InChannels:   64,
			PatchSize:    2,
			TextDim:      4096,
			VectorDim:    768,
			NumHeads:     24,
			HeadDim:      128,
		},
	}
}

// TODO: add comment
func PresetSmolVLM() *ModelSpec {
	return &ModelSpec{
		Family:          FAMILY_VLM,
		Architecture:    "smolvlm",
		BlockCount:      30,
		HiddenDim:       576,
		HeadCount:       9,
		KVHeadCount:     3,
		HeadDim:         64,
		IntermediateDim: 1536,
		NormType:        NORM_RMS_NORM,
		NormEPS:         1e-5,
		ActType:         ACT_SWI_GLU,
		PosEmbedType:    POS_EMBED_RO_PE_1_D,
		RopeTheta:       100000.0,
		VocabularySize:  49280,
		ContextLength:   8192,
		Vision: &VisionSpec{
			VisionDim:       768,
			PatchSize:       16,
			ImageSize:       512,
			NumVisionLayers: 12,
			NumHeads:        12,
		},
	}
}

// TODO: add comment
func PresetLLaMA3() *ModelSpec {
	return &ModelSpec{
		Family:          FAMILY_LLM,
		Architecture:    "llama",
		BlockCount:      32,
		HiddenDim:       4096,
		HeadCount:       32,
		KVHeadCount:     8,
		HeadDim:         128,
		IntermediateDim: 14336,
		NormType:        NORM_RMS_NORM,
		NormEPS:         1e-5,
		ActType:         ACT_SWI_GLU,
		PosEmbedType:    POS_EMBED_RO_PE_1_D,
		RopeTheta:       500000.0,
		VocabularySize:  128256,
		ContextLength:   8192,
	}
}

// PresetFlint is Recursive Flint (RecursiveSI/flint, GGUF architecture "flint"): a 39.8B-parameter mixture-of-experts decoder
// (~2.5B active per token) -- 2 dense layers then 47 routed layers of 256 SwiGLU experts (6 selected by a sigmoid router with
// renormalised weights) plus an always-on shared expert; per-head Q/K RMSNorm, learned per-head attention sinks, 35
// sliding-window (513) RoPE layers and 14 full-attention layers without any positional encoding. The routed-expert facts
// live in the GGUF metadata (formats.ModelConfig.Routed*, LayerNoRoPE, LayerIsMoE); the keys below are the headline numbers.
func PresetFlint() *ModelSpec {
	return &ModelSpec{
		Family:          FAMILY_LLM,
		Architecture:    "flint",
		BlockCount:      49,
		HiddenDim:       2048,
		HeadCount:       32,
		KVHeadCount:     4,
		HeadDim:         128,
		IntermediateDim: 6144,
		NormType:        NORM_RMS_NORM,
		NormEPS:         1e-6,
		ActType:         ACT_SWI_GLU,
		PosEmbedType:    POS_EMBED_RO_PE_1_D,
		RopeTheta:       10000.0,
		VocabularySize:  150144,
		ContextLength:   262144,
		Metadata: map[string]string{
			"moe.experts":       "256",
			"moe.experts_used":  "6",
			"moe.expert_ff":     "512",
			"moe.shared_ff":     "1024",
			"moe.router":        "sigmoid",
			"attention.sinks":   "learned",
			"attention.nope":    "global layers",
			"attention.window":  "513",
			"moe.leading_dense": "2",
		},
	}
}

// TODO: add comment
func PresetNemotronSpeech() *ModelSpec {
	return &ModelSpec{
		Family:       FAMILY_AUDIO,
		Architecture: "nemotron_speech",
		BlockCount:   17,
		HiddenDim:    512,
		HeadCount:    8,
		HeadDim:      64,
		NormType:     NORM_LAYER_NORM,
		NormEPS:      1e-5,
		ActType:      ACT_SI_LU,
		Audio: &AudioSpec{
			NMels:             80,
			SubsamplingFactor: 8,
			EncoderLayers:     17,
			EncoderDim:        512,
			NumHeads:          8,
			ConvKernelSize:    9,
			VocabSize:         1025,
			BlankID:           1024,
		},
	}
}

// TODO: add comment
func PresetNemotron35ASRStreaming() *ModelSpec {
	return &ModelSpec{
		Family:       FAMILY_AUDIO,
		Architecture: "nemotron3_5_asr",
		BlockCount:   24,
		HiddenDim:    1024,
		HeadCount:    8,
		HeadDim:      128,
		NormType:     NORM_LAYER_NORM,
		NormEPS:      1e-5,
		ActType:      ACT_SI_LU,
		Audio: &AudioSpec{
			NMels:                  128,
			SubsamplingFactor:      8,
			EncoderLayers:          24,
			EncoderDim:             1024,
			NumHeads:               8,
			ConvKernelSize:         9,
			VocabSize:              13088,
			BlankID:                13087,
			SlidingWindow:          57,
			NumLookaheadTokens:     3,
			HeadType:               "rnnt",
			LeftContext:            56,
			RightContext:           3,
			PredHidden:             640,
			PredLayers:             2,
			JointDim:               640,
			NumPrompts:             128,
			PromptIntermediateSize: 2048,
			DefaultPromptID:        101,
			MaxSymbolsPerStep:      10,
		},
	}
}

// TODO: add comment
func PresetGemma4E4B() *ModelSpec {
	return &ModelSpec{
		Family:         FAMILY_VLM,
		Architecture:   "gemma4",
		BlockCount:     42,
		HiddenDim:      2560,
		HeadCount:      8,
		KVHeadCount:    2,
		HeadDim:        256,
		NormType:       NORM_RMS_NORM,
		NormEPS:        1e-6,
		ActType:        ACT_GE_GLU,
		VocabularySize: 262144,
		Vision: &VisionSpec{
			VisionDim:             768,
			PatchSize:             16,
			NumVisionLayers:       16,
			NumHeads:              12,
			IntermediateSize:      3072,
			HeadDim:               64,
			RMSNormEps:            1e-6,
			RopeTheta:             100.0,
			PoolingKernelSize:     3,
			MaxSoftTokens:         280,
			PositionEmbeddingSize: 10240,
			ImageTokenID:          258880,
			LLMHiddenDim:          2560,
		},
	}
}

// TODO: add comment
func InferFromMetadata(meta map[string]string) (*ModelSpec, error) {
	arch := strings.ToLower(meta["general.architecture"])
	if arch == "" {
		arch = strings.ToLower(meta["architecture"])
	}
	name := strings.ToLower(meta["general.name"])
	headType := strings.ToLower(meta["asr.head_type"])

	switch {
	case strings.HasPrefix(arch, "gemma4"):
		return PresetGemma4E4B(), nil
	case arch == "flint" || strings.HasPrefix(arch, "flint"):
		return PresetFlint(), nil
	case headType == "rnnt" || strings.Contains(name, "nemotron-3.5-asr") || strings.Contains(name, "nemotron3.5-asr") ||
		strings.Contains(arch, "nemotron3_5") || strings.Contains(arch, "nemotron_3.5") || strings.Contains(arch, "streaming"):
		return PresetNemotron35ASRStreaming(), nil
	case strings.Contains(arch, "nemotron") || strings.Contains(arch, "fastconformer") || strings.Contains(arch, "parakeet") || strings.Contains(arch, "canary") || strings.Contains(arch, "audio") || arch == "stt" || strings.HasPrefix(arch, "stt_") || strings.HasPrefix(arch, "stt-") || arch == "asr":
		return PresetNemotronSpeech(), nil
	case strings.Contains(arch, "sdxl") || strings.Contains(arch, "stable-diffusion-xl"):
		return PresetSDXL(), nil
	case strings.Contains(arch, "flux"):
		return PresetFlux1(), nil
	case arch == "sd" || strings.HasPrefix(arch, "sd1") || strings.HasPrefix(arch, "sd_") || strings.HasPrefix(arch, "sd-") || strings.Contains(arch, "stable-diffusion"):
		return PresetSD15(), nil
	case strings.Contains(arch, "smolvlm") || strings.Contains(arch, "vlm"):
		return PresetSmolVLM(), nil
	case strings.Contains(arch, "llama") || strings.Contains(arch, "qwen") || strings.Contains(arch, "mistral"):
		spec := PresetLLaMA3()
		spec.Architecture = arch
		return spec, nil
	default:
		return PresetSD15(), fmt.Errorf("unknown architecture '%s', falling back to SD1.5 preset", arch)
	}
}
