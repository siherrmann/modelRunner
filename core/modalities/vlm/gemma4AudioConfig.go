package vlm

import (
	"encoding/json"
	"fmt"
	"os"
)

// Gemma4AudioSpecFromConfigJSON derives the audio tower's Gemma4AudioSpec
// from a Hugging Face Gemma 4 config.json (the one sitting next to
// model.safetensors), the audio counterpart of Gemma4VisionSpecFromConfigJSON:
// every size is described by its own checkpoint, and a missing or
// non-positive required field is an error naming the JSON path.
//
// Two values are not in the audio_config block and are derived the way the
// reference model derives them: the FFN width is 4x the conformer width, and
// the input feature size is the feature extractor's mel bin count
// (Gemma4AudioMelBins). A config without an audio_config block yields an
// error saying so, which lets a caller treat "no audio tower" as a normal
// outcome for text+vision-only checkpoints.
func Gemma4AudioSpecFromConfigJSON(configPath string) (*Gemma4AudioSpec, error) {
	raw, err := os.ReadFile(configPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("gemma4 config %q: %w", configPath, err)
	}
	var c gemma4HFConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("gemma4 config %q: invalid JSON: %w", configPath, err)
	}
	if c.ModelType != "gemma4" {
		return nil, fmt.Errorf("gemma4 config %q: model_type is %q, expected \"gemma4\"", configPath, c.ModelType)
	}
	a := &c.AudioConfig
	if a.ModelType == "" && a.HiddenSize == 0 {
		return nil, fmt.Errorf("gemma4 config %q: no audio_config block (this checkpoint has no audio tower)", configPath)
	}
	if a.ModelType != "" && a.ModelType != "gemma4_audio" {
		return nil, fmt.Errorf("gemma4 config %q: audio_config.model_type is %q, expected \"gemma4_audio\"", configPath, a.ModelType)
	}

	for _, req := range []struct {
		field string
		value int
	}{
		{"text_config.hidden_size", c.TextConfig.HiddenSize},
		{"audio_config.hidden_size", a.HiddenSize},
		{"audio_config.num_hidden_layers", a.NumHiddenLayers},
		{"audio_config.num_attention_heads", a.NumAttentionHeads},
		{"audio_config.output_proj_dims", a.OutputProjDims},
		{"audio_config.conv_kernel_size", a.ConvKernelSize},
		{"audio_config.attention_chunk_size", a.AttentionChunkSize},
		{"audio_config.attention_context_left", a.AttentionContextLeft},
	} {
		if req.value <= 0 {
			return nil, fmt.Errorf("gemma4 config %q: %s is missing or not positive (got %d)", configPath, req.field, req.value)
		}
	}
	if a.AttentionContextRight < 0 {
		return nil, fmt.Errorf("gemma4 config %q: audio_config.attention_context_right is negative (got %d)", configPath, a.AttentionContextRight)
	}
	if len(a.SubsamplingConvChannels) != 2 || a.SubsamplingConvChannels[0] <= 0 || a.SubsamplingConvChannels[1] <= 0 {
		return nil, fmt.Errorf("gemma4 config %q: audio_config.subsampling_conv_channels must hold two positive channel counts (got %v)", configPath, a.SubsamplingConvChannels)
	}
	for _, req := range []struct {
		field string
		value float64
	}{
		{"audio_config.rms_norm_eps", a.RMSNormEps},
		{"audio_config.attention_logit_cap", a.AttentionLogitCap},
		{"audio_config.residual_weight", a.ResidualWeight},
		{"audio_config.gradient_clipping", a.GradientClipping},
	} {
		if req.value <= 0 {
			return nil, fmt.Errorf("gemma4 config %q: %s is missing or not positive (got %g)", configPath, req.field, req.value)
		}
	}
	if a.HiddenSize%a.NumAttentionHeads != 0 {
		return nil, fmt.Errorf("gemma4 config %q: audio_config.hidden_size (%d) is not divisible by num_attention_heads (%d)",
			configPath, a.HiddenSize, a.NumAttentionHeads)
	}

	return &Gemma4AudioSpec{
		HiddenDim:         a.HiddenSize,
		NumLayers:         a.NumHiddenLayers,
		NumHeads:          a.NumAttentionHeads,
		HeadDim:           a.HiddenSize / a.NumAttentionHeads,
		IntermediateSize:  4 * a.HiddenSize,
		NumMelBins:        Gemma4AudioMelBins,
		ConvKernelSize:    a.ConvKernelSize,
		OutputDim:         a.OutputProjDims,
		LLMHiddenDim:      c.TextConfig.HiddenSize,
		RMSNormEps:        float32(a.RMSNormEps),
		ConvChannels:      [2]int{a.SubsamplingConvChannels[0], a.SubsamplingConvChannels[1]},
		ChunkSize:         a.AttentionChunkSize,
		ContextLeft:       a.AttentionContextLeft,
		ContextRight:      a.AttentionContextRight,
		LogitCap:          float32(a.AttentionLogitCap),
		ResidualWeight:    float32(a.ResidualWeight),
		GradClip:          float32(a.GradientClipping),
		UseClippedLinears: a.UseClippedLinears,
	}, nil
}
