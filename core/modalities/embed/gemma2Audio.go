package embed

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/vlm"
)

// gemma2Audio is the EmbeddingGemma 2 audio path: the Gemma 4 audio tower
// (vlm.Gemma4AudioEncoder: conv subsampling + 12-layer USM conformer +
// embed_audio) over the same tensors minus the "model." prefix, exactly as
// gemma2Vision wraps vlm.Gemma4VisionEncoder. The tower itself lives in
// modalities/vlm so the Gemma 4 chat models and this embedder run one
// implementation.
type gemma2Audio struct {
	enc *vlm.Gemma4AudioEncoder
}

func newGemma2Audio(ck *gemma2Checkpoint, drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream) (*gemma2Audio, error) {
	if ck == nil || ck.Cfg.Audio == nil {
		return nil, fmt.Errorf("gemma2 audio: checkpoint has no audio_config")
	}
	ac := ck.Cfg.Audio
	if len(ac.SubsamplingConvChannels) != 2 {
		return nil, fmt.Errorf("gemma2 audio: expected 2 subsampling channels, got %v", ac.SubsamplingConvChannels)
	}
	if ac.NumHeads <= 0 {
		return nil, fmt.Errorf("gemma2 audio: num_attention_heads=%d must be positive", ac.NumHeads)
	}
	textDim := ck.Cfg.Text.HiddenSize
	if textDim == 0 {
		textDim = 512
	}
	spec := &vlm.Gemma4AudioSpec{
		HiddenDim:         ac.HiddenSize,
		NumLayers:         ac.NumLayers,
		NumHeads:          ac.NumHeads,
		HeadDim:           ac.HiddenSize / ac.NumHeads,
		IntermediateSize:  4 * ac.HiddenSize,
		NumMelBins:        vlm.Gemma4AudioMelBins,
		ConvKernelSize:    ac.ConvKernelSize,
		OutputDim:         ac.OutputProjDims,
		LLMHiddenDim:      textDim,
		RMSNormEps:        ac.RMSNormEps,
		ConvChannels:      [2]int{ac.SubsamplingConvChannels[0], ac.SubsamplingConvChannels[1]},
		ChunkSize:         ac.AttentionChunkSize,
		ContextLeft:       ac.AttentionContextLeft,
		ContextRight:      ac.AttentionContextRight,
		LogitCap:          ac.AttentionLogitCap,
		ResidualWeight:    ac.ResidualWeight,
		GradClip:          float32(math.Min(ac.GradientClipping, math.MaxFloat32)),
		UseClippedLinears: ac.UseClippedLinears,
	}
	enc, err := vlm.NewGemma4AudioEncoder(drv, eng, stream, modelPrefixProvider{inner: ck.Reader}, spec)
	if err != nil {
		return nil, err
	}
	return &gemma2Audio{enc: enc}, nil
}

// Close frees the tower's device buffers.
func (a *gemma2Audio) Close() {
	if a == nil {
		return
	}
	a.enc.Close()
	a.enc = nil
}

// NumSoftTokens returns how many <|audio|> placeholders a clip of numSamples
// samples at sampleRate needs.
func (a *gemma2Audio) NumSoftTokens(numSamples, sampleRate int) int {
	return a.enc.NumSoftTokens(numSamples, sampleRate)
}

// Encode runs the audio tower on pcm (mono float32) and returns a device buffer
// [numTokens, textDim] f32 of soft tokens after embed_audio. The caller frees it
// with the driver.
func (a *gemma2Audio) Encode(pcm []float32, sampleRate int) (backend.DevicePtr, int, error) {
	return a.enc.Encode(pcm, sampleRate)
}
