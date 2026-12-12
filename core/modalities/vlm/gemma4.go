package vlm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// VisionEncodingResult holds the GPU device pointer and shape of raw (pre-projection) vision tokens.
type VisionEncodingResult struct {
	TokensPtr backend.DevicePtr
	NumTokens int
	Dim       int
}

// AudioEncodingResult holds the GPU device pointer and shape of encoded audio tokens.
type AudioEncodingResult struct {
	TokensPtr backend.DevicePtr
	NumTokens int
	Dim       int
}

// Gemma4MultimodalAdapter is the concrete wrapper around Google Gemma 4's
// vision tower (see gemma4VisionEncoder.go's package doc comment) and,
// optionally, its audio tower (AttachAudio). It is a plain type, not an
// implementation of a shared interface.
type Gemma4MultimodalAdapter struct {
	Encoder *Gemma4VisionEncoder
	// Audio is nil until AttachAudio loads the audio tower.
	Audio *Gemma4AudioEncoder
}

// TODO: add comment
func NewGemma4MultimodalAdapter(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, provider core.TensorFloat32Provider, spec *model.ModelSpec) (*Gemma4MultimodalAdapter, error) {
	if spec == nil || spec.Vision == nil {
		return nil, fmt.Errorf("gemma4 multimodal adapter: spec.Vision is required")
	}
	v := spec.Vision
	return NewGemma4MultimodalAdapterWithSpec(driver, engine, stream, provider, &VisionEncoderSpec{
		HiddenDim: v.VisionDim, NumLayers: v.NumVisionLayers, NumHeads: v.NumHeads,
		HeadDim: v.HeadDim, IntermediateSize: v.IntermediateSize, PatchSize: v.PatchSize,
		PoolingKernelSize: v.PoolingKernelSize, RMSNormEps: v.RMSNormEps, RopeTheta: v.RopeTheta,
		LLMHiddenDim: v.LLMHiddenDim, PositionEmbeddingSize: v.PositionEmbeddingSize,
		MaxSoftTokens: v.MaxSoftTokens,
	})
}

// TODO: add comment
func NewGemma4MultimodalAdapterWithSpec(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, provider core.TensorFloat32Provider, spec *VisionEncoderSpec) (*Gemma4MultimodalAdapter, error) {
	if spec == nil {
		return nil, fmt.Errorf("gemma4 multimodal adapter: spec is required")
	}
	enc, err := NewGemma4VisionEncoder(driver, engine, stream, provider, spec)
	if err != nil {
		return nil, fmt.Errorf("gemma4 multimodal adapter: %w", err)
	}
	return &Gemma4MultimodalAdapter{Encoder: enc}, nil
}

func (g *Gemma4MultimodalAdapter) Name() string { return "gemma4" }

func (g *Gemma4MultimodalAdapter) SupportsVision() bool { return true }

// SupportsAudio reports whether the audio tower has been attached.
func (g *Gemma4MultimodalAdapter) SupportsAudio() bool { return g.Audio != nil }

// AttachAudio loads the audio tower from provider (canonical HF names) and
// makes EncodeAudio and ProjectToLLM("audio") available. It is separate from
// construction because the tower is large and a vision-only caller never needs
// it.
func (g *Gemma4MultimodalAdapter) AttachAudio(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, provider core.TensorFloat32Provider, spec *Gemma4AudioSpec) error {
	if g.Audio != nil {
		return fmt.Errorf("gemma4 multimodal adapter: audio tower already attached")
	}
	enc, err := NewGemma4AudioEncoder(driver, engine, stream, provider, spec)
	if err != nil {
		return fmt.Errorf("gemma4 multimodal adapter: %w", err)
	}
	g.Audio = enc
	return nil
}

// TODO: add comment
func (g *Gemma4MultimodalAdapter) EncodeVision(ctx backend.DriverContext, img image.ImageTensor) (*VisionEncodingResult, error) {
	if g.Encoder == nil {
		return nil, fmt.Errorf("gemma4 vision encoder not loaded")
	}
	patches, xPos, yPos, gridH, gridW := gemma4Patchify(&img, g.Encoder.PatchSize, g.Encoder.MaxSoftTokens, g.Encoder.PoolingKernelSize)
	gpuCtx := g.Encoder.gpuCtx(ctx.Stream)
	dRaw, numTokens, err := g.Encoder.EncodeRaw(gpuCtx, patches, xPos, yPos, gridH, gridW)
	if err != nil {
		return nil, err
	}
	return &VisionEncodingResult{TokensPtr: dRaw, NumTokens: numTokens, Dim: g.Encoder.HiddenDim}, nil
}

// EncodeAudio runs the audio conformer on mono pcm at sampleRate and returns the
// raw (pre-projection) tower output, like EncodeVision; ProjectToLLM("audio")
// turns it into text-space embeddings.
func (g *Gemma4MultimodalAdapter) EncodeAudio(ctx backend.DriverContext, pcm []float32, sampleRate int) (*AudioEncodingResult, error) {
	if g.Audio == nil {
		return nil, fmt.Errorf("gemma4 audio tower not loaded")
	}
	d, n, err := g.Audio.EncodeRaw(pcm, sampleRate)
	if err != nil {
		return nil, err
	}
	return &AudioEncodingResult{TokensPtr: d, NumTokens: n, Dim: g.Audio.spec.OutputDim}, nil
}

// ProjectToLLM projects the raw tower output of modality ("vision" or "audio")
// into the text model's embedding space and takes ownership of dTokens.
func (g *Gemma4MultimodalAdapter) ProjectToLLM(ctx backend.DriverContext, dTokens backend.DevicePtr, numTokens int, modality string) (backend.DevicePtr, error) {
	switch modality {
	case "vision":
		if g.Encoder == nil {
			return nil, fmt.Errorf("gemma4 vision encoder not loaded")
		}
		return g.Encoder.Project(g.Encoder.gpuCtx(ctx.Stream), dTokens, numTokens)
	case "audio":
		if g.Audio == nil {
			return nil, fmt.Errorf("gemma4 audio tower not loaded")
		}
		return g.Audio.Project(dTokens, numTokens)
	}
	return nil, fmt.Errorf("gemma4 multimodal adapter: unsupported modality %q (want \"vision\" or \"audio\")", modality)
}

func (g *Gemma4MultimodalAdapter) Close() {
	if g == nil {
		return
	}
	g.Encoder.Close()
	g.Audio.Close()
}
