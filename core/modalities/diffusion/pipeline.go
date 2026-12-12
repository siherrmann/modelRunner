package diffusion

import (
	"context"
	"fmt"

	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/pipeline"
)

// GenerationOptions defines configuration parameters for image generation.
type GenerationOptions struct {
	Width         int
	Height        int
	Steps         int
	GuidanceScale float32
	Seed          int64
	// ControlHint is the control image (CHW float32 in [0,1], any size; it is
	// resized to the generation size). It is used when the pipeline has a ControlNet.
	ControlHint *image.ImageTensor
	// ControlScale overrides the ControlNet's conditioning scale for this
	// generation; nil keeps ControlNet.Scale. A scale of 0 disables the ControlNet.
	ControlScale *float32
}

// Pipeline is the clean, unified, modular diffusion pipeline interface supporting SD 1.5, SDXL, and DiT.
type Pipeline struct {
	TextEncoder *CLIPTextEncoder
	UNet        *UNetDenoisingRunner
	VAE         *VAEDecoder2D
	Scheduler   gengine.Scheduler
	Weights     *core.WeightManager
	// ControlNet, when set, is run for generations that carry a ControlHint.
	ControlNet *ControlNetRunner
	// LoRA is the adapter merged into the models by ApplyLoRA (nil if none).
	LoRA *LoRAManager
}

// ApplyLoRA loads the LoRA adapter at path and merges it, scaled by scale, into
// the pipeline's U-Net and text encoder on the GPU, replacing an adapter applied
// before. RemoveLoRA restores the original weights exactly.
func (p *Pipeline) ApplyLoRA(path string, scale float32) error {
	if p.UNet == nil {
		return fmt.Errorf("LoRA: pipeline has no UNet")
	}
	if p.LoRA != nil {
		if err := p.LoRA.Remove(); err != nil {
			return err
		}
		p.LoRA = nil
	}
	m := NewLoRAManager(0, scale)
	if err := m.LoadLoRAFile(path); err != nil {
		return err
	}
	if err := m.Apply(p.UNet, p.TextEncoder); err != nil {
		return fmt.Errorf("LoRA %s: %w", path, err)
	}
	p.LoRA = m
	return nil
}

// RemoveLoRA undoes ApplyLoRA.
func (p *Pipeline) RemoveLoRA() error {
	if p.LoRA == nil {
		return nil
	}
	err := p.LoRA.Remove()
	p.LoRA = nil
	return err
}

// TODO: add comment
func (p *Pipeline) TextToImage(ctx context.Context, prompt string, opts GenerationOptions) (*image.ImageTensor, error) {
	t2i := &TextToImageRunner{
		Base:         p.UNet.Base,
		Scheduler:    p.Scheduler,
		VAE:          p.VAE,
		CLIP:         p.TextEncoder,
		UNet:         p.UNet,
		LoRA:         p.LoRA,
		ControlNet:   p.ControlNet,
		ControlScale: opts.ControlScale,
	}
	return t2i.GenerateImageWithControlAndSeed(
		ctx,
		prompt,
		opts.Width,
		opts.Height,
		opts.Steps,
		opts.GuidanceScale,
		opts.ControlHint,
		opts.Seed,
	)
}

// TODO: add comment
func (p *Pipeline) NewSession(ctx context.Context, opts ...pipeline.Option) (pipeline.Session[pipeline.ImageStep], error) {
	sessCtx, cancel := context.WithCancel(ctx)
	o := pipeline.DefaultOptions()
	o.Width = 512
	o.Height = 512
	o.Steps = 20
	o.GuidanceScale = 7.5
	o.Apply(opts...)
	return &DiffusionSession{
		pipe:   p,
		ctx:    sessCtx,
		cancel: cancel,
		opts:   o,
	}, nil
}

// TODO: add comment
func (p *Pipeline) Close() error {
	if p.Weights != nil {
		p.Weights.Free()
	}
	if p.ControlNet != nil {
		_ = p.ControlNet.Close()
	}
	if p.UNet != nil && p.UNet.Base != nil {
		return p.UNet.Base.Close()
	}
	return nil
}

var _ pipeline.Pipeline[pipeline.ImageStep] = (*Pipeline)(nil)
