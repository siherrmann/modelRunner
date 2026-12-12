package diffusion

import (
	"context"

	"github.com/siherrmann/gpuer"
	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/media/image"
)

const (
	SCHEDULER_DDIM          = gengine.SCHEDULER_DDIM          // TODO: add info
	SCHEDULER_EULER         = gengine.SCHEDULER_EULER         // TODO: add info
	SCHEDULER_DPM_SOLVER    = gengine.SCHEDULER_DPM_SOLVER    // TODO: add info
	SCHEDULER_FLOW_MATCHING = gengine.SCHEDULER_FLOW_MATCHING // TODO: add info
)

// DiffusionEngine is the unified orchestrator for multi-modal latent diffusion pipelines (SD 1.5, SDXL, FLUX).
type DiffusionEngine struct {
	Base       *core.BaseModelRunner
	Scheduler  gengine.Scheduler
	VAE        *VAEDecoder2D
	CLIP1      *CLIPTextEncoder
	CLIP2      *CLIPTextEncoder
	UNet       *UNetDenoisingRunner
	LoRA       *LoRAManager
	ControlNet *ControlNetRunner
	GGUFReader *gguf.Reader
}

// Scheduler aliases gpuer/engine.Scheduler for backward compatibility.
type Scheduler = gengine.Scheduler
type NoiseScheduler = gengine.NoiseScheduler
type SchedulerType = gengine.SchedulerType

var (
	NewNoiseScheduler              = gengine.NewNoiseScheduler
	NewDDIMScheduler               = gengine.NewDDIMScheduler
	NewEulerDiscreteScheduler      = gengine.NewEulerDiscreteScheduler
	NewDPMSolverMultistepScheduler = gengine.NewDPMSolverMultistepScheduler
)

// TODO: add comment
func NewDiffusionEngine(platform gpuer.Platform, offload core.OffloadStorage, verbose bool, reader *gguf.Reader) (*DiffusionEngine, error) {
	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return nil, err
	}

	return &DiffusionEngine{
		Base:       base,
		Scheduler:  gengine.NewEulerDiscreteScheduler(1000, 0.00085, 0.012),
		VAE:        NewVAEConvDecoder(base, reader),
		CLIP1:      NewCLIPTextEncoder(base, reader),
		UNet:       NewUNetDenoisingRunner(base, reader),
		GGUFReader: reader,
	}, nil
}

// TODO: add comment
func (e *DiffusionEngine) SetScheduler(schedulerType string) {
	switch schedulerType {
	case "euler":
		e.Scheduler = gengine.NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
	case "dpm_solver":
		e.Scheduler = gengine.NewDPMSolverMultistepScheduler(1000, 0.00085, 0.012)
	default:
		e.Scheduler = gengine.NewDDIMScheduler(1000, 0.00085, 0.012)
	}
}

// TODO: add comment
func (e *DiffusionEngine) AttachLoRA(lora *LoRAManager) {
	e.LoRA = lora
}

// TODO: add comment
func (e *DiffusionEngine) AttachControlNet(cnet *ControlNetRunner) {
	e.ControlNet = cnet
}

// TODO: add comment
func (e *DiffusionEngine) GenerateImage(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32) (*image.ImageTensor, error) {
	t2i := &TextToImageRunner{
		Base:       e.Base,
		Scheduler:  e.Scheduler,
		VAE:        e.VAE,
		CLIP:       e.CLIP1,
		UNet:       e.UNet,
		LoRA:       e.LoRA,
		ControlNet: e.ControlNet,
		GGUFReader: e.GGUFReader,
	}
	return t2i.GenerateImage(ctx, prompt, width, height, steps, guidanceScale)
}
