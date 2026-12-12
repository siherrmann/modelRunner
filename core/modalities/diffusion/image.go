package diffusion

import (
	"bytes"
	"context"
	"fmt"
	"image/png"
	"slices"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// The defaults of an Image that leaves a field zero: the native resolution of
// SD 1.5 and SDXL, the steps and the guidance the pipelines were tuned with.
// FLUX takes its steps from its config and has no guidance.
const (
	SD15_SIZE        = 512
	SDXL_SIZE        = 1024
	FLUX_SIZE        = 1024
	DEFAULT_STEPS    = 20
	DEFAULT_GUIDANCE = 7.5
)

// Schedulers are the noise schedulers an SD 1.5 Image can name; "" keeps
// Euler, the scheduler the runner is built with.
var Schedulers = []string{"ddim", "euler", "dpm_solver"}

// CreateImage generates the SD 1.5 image i asks for, with the ControlNet of the
// runner when i has a control image, and returns i with PNG filled. emit (when
// not nil) hears every denoising step.
func (t2i *TextToImageRunner) CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
	if i.Scheduler != "" && !slices.Contains(Schedulers, i.Scheduler) {
		return nil, fmt.Errorf("%w: scheduler %q: want one of %v", model.ErrInvalid, i.Scheduler, Schedulers)
	}
	var hint *mediaimage.ImageTensor
	if i.ControlImage != "" {
		if t2i.ControlNet == nil {
			return nil, fmt.Errorf("%w: a control image needs a model loaded with a ControlNet", model.ErrInvalid)
		}
		var err error
		if hint, err = mediaimage.LoadImage(i.ControlImage); err != nil {
			return nil, fmt.Errorf("control image %s: %w", i.ControlImage, err)
		}
	}
	scheduler := i.Scheduler
	if scheduler == "" {
		scheduler = "euler"
	}
	t2i.SetScheduler(scheduler)
	t2i.ControlScale = i.ControlScale

	w, h := orDefault(i.Width, SD15_SIZE), orDefault(i.Height, SD15_SIZE)
	steps, guidance := orDefault(i.Steps, DEFAULT_STEPS), orDefault(i.GuidanceScale, DEFAULT_GUIDANCE)
	img, err := t2i.generate(ctx, i.Prompt, i.Negative, w, h, steps, guidance, hint, i.Seed, stepEmitter(emit, steps))
	if err != nil {
		return nil, err
	}
	return withPNG(i, img)
}

// CreateImage generates the SDXL image i asks for and returns i with PNG
// filled. Without a negative prompt the unconditional branch conditions on
// zeros, as diffusers does. emit (when not nil) hears every denoising step.
func (s *SDXLRunner) CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
	if i.Scheduler != "" || i.ControlImage != "" || i.ControlScale != nil {
		return nil, fmt.Errorf("%w: a scheduler and a ControlNet are SD 1.5 options, not SDXL ones", model.ErrInvalid)
	}
	steps := orDefault(i.Steps, DEFAULT_STEPS)
	img, err := s.GenerateSDXL(ctx, SDXLRequest{
		Prompt: i.Prompt, NegativePrompt: i.Negative, ZeroUncond: i.Negative == "",
		Width: orDefault(i.Width, SDXL_SIZE), Height: orDefault(i.Height, SDXL_SIZE),
		Steps: steps, Guidance: orDefault(i.GuidanceScale, DEFAULT_GUIDANCE), Seed: i.Seed,
		OnStep: stepEmitter(emit, steps),
	})
	if err != nil {
		return nil, err
	}
	return withPNG(i, img)
}

// CreateImage generates the FLUX image i asks for and returns i with PNG
// filled. FLUX.1-schnell is guidance-distilled: it has no guidance scale and
// no negative prompt. emit (when not nil) hears every denoising step.
func (f *FLUXRunner) CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
	if i.Negative != "" || i.GuidanceScale != 0 || i.Scheduler != "" || i.ControlImage != "" || i.ControlScale != nil {
		return nil, fmt.Errorf("%w: FLUX takes no negative prompt, guidance, scheduler or ControlNet", model.ErrInvalid)
	}
	steps := orDefault(i.Steps, f.Config.Steps)
	img, err := f.Generate(ctx, FLUXRequest{
		Prompt: i.Prompt, Width: orDefault(i.Width, FLUX_SIZE), Height: orDefault(i.Height, FLUX_SIZE),
		Steps: steps, Seed: i.Seed, OnStep: stepEmitter(emit, steps),
	})
	if err != nil {
		return nil, err
	}
	return withPNG(i, img)
}

// orDefault is v, or def when v is zero.
func orDefault[T int | float32](v, def T) T {
	if v == 0 {
		return def
	}
	return v
}

// stepEmitter is the step callback of a generation of steps steps that emits
// an ImageStep for each, or nil without emit.
func stepEmitter(emit func(model.ImageStep), steps int) func(step int) {
	if emit == nil {
		return nil
	}
	return func(step int) { emit(model.ImageStep{Step: step, Steps: steps}) }
}

// withPNG is a copy of i with the PNG encoding of img.
func withPNG(i *model.Image, img *mediaimage.ImageTensor) (*model.Image, error) {
	var b bytes.Buffer
	if err := png.Encode(&b, img.ToNRGBA()); err != nil {
		return nil, fmt.Errorf("encode png: %w", err)
	}
	out := *i
	out.PNG = b.Bytes()
	return &out, nil
}
