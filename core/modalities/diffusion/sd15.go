package diffusion

import (
	"context"
	"fmt"
	"image"
	"io"
	"math"
	"os"
	goruntime "runtime"
	"strings"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// TextToImageInput represents input parameters for Text-to-Image generation.
type TextToImageInput struct {
	Prompt        string
	Width         int
	Height        int
	Steps         int
	GuidanceScale float32
}

// TextToImageRunner orchestrates Text-to-Image (T2I) latent diffusion generation (Stable Diffusion / FLUX / DiT).
type TextToImageRunner struct {
	Base       *core.BaseModelRunner
	Scheduler  gengine.Scheduler
	VAE        *VAEDecoder2D
	CLIP       *CLIPTextEncoder
	UNet       *UNetDenoisingRunner
	LoRA       *LoRAManager
	ControlNet *ControlNetRunner
	// ControlScale overrides ControlNet.Scale for the following generations;
	// nil keeps the ControlNet's own scale.
	ControlScale           *float32
	GGUFReader             *gguf.Reader
	Provider               core.TensorFloat32Provider
	Seed                   int64
	GuidanceRescale        float32
	LastPreVAELatentStdDev float32
	LastNoiseL2Distance    float32
	MaxNoiseL2Distance     float32
}

// TODO: add comment
func NewTextToImagePipeline(platform gpuer.Platform) (*TextToImageRunner, error) {
	return NewTextToImageRunner(platform, core.OFFLOAD_RAM, false)
}

// TODO: add comment
func NewTextToImagePipelineWithModel(modelPath string, platform gpuer.Platform) (*TextToImageRunner, error) {
	return NewTextToImageRunnerWithModel(modelPath, platform, core.OFFLOAD_RAM, false)
}

// TODO: add comment
func NewTextToImageRunner(platform gpuer.Platform, offload core.OffloadStorage, verbose bool) (*TextToImageRunner, error) {
	candidates := []string{
		".cache/v1-5-pruned_Q8_0.gguf",
		"../.cache/v1-5-pruned_Q8_0.gguf",
		"../../../.cache/v1-5-pruned_Q8_0.gguf",
		".cache/segmind_tiny-sd-q4_K.gguf",
		"../.cache/segmind_tiny-sd-q4_K.gguf",
		"../../../.cache/segmind_tiny-sd-q4_K.gguf",
	}
	for _, cand := range candidates {
		if _, err := os.Stat(cand); err == nil {
			return NewTextToImageRunnerWithModel(cand, platform, offload, verbose)
		}
	}
	return NewTextToImageRunnerWithModel("", platform, offload, verbose)
}

// TODO: add comment
func NewTextToImageRunnerWithModel(modelPath string, platform gpuer.Platform, offload core.OffloadStorage, verbose bool) (*TextToImageRunner, error) {
	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return nil, err
	}

	var reader *gguf.Reader
	var stProvider core.TensorFloat32Provider

	if modelPath != "" {
		if strings.HasSuffix(modelPath, ".safetensors") {
			r, err := safetensors.ParseFileWithDirectDisk(modelPath, false)
			if err == nil {
				stProvider = r
				if verbose {
					fmt.Fprintf(os.Stderr, "[T2I] Loaded real SD model weights from %s (%d tensors)\n", modelPath, len(r.Tensors()))
				}
			}
		} else if strings.HasSuffix(modelPath, ".json") {
			m, err := safetensors.ParseIndexFile(modelPath)
			if err == nil {
				stProvider = m
				if verbose {
					fmt.Fprintf(os.Stderr, "[T2I] Loaded real SD model weights from index %s (%d tensors)\n", modelPath, len(m.TensorNames()))
				}
			}
		} else if info, err := os.Stat(modelPath); err == nil && info.IsDir() {
			m, err := safetensors.ParseDir(modelPath)
			if err == nil {
				stProvider = m
				if verbose {
					fmt.Fprintf(os.Stderr, "[T2I] Loaded real SD model weights from dir %s (%d tensors)\n", modelPath, len(m.TensorNames()))
				}
			}
		} else {
			r, err := gguf.ParseFileWithDirectDisk(modelPath, false)
			if err == nil {
				reader = r
				stProvider = r
				if verbose {
					fmt.Fprintf(os.Stderr, "[T2I] Loaded real SD model weights from %s (%d tensors)\n", modelPath, len(r.Tensors()))
				}
			}
		}
	}

	runner := &TextToImageRunner{
		Base:            base,
		Scheduler:       gengine.NewEulerDiscreteScheduler(1000, 0.00085, 0.012),
		VAE:             NewVAEConvDecoderWithProvider(base, stProvider),
		CLIP:            NewCLIPTextEncoderWithProvider(base, stProvider),
		UNet:            NewUNetDenoisingRunnerWithProvider(base, stProvider),
		GGUFReader:      reader,
		Provider:        stProvider,
		GuidanceRescale: 0.0,
	}
	if runner.CLIP != nil {
		runner.CLIP.ModelPath = modelPath
	}
	if runner.UNet != nil && runner.UNet.Stream != nil {
		if runner.CLIP != nil {
			runner.CLIP.Stream = runner.UNet.Stream
		}
		if runner.VAE != nil {
			runner.VAE.Stream = runner.UNet.Stream
		}
	}
	return runner, nil
}

// TODO: add comment
func (t2i *TextToImageRunner) SetVocabularyFiles(vocabPath, mergesPath string) {
	if t2i.CLIP != nil {
		t2i.CLIP.SetVocabularyFiles(vocabPath, mergesPath)
	}
}

// TODO: add comment
func (t2i *TextToImageRunner) SetScheduler(schedulerType string) {
	switch schedulerType {
	case "euler":
		t2i.Scheduler = gengine.NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
	case "dpm_solver":
		t2i.Scheduler = gengine.NewDPMSolverMultistepScheduler(1000, 0.00085, 0.012)
	default:
		t2i.Scheduler = gengine.NewDDIMScheduler(1000, 0.00085, 0.012)
	}
}

// TODO: add comment
func (t2i *TextToImageRunner) SetGuidanceRescale(scale float32) {
	t2i.GuidanceRescale = scale
}

// TODO: add comment
func (t2i *TextToImageRunner) AttachLoRA(lora *LoRAManager) {
	t2i.LoRA = lora
}

// TODO: add comment
func (t2i *TextToImageRunner) AttachControlNet(cnet *ControlNetRunner) {
	t2i.ControlNet = cnet
}

// SetAdapter loads the low-rank adapter at path (kohya or diffusers/peft
// safetensors) and merges it, scaled by scale (0 = 1), into the U-Net and
// text-encoder weights on the GPU. An adapter loaded before is removed first,
// so this is also how the adapter is replaced; an empty path only removes it,
// restoring the original weights exactly.
func (t2i *TextToImageRunner) SetAdapter(path string, scale float32) error {
	if t2i.UNet == nil {
		return fmt.Errorf("LoRA: UNet uninitialized")
	}
	if err := t2i.UnloadLoRA(); err != nil {
		return err
	}
	if path == "" {
		return nil
	}
	if scale == 0 {
		scale = 1
	}
	m := NewLoRAManager(0, scale)
	if err := m.LoadLoRAFile(path); err != nil {
		return err
	}
	if err := m.Apply(t2i.UNet, t2i.CLIP); err != nil {
		return fmt.Errorf("LoRA %s: %w", path, err)
	}
	t2i.LoRA = m
	return nil
}

// SetLoRAScale changes the scale of the attached LoRA by merging it again at the
// new scale (the old merge is undone exactly first). Scale 0 leaves the model
// unmodified.
func (t2i *TextToImageRunner) SetLoRAScale(scale float32) error {
	if t2i.LoRA == nil {
		return fmt.Errorf("LoRA: no adapter attached")
	}
	t2i.LoRA.Multiplier = scale
	return t2i.LoRA.Apply(t2i.UNet, t2i.CLIP)
}

// UnloadLoRA removes the attached LoRA, restoring the original weights.
func (t2i *TextToImageRunner) UnloadLoRA() error {
	if t2i.LoRA == nil {
		return nil
	}
	err := t2i.LoRA.Remove()
	t2i.LoRA = nil
	return err
}

// LoadControlNet opens the diffusers ControlNet checkpoint at path (a
// .safetensors file or a directory) and attaches it with the given conditioning
// scale. Generations that pass a control image then run it.
func (t2i *TextToImageRunner) LoadControlNet(path string, scale float32) error {
	cn, err := LoadControlNet(t2i.Base, path)
	if err != nil {
		return err
	}
	cn.Scale = scale
	t2i.ControlNet = cn
	return nil
}

// setupControl prepares the ControlNet for one generation: it resizes the
// control image to 8x the latent size, uploads it and switches the U-Net's
// ControlNet on. It returns the device image buffer (nil when no ControlNet runs
// -- no image, nothing attached, or scale 0) which the caller frees after
// calling UNet.SetControl(nil, ...).
func (t2i *TextToImageRunner) setupControl(controlHint *mediaimage.ImageTensor, latentH, latentW int) (backend.DevicePtr, error) {
	cn := t2i.ControlNet
	if cn == nil {
		if controlHint != nil {
			fmt.Fprintln(os.Stderr, "[T2I] control image ignored: no ControlNet attached")
		}
		return nil, nil
	}
	scale := cn.Scale
	if t2i.ControlScale != nil {
		scale = *t2i.ControlScale
	}
	if scale == 0 {
		return nil, nil
	}
	if controlHint == nil {
		return nil, fmt.Errorf("a ControlNet is attached but no control image was given")
	}
	hint, err := PrepareControlHint(controlHint, latentW*8, latentH*8)
	if err != nil {
		return nil, err
	}
	dHint, err := t2i.UNet.AllocBufForTest(int64(len(hint.Data)) * 4)
	if err != nil || dHint == nil {
		return nil, fmt.Errorf("alloc control image failed: %v", err)
	}
	if err := t2i.UNet.Driver.MemcpyH2D(dHint, core.Float32ToBytes(hint.Data)); err != nil {
		t2i.UNet.FreeBufForTest(dHint)
		return nil, fmt.Errorf("upload control image: %w", err)
	}
	t2i.UNet.SetControl(cn, scale, dHint, latentH*8, latentW*8)
	return dHint, nil
}

// TODO: add comment
func (t2i *TextToImageRunner) GenerateImage(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32) (*mediaimage.ImageTensor, error) {
	return t2i.GenerateImageWithControl(ctx, prompt, width, height, steps, guidanceScale, nil)
}

// TODO: add comment
func (t2i *TextToImageRunner) GenerateImageWithSeed(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32, seed int64) (*mediaimage.ImageTensor, error) {
	return t2i.GenerateImageWithControlAndSeed(ctx, prompt, width, height, steps, guidanceScale, nil, seed)
}

// TODO: add comment
func (t2i *TextToImageRunner) GenerateImageWithControl(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32, controlHint *mediaimage.ImageTensor) (*mediaimage.ImageTensor, error) {
	return t2i.GenerateImageWithControlAndSeed(ctx, prompt, width, height, steps, guidanceScale, controlHint, t2i.Seed)
}

// runDenoisingLoopGPU encodes prompt and negative and runs the denoising loop on
// the device, calling onStep (when not nil) with the number of every step done.
// It returns the denoised latents, their size and the cleanup that frees them.
func (t2i *TextToImageRunner) runDenoisingLoopGPU(ctx context.Context, prompt, negative string, width, height, steps int, guidanceScale float32, controlHint *mediaimage.ImageTensor, seed int64, onStep func(step int)) (backend.DevicePtr, int, int, func(), error) {
	if t2i.UNet == nil {
		return nil, 0, 0, nil, fmt.Errorf("UNet uninitialized")
	}
	if t2i.CLIP == nil {
		return nil, 0, 0, nil, fmt.Errorf("CLIP uninitialized")
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()

	latentH := height / 8
	latentW := width / 8
	if latentH < 1 {
		latentH = 1
	}
	if latentW < 1 {
		latentW = 1
	}
	latentChannels := 4
	latentElements := latentChannels * latentH * latentW

	clipStart := time.Now()
	dTextCond, dTextUncond, errText := t2i.CLIP.EncodePromptPair(prompt, negative)
	if errText != nil {
		// A prompt that cannot be encoded (for example no CLIP vocabulary) must stop the
		// generation: substituting zero embeddings would silently draw an unrelated image.
		return nil, 0, 0, nil, fmt.Errorf("text conditioning failed: %w", errText)
	}
	if dTextCond == nil {
		return nil, 0, 0, nil, fmt.Errorf("text conditioning failed: the text encoder returned no embedding")
	}
	if t2i.CLIP.Stream != nil {
		_ = t2i.CLIP.Driver.CommitDeferred(t2i.CLIP.Stream)
	}
	if t2i.Base != nil && t2i.Base.Verbose {
		fmt.Fprintf(os.Stderr, "[timing] CLIP EncodePromptPair: %v\n", time.Since(clipStart))
	}

	timesteps := t2i.Scheduler.SetTimesteps(steps)
	initNoiseSigma := t2i.Scheduler.InitNoiseSigma()

	dLatentsA, errL1 := t2i.UNet.AllocBufForTest(int64(latentElements * 4))
	if errL1 != nil || dLatentsA == nil {
		return nil, 0, 0, nil, fmt.Errorf("alloc dLatentsA failed: %v", errL1)
	}

	latents := GenerateGaussianNoise(latentElements, seed)
	if initNoiseSigma != 1.0 {
		for i := range latents {
			latents[i] *= initNoiseSigma
		}
	}
	_ = t2i.UNet.Driver.MemcpyH2D(dLatentsA, core.Float32ToBytes(latents))

	dLatentsB, errL2 := t2i.UNet.AllocBufForTest(int64(latentElements * 4))
	if errL2 != nil || dLatentsB == nil {
		t2i.UNet.FreeBufForTest(dLatentsA)
		return nil, 0, 0, nil, fmt.Errorf("alloc dLatentsB failed: %v", errL2)
	}

	dScaledScratch, errScaleAlloc := t2i.UNet.AllocBufForTest(int64(latentElements * 4))
	if errScaleAlloc != nil || dScaledScratch == nil {
		t2i.UNet.FreeBufForTest(dLatentsA)
		t2i.UNet.FreeBufForTest(dLatentsB)
		return nil, 0, 0, nil, fmt.Errorf("alloc dScaledScratch failed: %v", errScaleAlloc)
	}

	dNoiseScratch, _ := t2i.UNet.AllocBufForTest(int64(latentElements * 4))

	var dHint backend.DevicePtr
	cleanup := func() {
		if dHint != nil {
			t2i.UNet.SetControl(nil, 0, nil, 0, 0)
			t2i.UNet.FreeBufForTest(dHint)
			dHint = nil
		}
		if dTextCond != nil {
			t2i.UNet.FreeBufForTest(dTextCond)
		}
		if dTextUncond != nil {
			t2i.UNet.FreeBufForTest(dTextUncond)
		}
		t2i.UNet.FreeBufForTest(dLatentsA)
		t2i.UNet.FreeBufForTest(dLatentsB)
		t2i.UNet.FreeBufForTest(dScaledScratch)
		if dNoiseScratch != nil {
			t2i.UNet.FreeBufForTest(dNoiseScratch)
		}
	}

	dHint, errHint := t2i.setupControl(controlHint, latentH, latentW)
	if errHint != nil {
		cleanup()
		return nil, 0, 0, nil, errHint
	}

	ctxDriver := backend.DriverContext{Driver: t2i.UNet.Driver, Stream: t2i.UNet.Stream}
	currLatents := dLatentsA
	nextLatents := dLatentsB

	for i, t := range timesteps {
		stepStart := time.Now()
		if ctx != nil {
			select {
			case <-ctx.Done():
				cleanup()
				return nil, 0, 0, nil, ctx.Err()
			default:
			}
		}

		// The collapse guard reads the latents back every step (D2H + float64 loop); a device reduction would replace it.
		stdDev := computeGPUStdDev(t2i.UNet.Driver, currLatents, latentElements)
		if t2i.Base != nil && t2i.Base.Verbose {
			fmt.Fprintf(os.Stderr, "[Step %2d] t=%3d | Raw Latents StdDev: %.4f\n", i, t, stdDev)
		}
		if stdDev < 0.05 || math.IsNaN(float64(stdDev)) {
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("Raw Latents StdDev collapsed to %.4f at step %d", stdDev, i)
		}

		dScaledLatents, errScale := t2i.Scheduler.ScaleModelInputDev(t2i.UNet.Engine, ctxDriver, currLatents, dScaledScratch, latentElements, t)
		if errScale != nil {
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("ScaleModelInputDev failed at step %d: %v", i, errScale)
		}

		tFloat := float64(t)
		if floats := t2i.Scheduler.GetTimestepsFloat(); len(floats) > i {
			tFloat = floats[i]
		}

		dNoiseCond, errCond := t2i.UNet.PredictNoiseDevFloat(dScaledLatents, tFloat, dTextCond, nil, latentChannels, latentH, latentW)
		if errCond != nil || dNoiseCond == nil {
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("PredictNoiseDev cond failed at step %d: %w", i, errCond)
		}

		dNoiseUncond, errUncond := t2i.UNet.PredictNoiseDevFloat(dScaledLatents, tFloat, dTextUncond, nil, latentChannels, latentH, latentW)
		if errUncond != nil || dNoiseUncond == nil {
			t2i.UNet.FreeBufForTest(dNoiseCond)
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("PredictNoiseDev uncond failed at step %d: %w", i, errUncond)
		}
		var dNoiseCFG backend.DevicePtr
		var errCFG error
		if t2i.GuidanceRescale > 0 {
			dNoiseCFG, errCFG = t2i.UNet.ApplyCFGGuidanceRescaled(dNoiseCond, dNoiseUncond, latentElements, guidanceScale, t2i.GuidanceRescale)
		} else {
			dNoiseCFG, errCFG = t2i.UNet.ApplyCFG(dNoiseCond, dNoiseUncond, latentElements, guidanceScale)
		}
		t2i.UNet.FreeBufForTest(dNoiseCond)
		t2i.UNet.FreeBufForTest(dNoiseUncond)
		if errCFG != nil {
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("ApplyCFG failed at step %d: %v", i, errCFG)
		}

		errStep := t2i.Scheduler.StepAncestralGPU(t2i.UNet.Engine, ctxDriver, dNoiseCFG, currLatents, nextLatents, nil, latentElements, i)
		t2i.UNet.FreeBufForTest(dNoiseCFG)
		if errStep != nil {
			cleanup()
			return nil, 0, 0, nil, fmt.Errorf("StepGPU failed step %d: %v", i, errStep)
		}

		currLatents, nextLatents = nextLatents, currLatents
		if t2i.Base != nil && t2i.Base.Verbose {
			fmt.Fprintf(os.Stderr, "[timing] step %d total: %v\n", i, time.Since(stepStart))
		}
		if onStep != nil {
			onStep(i + 1)
		}
	}

	if t2i.UNet.Driver != nil && t2i.UNet.Stream != nil {
		_ = t2i.UNet.Driver.CommitDeferred(t2i.UNet.Stream)
	}

	if t2i.UNet.Driver != nil {
		buf := make([]byte, latentElements*4)
		if err := t2i.UNet.Driver.MemcpyD2H(buf, currLatents); err == nil {
			slice := core.BytesToFloat32(buf)
			var sum float64
			for _, v := range slice {
				sum += float64(v)
			}
			mean := sum / float64(len(slice))
			var sumSq float64
			for _, v := range slice {
				d := float64(v) - mean
				sumSq += d * d
			}
			t2i.LastPreVAELatentStdDev = float32(math.Sqrt(sumSq / float64(len(slice))))
			if t2i.Base != nil && t2i.Base.Verbose {
				fmt.Fprintf(os.Stderr, "[Denoising Complete] Pre-VAE Latent StdDev: %.4f | Latent Dimensions: 4x%dx%d\n", t2i.LastPreVAELatentStdDev, latentH, latentW)
			}
		}
	}
	return currLatents, latentH, latentW, cleanup, nil
}

// TODO: add comment
func (t2i *TextToImageRunner) GenerateImageWithCustomNoise(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32, customNoise []float32) (*mediaimage.ImageTensor, error) {
	if t2i.UNet == nil || t2i.CLIP == nil || t2i.VAE == nil {
		return nil, fmt.Errorf("UNet, CLIP or VAE uninitialized")
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()

	latentH := height / 8
	latentW := width / 8
	latentChannels := 4
	latentElements := latentChannels * latentH * latentW

	dTextCond, dTextUncond, errText := t2i.CLIP.EncodePromptPair(prompt, "")
	if errText != nil {
		return nil, fmt.Errorf("text conditioning failed: %w", errText)
	}
	timesteps := t2i.Scheduler.SetTimesteps(steps)
	initNoiseSigma := t2i.Scheduler.InitNoiseSigma()

	latents := make([]float32, latentElements)
	if len(customNoise) == latentElements {
		copy(latents, customNoise)
	} else {
		latents = GenerateGaussianNoise(latentElements, 42)
	}
	for i := range latents {
		latents[i] *= initNoiseSigma
	}

	dLatentsA, _ := t2i.UNet.AllocBufForTest(int64(latentElements * 4))
	_ = t2i.UNet.Driver.MemcpyH2D(dLatentsA, core.Float32ToBytes(latents))
	dLatentsB, _ := t2i.UNet.AllocBufForTest(int64(latentElements * 4))
	dScaledScratch, _ := t2i.UNet.AllocBufForTest(int64(latentElements * 4))

	cleanup := func() {
		if dTextCond != nil {
			t2i.UNet.FreeBufForTest(dTextCond)
		}
		if dTextUncond != nil {
			t2i.UNet.FreeBufForTest(dTextUncond)
		}
		t2i.UNet.FreeBufForTest(dLatentsA)
		t2i.UNet.FreeBufForTest(dLatentsB)
		t2i.UNet.FreeBufForTest(dScaledScratch)
	}
	defer cleanup()

	ctxDriver := backend.DriverContext{Driver: t2i.UNet.Driver, Stream: t2i.UNet.Stream}
	currLatents := dLatentsA
	nextLatents := dLatentsB

	for i := range timesteps {
		if ctx != nil {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
		}
		dScaledLatents, errScale := t2i.Scheduler.ScaleModelInputDev(t2i.UNet.Engine, ctxDriver, currLatents, dScaledScratch, latentElements, timesteps[i])
		if errScale != nil {
			return nil, fmt.Errorf("ScaleModelInputDev failed at step %d: %w", i, errScale)
		}
		tFloat := float64(timesteps[i])
		if floats := t2i.Scheduler.GetTimestepsFloat(); len(floats) > i {
			tFloat = floats[i]
		}
		dNoiseCond, errCond := t2i.UNet.PredictNoiseDevFloat(dScaledLatents, tFloat, dTextCond, nil, latentChannels, latentH, latentW)
		if errCond != nil || dNoiseCond == nil {
			return nil, fmt.Errorf("PredictNoiseDev cond failed at step %d: %w", i, errCond)
		}
		dNoiseUncond, errUncond := t2i.UNet.PredictNoiseDevFloat(dScaledLatents, tFloat, dTextUncond, nil, latentChannels, latentH, latentW)
		if errUncond != nil || dNoiseUncond == nil {
			t2i.UNet.FreeBufForTest(dNoiseCond)
			return nil, fmt.Errorf("PredictNoiseDev uncond failed at step %d: %w", i, errUncond)
		}
		dNoiseCFG, errCFG := t2i.UNet.ApplyCFG(dNoiseCond, dNoiseUncond, latentElements, guidanceScale)
		t2i.UNet.FreeBufForTest(dNoiseCond)
		t2i.UNet.FreeBufForTest(dNoiseUncond)
		if errCFG != nil {
			return nil, fmt.Errorf("ApplyCFG failed at step %d: %w", i, errCFG)
		}
		errStep := t2i.Scheduler.StepAncestralGPU(t2i.UNet.Engine, ctxDriver, dNoiseCFG, currLatents, nextLatents, nil, latentElements, i)
		t2i.UNet.FreeBufForTest(dNoiseCFG)
		if errStep != nil {
			return nil, fmt.Errorf("StepGPU failed at step %d: %w", i, errStep)
		}
		currLatents, nextLatents = nextLatents, currLatents
	}

	dNormRGB, errDecode := t2i.VAE.DecodeLatentsDev(ctx, currLatents, latentH, latentW)
	if errDecode != nil || dNormRGB == nil {
		return nil, fmt.Errorf("DecodeLatentsDev failed: %v", errDecode)
	}
	defer t2i.VAE.FreeBufForTest(dNormRGB)
	if t2i.VAE.Stream != nil {
		_ = t2i.VAE.Driver.CommitDeferred(t2i.VAE.Stream)
	}

	rgbBytes := make([]byte, 3*height*width*4)
	_ = t2i.VAE.Driver.MemcpyD2H(rgbBytes, dNormRGB)
	return &mediaimage.ImageTensor{
		Data:     core.BytesToFloat32(rgbBytes),
		Height:   height,
		Width:    width,
		Channels: 3,
	}, nil
}

// GenerateImageWithControlAndSeed generates the image of prompt with an empty
// negative prompt, the ControlNet run on controlHint when one is attached.
func (t2i *TextToImageRunner) GenerateImageWithControlAndSeed(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32, controlHint *mediaimage.ImageTensor, seed int64) (*mediaimage.ImageTensor, error) {
	return t2i.generate(ctx, prompt, "", width, height, steps, guidanceScale, controlHint, seed, nil)
}

// generate denoises and decodes one image, calling onStep (when not nil) after
// every denoising step.
func (t2i *TextToImageRunner) generate(ctx context.Context, prompt, negative string, width, height, steps int, guidanceScale float32, controlHint *mediaimage.ImageTensor, seed int64, onStep func(step int)) (*mediaimage.ImageTensor, error) {
	denoiseStart := time.Now()
	currLatents, latentH, latentW, cleanup, err := t2i.runDenoisingLoopGPU(ctx, prompt, negative, width, height, steps, guidanceScale, controlHint, seed, onStep)
	if err != nil {
		return nil, err
	}
	defer cleanup()
	if t2i.Base != nil && t2i.Base.Verbose {
		fmt.Fprintf(os.Stderr, "[timing] runDenoisingLoopGPU (CLIP + %d denoise steps): %v\n", steps, time.Since(denoiseStart))
	}

	vaeStart := time.Now()
	dNormRGB, errDecode := t2i.VAE.DecodeLatentsDev(ctx, currLatents, latentH, latentW)
	if errDecode != nil || dNormRGB == nil {
		return nil, fmt.Errorf("DecodeLatentsDev failed: %v", errDecode)
	}
	defer t2i.VAE.FreeBufForTest(dNormRGB)
	if t2i.Base != nil && t2i.Base.Verbose {
		fmt.Fprintf(os.Stderr, "[timing] VAE DecodeLatentsDev: %v\n", time.Since(vaeStart))
	}

	if t2i.VAE.Driver != nil && t2i.VAE.Stream != nil {
		_ = t2i.VAE.Driver.CommitDeferred(t2i.VAE.Stream)
	}

	rgbBytes := make([]byte, 3*height*width*4)
	if err := t2i.VAE.Driver.MemcpyD2H(rgbBytes, dNormRGB); err != nil {
		return nil, fmt.Errorf("DecodeLatents MemcpyD2H failed: %v", err)
	}
	decodedRGB := core.BytesToFloat32(rgbBytes)

	return &mediaimage.ImageTensor{
		Data:     decodedRGB,
		Height:   height,
		Width:    width,
		Channels: 3,
	}, nil
}

// TODO: add comment
func (t2i *TextToImageRunner) GenerateLatentsWithSeed(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32, seed int64) ([]float32, int, int, error) {
	currLatents, latentH, latentW, cleanup, err := t2i.runDenoisingLoopGPU(ctx, prompt, "", width, height, steps, guidanceScale, nil, seed, nil)
	if err != nil {
		return nil, 0, 0, err
	}
	defer cleanup()

	latentElements := 4 * latentH * latentW
	outBytes := make([]byte, latentElements*4)
	if err := t2i.UNet.Driver.MemcpyD2H(outBytes, currLatents); err != nil {
		return nil, 0, 0, fmt.Errorf("MemcpyD2H latents failed: %v", err)
	}

	return core.BytesToFloat32(outBytes), latentH, latentW, nil
}

// TODO: add comment
func (t2i *TextToImageRunner) ExportToRGBA(tensor *mediaimage.ImageTensor) *image.RGBA {
	if tensor == nil || tensor.Width <= 0 || tensor.Height <= 0 {
		return image.NewRGBA(image.Rect(0, 0, 512, 512))
	}
	img := image.NewRGBA(image.Rect(0, 0, tensor.Width, tensor.Height))
	hw := tensor.Height * tensor.Width

	for y := 0; y < tensor.Height; y++ {
		for x := 0; x < tensor.Width; x++ {
			idx := y*tensor.Width + x
			vR := tensor.Data[0*hw+idx]
			vG := tensor.Data[1*hw+idx]
			vB := tensor.Data[2*hw+idx]

			r := uint8(mediaimage.ClampFloat(vR*255.0, 0.0, 255.0))
			g := uint8(mediaimage.ClampFloat(vG*255.0, 0.0, 255.0))
			b := uint8(mediaimage.ClampFloat(vB*255.0, 0.0, 255.0))

			offset := (y*tensor.Width + x) * 4
			img.Pix[offset+0] = r
			img.Pix[offset+1] = g
			img.Pix[offset+2] = b
			img.Pix[offset+3] = 255
		}
	}

	return img
}

// Close releases the base runner and the memory-mapped model files (the weight
// provider and the GGUF reader), so the model file is unlocked afterwards.
// The compiled programs hold packed copies of the weights and their activation
// pools: without releasing them every generation leaves gigabytes resident.
func (t2i *TextToImageRunner) Close() error {
	var firstErr error
	if t2i.UNet != nil {
		firstErr = t2i.UNet.Close()
	}
	if t2i.VAE != nil {
		if err := t2i.VAE.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if t2i.CLIP != nil {
		if err := t2i.CLIP.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if t2i.ControlNet != nil {
		if err := t2i.ControlNet.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if t2i.Base != nil {
		if err := t2i.Base.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		// the runner created its own device context: Gpuer.Close returns it and empties the Gpuer (a second Close does nothing)
		if t2i.Base.Gpuer != nil {
			if err := t2i.Base.Gpuer.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	if c, ok := t2i.Provider.(io.Closer); ok && c != nil {
		if err := c.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	// The GGUF reader is normally the same object as Provider; closing is idempotent.
	if t2i.GGUFReader != nil {
		if err := t2i.GGUFReader.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// TODO: add comment
func (t2i *TextToImageRunner) Run(ctx context.Context, input any) (any, error) {
	promptStr := "a beautiful waterfall"
	width := 64
	height := 64
	steps := 1
	var guidance float32 = 7.5

	if pInput, ok := input.(TextToImageInput); ok {
		promptStr = pInput.Prompt
		if pInput.Width > 0 {
			width = pInput.Width
		}
		if pInput.Height > 0 {
			height = pInput.Height
		}
		if pInput.Steps > 0 {
			steps = pInput.Steps
		}
		if pInput.GuidanceScale > 0 {
			guidance = pInput.GuidanceScale
		}
	} else if pMap, ok := input.(map[string]any); ok {
		if p, ok := pMap["prompt"].(string); ok {
			promptStr = p
		}
		if w, ok := mapInt(pMap["width"]); ok && w > 0 {
			width = w
		}
		if h, ok := mapInt(pMap["height"]); ok && h > 0 {
			height = h
		}
		if s, ok := mapInt(pMap["steps"]); ok && s > 0 {
			steps = s
		}
		if g, ok := mapFloat(pMap["guidance_scale"]); ok && g > 0 {
			guidance = float32(g)
		}
	}

	tensor, err := t2i.GenerateImage(ctx, promptStr, width, height, steps, guidance)
	if err != nil {
		return nil, err
	}
	return t2i.ExportToRGBA(tensor), nil
}

// computeGPUStdDev is the standard deviation of a device buffer, read back to the host.
func computeGPUStdDev(driver backend.GPUDriver, dPtr backend.DevicePtr, numElements int) float32 {
	if driver == nil || dPtr == nil || numElements <= 0 {
		return 0
	}
	buf := make([]byte, numElements*4)
	if err := driver.MemcpyD2H(buf, dPtr); err != nil {
		return 0
	}
	slice := core.BytesToFloat32(buf)
	var sum float64
	for _, v := range slice {
		sum += float64(v)
	}
	mean := sum / float64(len(slice))
	var sumSq float64
	for _, v := range slice {
		d := float64(v) - mean
		sumSq += d * d
	}
	return float32(math.Sqrt(sumSq / float64(len(slice))))
}

// mapFloat reads a number from a loosely typed input map; JSON decoding
// produces float64, Go callers tend to pass int.
func mapFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case int:
		return float64(n), true
	case int32:
		return float64(n), true
	case int64:
		return float64(n), true
	case float32:
		return float64(n), true
	case float64:
		return n, true
	}
	return 0, false
}

func mapInt(v any) (int, bool) {
	f, ok := mapFloat(v)
	return int(f), ok
}
