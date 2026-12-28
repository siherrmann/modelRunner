package diffusion

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	goruntime "runtime"
	"sort"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/image"
)

// FLUXRunner generates images with FLUX.1-schnell: the T5-XXL encoder (GGUF) and
// CLIP ViT-L/14 give the text conditioning, the MM-DiT transformer (GGUF, Q4_0)
// denoises 2x2-packed 16-channel latents with four flow-matching Euler steps, and
// the 16-channel VAE decodes them.
//
// Every stage runs as a compiled graph. The components never share the device:
// the T5 encoder and CLIP are released once the prompt is encoded, and the
// transformer is released before the VAE decodes, so the peak is the largest
// single stage (the quantised transformer) plus its activations.
//
// Host-side work is limited to what a weight loader does: tokenisation, constant
// tables (rotary positions, sinusoids, schedule, T5 relative position buckets)
// and the initial noise (math/rand, as in the other pipelines).
type FLUXRunner struct {
	Base   *core.BaseModelRunner
	Config FluxConfig
	CLIP   *CLIPTextEncoder
	T5     *T5TextEncoder
	MMDiT  *MMDiTDenoiser
	VAE    *VAEDecoder2D

	closers []io.Closer
}

// FLUXRequest is one FLUX generation.
type FLUXRequest struct {
	Prompt string
	// Width and Height are multiples of 16 (the VAE downsamples 8x, the transformer packs 2x2).
	Width, Height int
	// Steps is the number of denoising steps (0 selects the config default, 4 for schnell).
	Steps int
	Seed  int64
	// OnStep, when not nil, is called with the number of every denoising step done.
	OnStep func(step int)
}

// FluxFiles locates the checkpoint files of a FLUX folder.
type FluxFiles struct {
	// Transformer and T5 are the GGUF files of the transformer and the T5 encoder.
	Transformer, T5 string
	// CLIP and VAE are the safetensors files of the text encoder and the VAE.
	CLIP, VAE string
}

// findGGUF returns the single .gguf file matching one of the patterns.
func findGGUF(dir string, patterns ...string) (string, error) {
	var found []string
	for _, p := range patterns {
		m, _ := filepath.Glob(filepath.Join(dir, p))
		found = append(found, m...)
	}
	sort.Strings(found)
	switch len(found) {
	case 0:
		return "", fmt.Errorf("no GGUF file matching %v in %s", patterns, dir)
	case 1:
		return found[0], nil
	}
	return "", fmt.Errorf("%d GGUF files match %v in %s (%v): keep exactly one", len(found), patterns, dir, found)
}

// LocateFluxFiles finds the checkpoint files of a diffusers-style FLUX folder: the
// GGUF files live in transformer/ and text_encoder_2/ (or both in gguf/), the
// text encoder and VAE are the diffusers safetensors files.
func LocateFluxFiles(dir string) (FluxFiles, error) {
	var f FluxFiles
	var err error
	if f.Transformer, err = findGGUF(dir, "transformer/*.gguf", "gguf/flux*.gguf"); err != nil {
		return f, fmt.Errorf("flux transformer: %w", err)
	}
	if f.T5, err = findGGUF(dir, "text_encoder_2/*.gguf", "gguf/t5*.gguf"); err != nil {
		return f, fmt.Errorf("flux t5 encoder: %w", err)
	}
	f.CLIP = filepath.Join(dir, "text_encoder", "model.safetensors")
	f.VAE = filepath.Join(dir, "vae", "diffusion_pytorch_model.safetensors")
	for _, p := range []string{f.CLIP, f.VAE, filepath.Join(dir, "tokenizer_2", "spiece.model")} {
		if st, serr := os.Stat(p); serr != nil || st.IsDir() {
			return f, fmt.Errorf("flux: missing %s", p)
		}
	}
	return f, nil
}

// IsFluxFolder reports whether dir is a diffusers FLUX folder (its model_index.json describes a FluxPipeline).
func IsFluxFolder(dir string) bool {
	var index sdxlIndexJSON
	if err := readJSONFile(filepath.Join(dir, "model_index.json"), &index); err != nil {
		return false
	}
	return index.Class == "FluxPipeline"
}

// LoadFLUXRunner loads a FLUX.1 folder (see LocateFluxFiles). The weights stay on
// disk until a stage runs; the compiled stages upload them straight into their
// device pools.
func LoadFLUXRunner(dir string, platform gpuer.Platform, offload core.OffloadStorage, verbose bool) (*FLUXRunner, error) {
	cfg, err := LoadFluxConfig(dir)
	if err != nil {
		return nil, err
	}
	files, err := LocateFluxFiles(dir)
	if err != nil {
		return nil, err
	}
	var closers []io.Closer
	fail := func(e error) (*FLUXRunner, error) {
		for _, c := range closers {
			_ = c.Close()
		}
		return nil, e
	}
	rDiT, err := gguf.ParseFileWithDirectDisk(files.Transformer, false)
	if err != nil {
		return fail(fmt.Errorf("flux transformer %s: %w", files.Transformer, err))
	}
	closers = append(closers, rDiT)
	if arch, _ := rDiT.GetMetadataString("general.architecture"); arch != "flux" {
		return fail(fmt.Errorf("flux transformer %s: architecture %q, want flux", files.Transformer, arch))
	}
	rT5, err := gguf.ParseFileWithDirectDisk(files.T5, false)
	if err != nil {
		return fail(fmt.Errorf("flux t5 encoder %s: %w", files.T5, err))
	}
	closers = append(closers, rT5)
	rCLIP, err := safetensors.ParseFileWithDirectDisk(files.CLIP, false)
	if err != nil {
		return fail(fmt.Errorf("flux clip %s: %w", files.CLIP, err))
	}
	closers = append(closers, rCLIP)
	rVAE, err := safetensors.ParseFileWithDirectDisk(files.VAE, false)
	if err != nil {
		return fail(fmt.Errorf("flux vae %s: %w", files.VAE, err))
	}
	closers = append(closers, rVAE)

	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return fail(err)
	}
	t5, err := NewT5TextEncoder(base, rT5, cfg.TextLen)
	if err != nil {
		return fail(err)
	}
	t5.SetTokenizerFile(filepath.Join(dir, "tokenizer_2", "spiece.model"))
	if t5.Config.Spec.Dim != cfg.Spec.JointDim {
		return fail(fmt.Errorf("flux: t5 width %d does not match the transformer joint_attention_dim %d", t5.Config.Spec.Dim, cfg.Spec.JointDim))
	}

	vaeProv := newVAERenamedProvider(rVAE)
	f := &FLUXRunner{
		Base:    base,
		Config:  cfg,
		CLIP:    NewCLIPTextEncoderWithProvider(base, rCLIP),
		T5:      t5,
		MMDiT:   NewMMDiTDenoiser(base, rDiT, cfg),
		VAE:     NewVAEConvDecoderWithProvider(base, vaeProv),
		closers: closers,
	}
	f.CLIP.Config = cfg.CLIP
	f.CLIP.Prefix = "text_model"
	f.CLIP.Weights.LazyUpload = true
	f.CLIP.ModelPath = filepath.Join(dir, "text_encoder")
	f.CLIP.SetVocabularyFiles(filepath.Join(dir, "tokenizer", "vocab.json"), filepath.Join(dir, "tokenizer", "merges.txt"))
	f.VAE.ScaleFactor = cfg.VAEScale
	f.VAE.ShiftFactor = cfg.VAEShift
	f.VAE.LatentChannels = cfg.LatentChannels
	f.VAE.FullPrecisionConv = true
	f.VAE.Weights.LazyUpload = true
	if err := f.ValidateStructure(); err != nil {
		_ = f.Close()
		return nil, err
	}
	return f, nil
}

// ValidateStructure checks that the checkpoints hold every tensor the configured
// architecture needs, with the right shapes and encodings, reporting all
// problems by name.
func (f *FLUXRunner) ValidateStructure() error {
	if _, _, err := fluxWeightsFromGGUF(f.Base, f.MMDiT.Reader, f.Config); err != nil {
		return err
	}
	if _, _, err := f.T5.resolve(); err != nil {
		return err
	}
	return nil
}

// EncodeConditioning encodes the prompt. It returns the T5 embedding
// (TextLen x JointDim floats) and the pooled CLIP vector (PooledDim floats) as
// device buffers the caller frees with the driver. The encoders are unloaded
// afterwards so the transformer has the device to itself.
func (f *FLUXRunner) EncodeConditioning(ctx context.Context, prompt string) (dT5, dPooled backend.DevicePtr, err error) {
	drv := f.Base.Gpuer.Driver
	dT5, err = f.T5.EncodePrompt(ctx, prompt)
	f.T5.Unload()
	if err != nil {
		return nil, nil, fmt.Errorf("flux t5 encoding: %w", err)
	}

	dPooled, err = f.encodePooled(ctx, prompt)
	f.CLIP.Unload()
	if err != nil {
		_ = drv.Free(dT5)
		return nil, nil, err
	}
	return dT5, dPooled, nil
}

// encodePooled runs CLIP ViT-L and returns the pooled output: the final-norm
// hidden state at the end-of-text token (diffusers pooler_output).
func (f *FLUXRunner) encodePooled(ctx context.Context, prompt string) (backend.DevicePtr, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	tok, err := f.CLIP.Tokenizer()
	if err != nil {
		return nil, fmt.Errorf("flux clip tokenizer: %w", err)
	}
	tokens := tok.Tokenize(prompt)
	eos := tok.EndIndex(tokens)
	cfg := f.Config.CLIP
	if eos < 0 || eos >= cfg.SeqLen {
		return nil, fmt.Errorf("flux clip: end-of-text position %d outside the %d-token sequence", eos, cfg.SeqLen)
	}
	hidden, err := f.CLIP.EncodeTokensDev(tokens, prompt)
	if err != nil {
		return nil, fmt.Errorf("flux clip encoding: %w", err)
	}
	defer f.CLIP.FreeBufForTest(hidden)
	drv := f.Base.Gpuer.Driver
	pooled, err := drv.Alloc(int64(cfg.Hidden) * 4)
	if err != nil {
		return nil, fmt.Errorf("flux clip: alloc pooled vector: %w", err)
	}
	if err := drv.MemcpyD2D(pooled, 0, hidden, int64(eos*cfg.Hidden)*4, int64(cfg.Hidden)*4); err != nil {
		_ = drv.Free(pooled)
		return nil, fmt.Errorf("flux clip: read pooled vector: %w", err)
	}
	return pooled, nil
}

// GenerateImageFLUX runs a generation with seed 0; see Generate.
func (f *FLUXRunner) GenerateImageFLUX(ctx context.Context, prompt string, width, height, steps int) (*image.ImageTensor, error) {
	return f.Generate(ctx, FLUXRequest{Prompt: prompt, Width: width, Height: height, Steps: steps})
}

// Generate runs the text-to-image loop: encode, denoise with Euler steps over the
// flow-matching sigmas, decode.
func (f *FLUXRunner) Generate(ctx context.Context, req FLUXRequest) (*image.ImageTensor, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	width, height, steps := req.Width, req.Height, req.Steps
	if width < 16 || height < 16 || width%16 != 0 || height%16 != 0 {
		return nil, fmt.Errorf("FLUX: image size %dx%d must be a multiple of 16", width, height)
	}
	if steps == 0 {
		steps = f.Config.Steps
	}
	if steps < 1 {
		return nil, fmt.Errorf("FLUX: %d denoising steps", steps)
	}
	gridH, gridW := height/16, width/16
	imgN := gridH * gridW
	cfg := f.Config
	drv := f.Base.Gpuer.Driver

	sigmas, err := FluxSigmas(cfg.Scheduler, steps, imgN)
	if err != nil {
		return nil, err
	}

	tStage := time.Now()
	dT5, dPooled, err := f.EncodeConditioning(ctx, req.Prompt)
	if err != nil {
		return nil, err
	}
	defer func() { _ = drv.Free(dT5) }()
	defer func() { _ = drv.Free(dPooled) }()
	f.logStage("text encoding", &tStage)

	if err := f.MMDiT.Prepare(gridH, gridW, cfg.TextLen); err != nil {
		return nil, err
	}
	defer f.MMDiT.Release()
	if err := f.MMDiT.SetConditioning(dT5, dPooled); err != nil {
		return nil, err
	}
	f.logStage("transformer load + compile", &tStage)

	latents := GenerateGaussianNoise(imgN*cfg.Spec.InChannels, req.Seed)
	dNoise, err := drv.Alloc(int64(len(latents)) * 4)
	if err != nil {
		return nil, fmt.Errorf("FLUX: alloc noise: %w", err)
	}
	defer func() { _ = drv.Free(dNoise) }()
	if err := drv.MemcpyH2D(dNoise, core.Float32ToBytes(latents)); err != nil {
		return nil, fmt.Errorf("FLUX: upload noise: %w", err)
	}
	if err := f.MMDiT.SetLatents(dNoise); err != nil {
		return nil, err
	}

	for i := 0; i < steps; i++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		if err := f.MMDiT.Step(sigmas[i], sigmas[i+1]-sigmas[i]); err != nil {
			return nil, fmt.Errorf("FLUX: denoising step %d: %w", i, err)
		}
		if f.Base != nil && f.Base.Verbose {
			fmt.Fprintf(os.Stderr, "[FLUX] step %d/%d sigma=%.4f\n", i+1, steps, sigmas[i])
		}
		if req.OnStep != nil {
			req.OnStep(i + 1)
		}
	}
	f.logStage("denoising", &tStage)
	dImage, err := f.MMDiT.Image()
	if err != nil {
		return nil, err
	}
	defer func() { _ = drv.Free(dImage) }()
	f.MMDiT.Release()

	dRGB, err := f.VAE.DecodeLatentsDev(ctx, dImage, 2*gridH, 2*gridW)
	if err != nil {
		return nil, fmt.Errorf("FLUX: VAE decode: %w", err)
	}
	if dRGB == nil {
		return nil, fmt.Errorf("FLUX: VAE decode returned no output")
	}
	defer f.VAE.FreeBufForTest(dRGB)
	defer f.VAE.ReleaseCompiled()
	f.logStage("VAE decode", &tStage)
	rgb := make([]byte, 3*height*width*4)
	if err := drv.MemcpyD2H(rgb, dRGB); err != nil {
		return nil, fmt.Errorf("FLUX: read image: %w", err)
	}
	return &image.ImageTensor{Data: core.BytesToFloat32(rgb), Width: width, Height: height, Channels: 3}, nil
}

// logStage prints the time since *since when the runner is verbose and restarts the clock.
func (f *FLUXRunner) logStage(name string, since *time.Time) {
	if f.Base != nil && f.Base.Verbose {
		fmt.Fprintf(os.Stderr, "[FLUX] %s: %.2fs\n", name, time.Since(*since).Seconds())
	}
	*since = time.Now()
}

// Close releases the components and the open checkpoint files.
func (f *FLUXRunner) Close() error {
	if f == nil {
		return nil
	}
	if f.T5 != nil {
		_ = f.T5.Close()
	}
	if f.CLIP != nil {
		_ = f.CLIP.Close()
	}
	if f.MMDiT != nil {
		_ = f.MMDiT.Close()
	}
	if f.VAE != nil {
		_ = f.VAE.Close()
	}
	for _, c := range f.closers {
		_ = c.Close()
	}
	f.closers = nil
	return nil
}
