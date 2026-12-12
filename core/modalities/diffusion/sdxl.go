package diffusion

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// SDXLRunner orchestrates Stable Diffusion XL (SDXL 1.0) generation: two CLIP text
// encoders (OpenAI CLIP ViT-L/14 and OpenCLIP ViT-bigG/14) whose penultimate hidden
// states are concatenated to the 2048-wide cross-attention context, the pooled
// bigG embedding plus six micro-conditioning time-id embeddings as the added
// conditioning of the U-Net, and the SDXL VAE.
//
// The U-Net, the VAE and the text encoders are the same runners SD 1.5 uses,
// parameterised by SDXLConfig (head width, context width, add_embedding, text
// transformer shape, latent scale): there is no second U-Net implementation.
type SDXLRunner struct {
	Base       *core.BaseModelRunner
	GGUFReader *gguf.Reader
	CLIP1      *CLIPTextEncoder
	CLIP2      *CLIPTextEncoder
	UNet       *UNetDenoisingRunner
	VAE        *VAEDecoder2D
	// Config is the architecture the components were configured with.
	Config      SDXLConfig
	tensorCache map[string][]float32
	// concatCache holds the compiled dual-embedding concat region.
	concatCache concatGraphCache
	// ReleaseEncoders frees the text encoders' weights and compiled programs once a
	// prompt is encoded, so the 2.6B-parameter U-Net does not share the device with
	// 0.8B parameters of text encoders that run once per prompt. Set by
	// LoadSDXLRunner; the encoders reload from the checkpoint for the next prompt.
	ReleaseEncoders bool
	// requireWeights makes missing add_embedding weights an error instead of a
	// silent skip (set when the runner was loaded from a checkpoint).
	requireWeights bool
	closers        []io.Closer
	lastLatent     [2]int
}

// SDXLRequest is one SDXL generation.
type SDXLRequest struct {
	Prompt string
	// NegativePrompt is the unconditional prompt. When ZeroUncond is set it is
	// ignored and the unconditional branch conditions on all-zero embeddings, as
	// diffusers does for SDXL base when no negative prompt is given.
	NegativePrompt string
	ZeroUncond     bool
	Width, Height  int
	Steps          int
	Guidance       float32
	Seed           int64
	// OriginalSize, CropTopLeft and TargetSize are the micro-conditioning inputs as
	// (height, width) / (top, left) pairs; zero values mean the output size, no crop.
	OriginalSize, CropTopLeft, TargetSize [2]int
	// OnStep, when not nil, is called with the number of every denoising step done.
	OnStep func(step int)
}

// NewSDXLRunner builds an SDXL runner with the SDXL base configuration and without
// a checkpoint (every weight reads as absent); LoadSDXLRunner loads a folder.
func NewSDXLRunner(platform gpuer.Platform, offload core.OffloadStorage, verbose bool, reader *gguf.Reader) (*SDXLRunner, error) {
	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return nil, err
	}
	cfg := DefaultSDXLConfig()

	s := &SDXLRunner{
		Base:        base,
		GGUFReader:  reader,
		CLIP1:       NewCLIPTextEncoder(base, reader),
		CLIP2:       NewCLIPTextEncoder(base, reader),
		UNet:        NewUNetDenoisingRunner(base, reader),
		VAE:         NewVAEConvDecoder(base, reader),
		Config:      cfg,
		tensorCache: make(map[string][]float32),
	}
	s.applyConfig()
	return s, nil
}

// applyConfig hands the architecture parameters to the components.
func (s *SDXLRunner) applyConfig() {
	s.CLIP1.Config = s.Config.CLIP1
	s.CLIP2.Config = s.Config.CLIP2
	s.CLIP2.SetPadToken(s.Config.CLIP2PadToken)
	s.UNet.Config = s.Config.UNet
	s.VAE.ScaleFactor = s.Config.VAEScale
	s.VAE.FullPrecisionConv = true
	if s.UNet.Stream != nil {
		s.CLIP1.Stream, s.CLIP2.Stream, s.VAE.Stream = s.UNet.Stream, s.UNet.Stream, s.UNet.Stream
	}
}

// requiredSDXLTensors lists, per component, tensors that must exist for the
// checkpoint to be an SDXL base checkpoint; a missing one is reported by name.
func requiredSDXLTensors(cfg SDXLConfig) map[string][]string {
	clip := func(c CLIPConfig) []string {
		names := []string{
			"text_model.embeddings.token_embedding.weight", "text_model.embeddings.position_embedding.weight",
			"text_model.final_layer_norm.weight",
			fmt.Sprintf("text_model.encoder.layers.%d.mlp.fc2.weight", c.Layers-1),
			fmt.Sprintf("text_model.encoder.layers.%d.self_attn.q_proj.weight", c.Layers-1),
		}
		if c.ProjDim > 0 {
			names = append(names, c.ProjName)
		}
		return names
	}
	return map[string][]string{
		"text_encoder":   clip(cfg.CLIP1),
		"text_encoder_2": clip(cfg.CLIP2),
		"unet": {
			"input_blocks.0.0.weight", "time_embed.0.weight", "time_embed.2.weight",
			"add_embedding.linear_1.weight", "add_embedding.linear_2.weight",
			"middle_block.1.proj_in.weight", "out.2.weight",
		},
		"vae": {
			"first_stage_model.post_quant_conv.weight", "first_stage_model.decoder.conv_in.weight",
			"first_stage_model.decoder.mid.attn_1.q.weight", "first_stage_model.decoder.mid.attn_1.proj_out.weight",
			"first_stage_model.decoder.up.0.block.2.conv2.weight", "first_stage_model.decoder.norm_out.weight",
			"first_stage_model.decoder.conv_out.weight",
		},
	}
}

// checkSDXLTensors reports the required tensors that provider p lacks.
func checkSDXLTensors(component string, p core.TensorFloat32Provider, required []string) error {
	var missing []string
	for _, n := range required {
		if !p.HasTensor(n) {
			missing = append(missing, n)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("sdxl: %s checkpoint lacks tensor(s) %s (is it an SDXL base checkpoint?)", component, strings.Join(missing, ", "))
	}
	return nil
}

// LoadSDXLRunner loads a diffusers SDXL folder (stabilityai/stable-diffusion-xl-base-1.0
// layout: model_index.json, unet/, vae/, text_encoder/, text_encoder_2/, tokenizer/,
// tokenizer_2/, scheduler/) with fp16 or fp32 safetensors weights. The weights stay
// on disk until used; the compiled programs upload them straight into the device
// pool, so an fp16 checkpoint costs 4 bytes per parameter of device memory once.
func LoadSDXLRunner(dir string, platform gpuer.Platform, offload core.OffloadStorage, verbose bool) (*SDXLRunner, error) {
	cfg, err := LoadSDXLConfig(dir)
	if err != nil {
		return nil, err
	}
	paths := map[string]string{}
	for _, comp := range []string{"unet", "vae", "text_encoder", "text_encoder_2"} {
		p, perr := findSDXLWeights(dir, comp)
		if perr != nil {
			return nil, perr
		}
		paths[comp] = p
	}
	req := requiredSDXLTensors(cfg)
	var closers []io.Closer
	open := func(comp string) (*safetensors.Reader, error) {
		r, oerr := safetensors.ParseFileWithDirectDisk(paths[comp], false)
		if oerr != nil {
			return nil, fmt.Errorf("sdxl: %s: %w", paths[comp], oerr)
		}
		closers = append(closers, r)
		return r, nil
	}
	fail := func(e error) (*SDXLRunner, error) {
		for _, c := range closers {
			_ = c.Close()
		}
		return nil, e
	}
	rTE1, err := open("text_encoder")
	if err != nil {
		return fail(err)
	}
	rTE2, err := open("text_encoder_2")
	if err != nil {
		return fail(err)
	}
	rUNet, err := open("unet")
	if err != nil {
		return fail(err)
	}
	rVAE, err := open("vae")
	if err != nil {
		return fail(err)
	}
	unetProv := newRenamedProvider(rUNet)
	vaeProv := newVAERenamedProvider(rVAE)
	for _, chk := range []struct {
		comp string
		p    core.TensorFloat32Provider
	}{{"text_encoder", rTE1}, {"text_encoder_2", rTE2}, {"unet", unetProv}, {"vae", vaeProv}} {
		if cerr := checkSDXLTensors(chk.comp, chk.p, req[chk.comp]); cerr != nil {
			return fail(cerr)
		}
	}

	base, err := core.NewBaseModelRunner(platform, offload, verbose)
	if err != nil {
		return fail(err)
	}
	s := &SDXLRunner{
		Base:            base,
		CLIP1:           NewCLIPTextEncoderWithProvider(base, rTE1),
		CLIP2:           NewCLIPTextEncoderWithProvider(base, rTE2),
		UNet:            NewUNetDenoisingRunnerWithProvider(base, unetProv),
		VAE:             NewVAEConvDecoderWithProvider(base, vaeProv),
		Config:          cfg,
		tensorCache:     make(map[string][]float32),
		ReleaseEncoders: true,
		requireWeights:  true,
		closers:         closers,
	}
	s.applyConfig()
	for _, c := range []*CLIPTextEncoder{s.CLIP1, s.CLIP2} {
		c.Prefix = "text_model"
		c.Weights.LazyUpload = true
	}
	s.UNet.Weights.LazyUpload = true
	s.CLIP1.ModelPath = filepath.Join(dir, "text_encoder")
	s.CLIP1.SetVocabularyFiles(filepath.Join(dir, "tokenizer", "vocab.json"), filepath.Join(dir, "tokenizer", "merges.txt"))
	s.CLIP2.ModelPath = filepath.Join(dir, "text_encoder_2")
	s.CLIP2.SetVocabularyFiles(filepath.Join(dir, "tokenizer_2", "vocab.json"), filepath.Join(dir, "tokenizer_2", "merges.txt"))
	s.CLIP2.SetPadToken(cfg.CLIP2PadToken)
	return s, nil
}

// validateUNetDepth checks that the transformer depth found in the weights matches
// transformer_layers_per_block of the configuration: a wrong depth would silently
// drop transformer blocks.
func validateUNetDepth(r *graphs.UNetWeights, depthByChannels map[int]int, midDepth int) error {
	depth := func(st *graphs.SpatialTransformerBlock) int { return 1 + len(st.Weights.ExtraBlocks) }
	for i, blk := range r.InputBlocks {
		if blk.HasTransformer {
			if want, ok := depthByChannels[blk.OutChannels]; ok && depth(&r.InputSTBlocks[i]) != want {
				return fmt.Errorf("sdxl: input block %d (%d channels) has %d transformer blocks, config says %d", blk.Index, blk.OutChannels, depth(&r.InputSTBlocks[i]), want)
			}
		}
	}
	for i, blk := range r.OutputBlocks {
		if blk.HasTransformer {
			if want, ok := depthByChannels[blk.OutChannels]; ok && depth(&r.OutputSTBlocks[i]) != want {
				return fmt.Errorf("sdxl: output block %d (%d channels) has %d transformer blocks, config says %d", blk.Index, blk.OutChannels, depth(&r.OutputSTBlocks[i]), want)
			}
		}
	}
	if midDepth > 0 && depth(&r.MidSTBlock1) != midDepth {
		return fmt.Errorf("sdxl: middle block has %d transformer blocks, config says %d", depth(&r.MidSTBlock1), midDepth)
	}
	return nil
}

// ValidateStructure resolves the U-Net weights and checks the structure found in
// the checkpoint against the configuration (transformer depth per level).
func (s *SDXLRunner) ValidateStructure() error {
	if !s.requireWeights {
		return nil
	}
	r := s.UNet.initPreResolved()
	tl := s.Config.TransformerDepth
	if len(tl) != 3 {
		return nil
	}
	return validateUNetDepth(r, map[int]int{320: tl[0], 640: tl[1], 1280: tl[2]}, tl[2])
}

// EncodePrompt encodes one prompt with both text encoders. It returns the 77 x 2048
// cross-attention context (each row is the 768 values of the CLIP ViT-L penultimate
// hidden state followed by the 1280 values of the bigG penultimate hidden state) and
// the pooled bigG embedding (1280 floats, the projected state at the end-of-text
// token). The caller frees both buffers.
func (s *SDXLRunner) EncodePrompt(ctx context.Context, prompt string) (dContext, dPooled backend.DevicePtr, err error) {
	const contextLen = 77
	dim1, dim2 := s.Config.CLIP1.Hidden, s.Config.CLIP2.Hidden
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	enc := func(c *CLIPTextEncoder, name string) (backend.DevicePtr, backend.DevicePtr, error) {
		tok, terr := c.Tokenizer()
		if terr != nil {
			return nil, nil, fmt.Errorf("%s: %w", name, terr)
		}
		tokens := tok.Tokenize(prompt)
		h, p, eerr := c.EncodeSDXLTokens(tokens, tok.EndIndex(tokens))
		if eerr != nil {
			return nil, nil, fmt.Errorf("%s: %w", name, eerr)
		}
		return h, p, nil
	}
	h1, _, err := enc(s.CLIP1, "first text encoder")
	if err != nil {
		return nil, nil, err
	}
	defer s.UNet.FreeBufForTest(h1)
	h2, pooled, err := enc(s.CLIP2, "second text encoder")
	if err != nil {
		return nil, nil, err
	}
	defer s.UNet.FreeBufForTest(h2)
	if pooled == nil {
		return nil, nil, fmt.Errorf("second text encoder produced no pooled embedding (no text projection)")
	}

	dOut, err := s.UNet.AllocBufForTest(int64(contextLen * (dim1 + dim2) * 4))
	if err != nil || dOut == nil {
		s.UNet.FreeBufForTest(pooled)
		return nil, nil, fmt.Errorf("alloc context failed: %v", err)
	}
	cerr := concatDualEmbViaGraph(s.Base.Gpuer.Driver, graphModule(s.Base.Gpuer.Engine),
		s.UNet.gpuCtx().DriverContext().Stream, &s.concatCache, h1, h2, dOut, contextLen, dim1, dim2)
	if cerr != nil {
		s.UNet.FreeBufForTest(dOut)
		s.UNet.FreeBufForTest(pooled)
		return nil, nil, fmt.Errorf("context concat failed: %w", cerr)
	}
	return dOut, pooled, nil
}

// releaseEncoders frees the weights and compiled programs of both text encoders.
func (s *SDXLRunner) releaseEncoders() {
	for _, c := range []*CLIPTextEncoder{s.CLIP1, s.CLIP2} {
		if c != nil {
			c.Unload()
		}
	}
}

// AddConditioning assembles the added conditioning vector of the U-Net,
// [pooled (1280) | time-id embeddings (6 x AddTimeEmbedDim)], on the device. The
// time ids are (original height, original width, crop top, crop left, target
// height, target width), each embedded with the sinusoidal timestep embedding
// (cos then sin, as diffusers Timesteps with flip_sin_to_cos). A nil pooled
// buffer yields zeros for the pooled part (the unconditional branch under
// force_zeros_for_empty_prompt). The caller frees the result.
func (s *SDXLRunner) AddConditioning(pooled backend.DevicePtr, timeIDs [6]float64) (backend.DevicePtr, error) {
	pooledDim := s.Config.CLIP2.ProjDim
	idDim := s.Config.AddTimeEmbedDim
	total := pooledDim + 6*idDim
	drv := s.Base.Gpuer.Driver
	dOut, err := s.UNet.AllocBufForTest(int64(total * 4))
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("alloc added conditioning failed: %v", err)
	}
	fail := func(e error) (backend.DevicePtr, error) {
		s.UNet.FreeBufForTest(dOut)
		return nil, e
	}
	if pooled == nil {
		if err := gengine.ZeroDeviceRange(s.UNet.gpuCtx().DriverContext(), dOut, int64(pooledDim*4)); err != nil {
			return fail(err)
		}
	} else {
		if int(pooled.Size()/4) != pooledDim {
			return fail(fmt.Errorf("pooled embedding has %d floats, want %d", pooled.Size()/4, pooledDim))
		}
		if err := drv.MemcpyD2D(dOut, 0, pooled, 0, int64(pooledDim*4)); err != nil {
			return fail(err)
		}
	}
	ids, err := s.UNet.ts.embed(s.UNet.gpuCtx(), timeIDs[:], idDim)
	if err != nil {
		return fail(err)
	}
	defer s.UNet.FreeBufForTest(ids)
	if err := drv.MemcpyD2D(dOut, int64(pooledDim*4), ids, 0, int64(6*idDim*4)); err != nil {
		return fail(err)
	}
	return dOut, nil
}

// EncodeDualPrompt encodes the prompt with both text encoders and returns the
// 77 x 2048 cross-attention context buffer (see EncodePrompt); the pooled
// embedding is discarded.
func (s *SDXLRunner) EncodeDualPrompt(ctx context.Context, prompt string) (backend.DevicePtr, error) {
	dCtx, dPooled, err := s.EncodePrompt(ctx, prompt)
	if err != nil {
		return nil, fmt.Errorf("EncodeDualPrompt: %w", err)
	}
	s.UNet.FreeBufForTest(dPooled)
	return dCtx, nil
}

// GenerateImageSDXL runs a text-to-image generation with default micro-conditioning,
// the empty string as negative prompt and seed 0; see GenerateSDXL.
func (s *SDXLRunner) GenerateImageSDXL(ctx context.Context, prompt string, width, height, steps int, guidanceScale float32) (*image.ImageTensor, error) {
	return s.GenerateSDXL(ctx, SDXLRequest{Prompt: prompt, Width: width, Height: height, Steps: steps, Guidance: guidanceScale})
}

// uncondConditioning returns the unconditional context and pooled embedding of a
// request: all zeros when req.ZeroUncond, else the encoding of the negative prompt.
// The pooled buffer is nil for the zero conditioning (AddConditioning zero-fills).
func (s *SDXLRunner) uncondConditioning(ctx context.Context, req SDXLRequest) (dCtx, dPooled backend.DevicePtr, err error) {
	if !req.ZeroUncond {
		return s.EncodePrompt(ctx, req.NegativePrompt)
	}
	size := int64(77 * s.Config.UNet.ContextDim * 4)
	dCtx, err = s.UNet.AllocBufForTest(size)
	if err != nil || dCtx == nil {
		return nil, nil, fmt.Errorf("alloc unconditional context failed: %v", err)
	}
	if err := gengine.ZeroDeviceRange(s.UNet.gpuCtx().DriverContext(), dCtx, size); err != nil {
		s.UNet.FreeBufForTest(dCtx)
		return nil, nil, err
	}
	return dCtx, nil, nil
}

// GenerateSDXL runs the full text-to-image loop: dual-prompt conditioning, then for
// every scheduler step a conditional and an unconditional U-Net prediction,
// classifier-free guidance (uncond + scale * (cond - uncond)) and the Euler update,
// and finally the VAE decode of the denoised latents.
func (s *SDXLRunner) GenerateSDXL(ctx context.Context, req SDXLRequest) (*image.ImageTensor, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	width, height, steps := req.Width, req.Height, req.Steps
	if width < 8 || height < 8 || width%8 != 0 || height%8 != 0 {
		return nil, fmt.Errorf("SDXL: image size %dx%d must be a multiple of 8", width, height)
	}
	if steps < 1 {
		return nil, fmt.Errorf("SDXL: %d denoising steps", steps)
	}
	latentH, latentW := height/8, width/8
	orig, crop, target := req.OriginalSize, req.CropTopLeft, req.TargetSize
	if orig == [2]int{} {
		orig = [2]int{height, width}
	}
	if target == [2]int{} {
		target = [2]int{height, width}
	}
	timeIDs := [6]float64{float64(orig[0]), float64(orig[1]), float64(crop[0]), float64(crop[1]), float64(target[0]), float64(target[1])}

	dCtxCond, dPooled, err := s.EncodePrompt(ctx, req.Prompt)
	if err != nil {
		return nil, fmt.Errorf("failed SDXL text conditioning: %w", err)
	}
	defer s.UNet.FreeBufForTest(dCtxCond)
	defer s.UNet.FreeBufForTest(dPooled)

	dCtxUncond, dPooledUncond, err := s.uncondConditioning(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed SDXL unconditional conditioning: %w", err)
	}
	defer s.UNet.FreeBufForTest(dCtxUncond)
	if dPooledUncond != nil {
		defer s.UNet.FreeBufForTest(dPooledUncond)
	}
	if s.ReleaseEncoders {
		s.releaseEncoders()
	}

	useAdd := s.Config.UNet.AddEmbedIn > 0
	if useAdd && s.UNet.initPreResolved().AddEmbed1W == nil {
		if s.requireWeights {
			return nil, fmt.Errorf("SDXL: the U-Net checkpoint has no add_embedding weights")
		}
		useAdd = false
	}
	var dAddCond, dAddUncond backend.DevicePtr
	if useAdd {
		if dAddCond, err = s.AddConditioning(dPooled, timeIDs); err != nil {
			return nil, fmt.Errorf("SDXL added conditioning: %w", err)
		}
		defer s.UNet.FreeBufForTest(dAddCond)
		if dAddUncond, err = s.AddConditioning(dPooledUncond, timeIDs); err != nil {
			return nil, fmt.Errorf("SDXL unconditional added conditioning: %w", err)
		}
		defer s.UNet.FreeBufForTest(dAddUncond)
	}

	scheduler := gengine.NewEulerDiscreteScheduler(s.Config.NumTrainSteps, s.Config.BetaStart, s.Config.BetaEnd)
	timesteps := scheduler.SetTimesteps(steps)
	initNoiseSigma := scheduler.InitNoiseSigma()

	if s.lastLatent != [2]int{latentH, latentW} {
		// A compiled U-Net holds the whole weight set: keep one resolution resident.
		s.UNet.ReleaseCompiled()
		s.lastLatent = [2]int{latentH, latentW}
	}

	const latentChannels = 4
	latentElements := latentChannels * latentH * latentW
	latents := GenerateGaussianNoise(latentElements, req.Seed)

	allocLatent := func() (backend.DevicePtr, error) {
		p, errA := s.UNet.AllocBufForTest(int64(latentElements * 4))
		if errA != nil || p == nil {
			return nil, fmt.Errorf("alloc latent buffer failed: %v", errA)
		}
		return p, nil
	}
	dLatentsA, err := allocLatent()
	if err != nil {
		return nil, err
	}
	defer s.UNet.FreeBufForTest(dLatentsA)
	dLatentsB, err := allocLatent()
	if err != nil {
		return nil, err
	}
	defer s.UNet.FreeBufForTest(dLatentsB)
	dScaledScratch, err := allocLatent()
	if err != nil {
		return nil, err
	}
	defer s.UNet.FreeBufForTest(dScaledScratch)

	ctxDriver := backend.DriverContext{Driver: s.UNet.Driver, Stream: s.UNet.Stream}
	if err := s.Base.Gpuer.Driver.MemcpyH2D(dLatentsA, core.Float32ToBytes(latents)); err != nil {
		return nil, fmt.Errorf("upload initial noise failed: %w", err)
	}
	if initNoiseSigma != 1.0 {
		sp := prog.NewPlan(s.UNet.Engine, ctxDriver)
		sp.Call("Scale", dLatentsA, dLatentsA, latentElements, initNoiseSigma)
		if err := sp.RunOnce(); err != nil {
			return nil, fmt.Errorf("scale initial noise failed: %w", err)
		}
	}

	currLatents, nextLatents := dLatentsA, dLatentsB
	for i, t := range timesteps {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		dScaled, errScale := scheduler.ScaleModelInputDev(s.UNet.Engine, ctxDriver, currLatents, dScaledScratch, latentElements, t)
		if errScale != nil {
			return nil, fmt.Errorf("ScaleModelInputDev failed at step %d: %w", i, errScale)
		}
		tFloat := float64(t)
		if floats := scheduler.GetTimestepsFloat(); len(floats) > i {
			tFloat = floats[i]
		}
		dNoiseCond, errCond := s.UNet.PredictNoiseDevAdd(dScaled, tFloat, dCtxCond, nil, dAddCond, latentChannels, latentH, latentW)
		if errCond != nil || dNoiseCond == nil {
			return nil, fmt.Errorf("PredictNoise cond failed at step %d: %w", i, errCond)
		}
		dNoiseUncond, errUncond := s.UNet.PredictNoiseDevAdd(dScaled, tFloat, dCtxUncond, nil, dAddUncond, latentChannels, latentH, latentW)
		if errUncond != nil || dNoiseUncond == nil {
			s.UNet.FreeBufForTest(dNoiseCond)
			return nil, fmt.Errorf("PredictNoise uncond failed at step %d: %w", i, errUncond)
		}
		dNoiseCFG, errCFG := s.UNet.ApplyCFG(dNoiseCond, dNoiseUncond, latentElements, req.Guidance)
		s.UNet.FreeBufForTest(dNoiseCond)
		s.UNet.FreeBufForTest(dNoiseUncond)
		if errCFG != nil {
			return nil, fmt.Errorf("ApplyCFG failed at step %d: %w", i, errCFG)
		}
		errStep := scheduler.StepAncestralGPU(s.UNet.Engine, ctxDriver, dNoiseCFG, currLatents, nextLatents, nil, latentElements, i)
		s.UNet.FreeBufForTest(dNoiseCFG)
		if errStep != nil {
			return nil, fmt.Errorf("scheduler step %d failed: %w", i, errStep)
		}
		currLatents, nextLatents = nextLatents, currLatents
		if s.Base != nil && s.Base.Verbose {
			fmt.Fprintf(os.Stderr, "[SDXL] step %d/%d t=%d\n", i+1, len(timesteps), t)
		}
		if req.OnStep != nil {
			req.OnStep(i + 1)
		}
	}

	dNormRGB, errDecode := s.VAE.DecodeLatentsDev(ctx, currLatents, latentH, latentW)
	if errDecode != nil {
		return nil, fmt.Errorf("DecodeLatentsDev failed: %w", errDecode)
	}
	if dNormRGB == nil {
		return nil, fmt.Errorf("DecodeLatentsDev returned no output")
	}
	defer s.VAE.FreeBufForTest(dNormRGB)

	rgbBytes := make([]byte, 3*height*width*4)
	if err := s.Base.Gpuer.Driver.MemcpyD2H(rgbBytes, dNormRGB); err != nil {
		return nil, fmt.Errorf("DecodeLatents MemcpyD2H failed: %w", err)
	}

	return &image.ImageTensor{
		Data:     core.BytesToFloat32(rgbBytes),
		Width:    width,
		Height:   height,
		Channels: 3,
	}, nil
}

// copyRowsPadded copies a rows x srcDim buffer row by row into the leading
// srcDim values of each row of a rows x dstDim buffer (dstDim >= srcDim). The
// remaining dstDim-srcDim values of every destination row are left untouched.
func copyRowsPadded(drv backend.GPUDriver, dst, src backend.DevicePtr, rows, srcDim, dstDim int) error {
	if srcDim > dstDim {
		return fmt.Errorf("copyRowsPadded: source width %d exceeds destination width %d", srcDim, dstDim)
	}
	for r := 0; r < rows; r++ {
		if err := drv.MemcpyD2D(dst, int64(r*dstDim*4), src, int64(r*srcDim*4), int64(srcDim*4)); err != nil {
			return fmt.Errorf("copyRowsPadded row %d: %w", r, err)
		}
	}
	return nil
}

// Close releases the components and the open checkpoint files.
func (s *SDXLRunner) Close() error {
	if s == nil {
		return nil
	}
	if s.Base != nil && s.Base.Gpuer != nil && s.Base.Gpuer.Driver != nil {
		s.concatCache.release(s.Base.Gpuer.Driver)
	}
	if s.CLIP1 != nil {
		_ = s.CLIP1.Close()
	}
	if s.CLIP2 != nil {
		_ = s.CLIP2.Close()
	}
	if s.UNet != nil {
		_ = s.UNet.Close()
	}
	if s.VAE != nil {
		_ = s.VAE.Close()
	}
	for _, c := range s.closers {
		_ = c.Close()
	}
	s.closers = nil
	return nil
}

// IsSDXLFolder reports whether path is a diffusers folder (a directory holding model_index.json).
func IsSDXLFolder(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.IsDir() {
		return false
	}
	_, err = os.Stat(filepath.Join(path, "model_index.json"))
	return err == nil
}
