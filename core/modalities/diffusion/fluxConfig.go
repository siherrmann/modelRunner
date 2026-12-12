package diffusion

import (
	"fmt"
	"path/filepath"
	"slices"

	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// FluxConfig is the architecture of a FLUX.1 checkpoint, read from the config
// files of a diffusers folder (model_index.json, transformer/, scheduler/, vae/,
// text_encoder/). DefaultFluxConfig is black-forest-labs/FLUX.1-schnell.
type FluxConfig struct {
	// Spec is the transformer (MMDiT) architecture.
	Spec graphs.FluxSpec
	// DoubleLayers and SingleLayers are the numbers of double- and single-stream blocks.
	DoubleLayers, SingleLayers int
	// AxesDims and RopeTheta describe the three-axis rotary embedding.
	AxesDims  []int
	RopeTheta float64
	// Scheduler is the flow-matching schedule.
	Scheduler FluxSchedulerConfig
	// VAEScale and VAEShift are the latent normalisation of the 16-channel VAE:
	// z = latents / VAEScale + VAEShift before the decoder.
	VAEScale, VAEShift float32
	// LatentChannels is the VAE latent width (16); the transformer packs 2 x 2
	// patches of it into tokens of Spec.InChannels = 4 x LatentChannels.
	LatentChannels int
	// CLIP is the pooled-vector text encoder (CLIP ViT-L/14).
	CLIP CLIPConfig
	// TextLen is the number of T5 tokens (max_sequence_length): 256 for schnell.
	TextLen int
	// Steps is the default number of denoising steps (4 for the guidance-distilled schnell).
	Steps int
}

// DefaultFluxConfig returns the FLUX.1-schnell configuration.
func DefaultFluxConfig() FluxConfig {
	return FluxConfig{
		Spec: graphs.FluxSpec{
			Heads: 24, HeadDim: 128, MLPHidden: 4 * 3072, InChannels: 64,
			JointDim: 4096, PooledDim: 768, TimeDim: 256, NormEps: 1e-6,
		},
		DoubleLayers: 19, SingleLayers: 38,
		AxesDims: []int{16, 56, 56}, RopeTheta: 10000,
		Scheduler: FluxSchedulerConfig{
			NumTrainTimesteps: 1000, Shift: 1, BaseSeqLen: 256, MaxSeqLen: 4096, BaseShift: 0.5, MaxShift: 1.15,
		},
		VAEScale: 0.3611, VAEShift: 0.1159, LatentChannels: 16,
		CLIP:    CLIPConfig{Hidden: 768, Heads: 12, Layers: 12, MLP: 3072, SeqLen: 77},
		TextLen: 256, Steps: 4,
	}
}

type fluxTransformerJSON struct {
	Class         string  `json:"_class_name"`
	HeadDim       int     `json:"attention_head_dim"`
	Heads         int     `json:"num_attention_heads"`
	Layers        int     `json:"num_layers"`
	SingleLayers  int     `json:"num_single_layers"`
	InChannels    int     `json:"in_channels"`
	Joint         int     `json:"joint_attention_dim"`
	Pooled        int     `json:"pooled_projection_dim"`
	Patch         int     `json:"patch_size"`
	GuidanceEmbed bool    `json:"guidance_embeds"`
	AxesDims      []int   `json:"axes_dims_rope"`
	RopeTheta     float64 `json:"rope_theta"`
}

type fluxSchedulerJSON struct {
	Class      string  `json:"_class_name"`
	TrainSteps int     `json:"num_train_timesteps"`
	Shift      float64 `json:"shift"`
	Dynamic    bool    `json:"use_dynamic_shifting"`
	BaseSeq    int     `json:"base_image_seq_len"`
	MaxSeq     int     `json:"max_image_seq_len"`
	BaseShift  float64 `json:"base_shift"`
	MaxShift   float64 `json:"max_shift"`
}

type fluxVAEJSON struct {
	Latent     int     `json:"latent_channels"`
	Blocks     []int   `json:"block_out_channels"`
	Scaling    float64 `json:"scaling_factor"`
	Shift      float64 `json:"shift_factor"`
	QuantConv  bool    `json:"use_quant_conv"`
	PostQuant  bool    `json:"use_post_quant_conv"`
	MidAttn    *bool   `json:"mid_block_add_attention"`
	NormGroups int     `json:"norm_num_groups"`
}

// LoadFluxConfig reads the configuration of a diffusers FLUX folder and validates
// that it is a checkpoint this engine can run: an unsupported architecture is an
// error naming the offending field.
func LoadFluxConfig(dir string) (FluxConfig, error) {
	cfg := DefaultFluxConfig()

	var index sdxlIndexJSON
	if err := readJSONFile(filepath.Join(dir, "model_index.json"), &index); err != nil {
		return cfg, fmt.Errorf("flux: %w", err)
	}
	if index.Class != "" && index.Class != "FluxPipeline" {
		return cfg, fmt.Errorf("flux: model_index.json describes a %s, only FluxPipeline is supported", index.Class)
	}

	var tr fluxTransformerJSON
	if err := readJSONFile(filepath.Join(dir, "transformer", "config.json"), &tr); err != nil {
		return cfg, fmt.Errorf("flux: %w", err)
	}
	switch {
	case tr.Class != "" && tr.Class != "FluxTransformer2DModel":
		return cfg, fmt.Errorf("flux: transformer/config.json describes a %s, only FluxTransformer2DModel is supported", tr.Class)
	case tr.GuidanceEmbed:
		return cfg, fmt.Errorf("flux: transformer guidance_embeds is true (a guidance-distilled FLUX.1-dev style model): only the guidance-free schnell architecture is supported")
	case tr.Patch != 0 && tr.Patch != 1:
		return cfg, fmt.Errorf("flux: transformer patch_size %d not supported, want 1 (the 2x2 packing is done on the latents)", tr.Patch)
	case tr.Heads <= 0 || tr.HeadDim <= 0 || tr.Layers <= 0 || tr.SingleLayers < 0 || tr.InChannels <= 0 || tr.Joint <= 0 || tr.Pooled <= 0:
		return cfg, fmt.Errorf("flux: transformer/config.json has an invalid shape (heads %d x %d, layers %d + %d, in_channels %d, joint %d, pooled %d)",
			tr.Heads, tr.HeadDim, tr.Layers, tr.SingleLayers, tr.InChannels, tr.Joint, tr.Pooled)
	}
	cfg.Spec.Heads, cfg.Spec.HeadDim = tr.Heads, tr.HeadDim
	cfg.Spec.MLPHidden = 4 * tr.Heads * tr.HeadDim
	cfg.Spec.InChannels, cfg.Spec.JointDim, cfg.Spec.PooledDim = tr.InChannels, tr.Joint, tr.Pooled
	cfg.DoubleLayers, cfg.SingleLayers = tr.Layers, tr.SingleLayers
	if len(tr.AxesDims) > 0 {
		cfg.AxesDims = tr.AxesDims
	}
	if tr.RopeTheta > 0 {
		cfg.RopeTheta = tr.RopeTheta
	}
	if len(cfg.AxesDims) != 3 || cfg.AxesDims[0]+cfg.AxesDims[1]+cfg.AxesDims[2] != tr.HeadDim {
		return cfg, fmt.Errorf("flux: rotary axes %v do not add up to the attention head width %d", cfg.AxesDims, tr.HeadDim)
	}

	var sc fluxSchedulerJSON
	if err := readJSONFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), &sc); err != nil {
		return cfg, fmt.Errorf("flux: %w", err)
	}
	if sc.Class != "" && sc.Class != "FlowMatchEulerDiscreteScheduler" {
		return cfg, fmt.Errorf("flux: scheduler %s not supported, want FlowMatchEulerDiscreteScheduler", sc.Class)
	}
	if sc.TrainSteps > 0 {
		cfg.Scheduler.NumTrainTimesteps = sc.TrainSteps
	}
	if sc.Shift > 0 {
		cfg.Scheduler.Shift = sc.Shift
	}
	cfg.Scheduler.UseDynamicShifting = sc.Dynamic
	if sc.BaseSeq > 0 {
		cfg.Scheduler.BaseSeqLen = sc.BaseSeq
	}
	if sc.MaxSeq > 0 {
		cfg.Scheduler.MaxSeqLen = sc.MaxSeq
	}
	if sc.BaseShift > 0 {
		cfg.Scheduler.BaseShift = sc.BaseShift
	}
	if sc.MaxShift > 0 {
		cfg.Scheduler.MaxShift = sc.MaxShift
	}

	var v fluxVAEJSON
	if err := readJSONFile(filepath.Join(dir, "vae", "config.json"), &v); err != nil {
		return cfg, fmt.Errorf("flux: %w", err)
	}
	switch {
	case v.Latent <= 0 || 4*v.Latent != tr.InChannels:
		return cfg, fmt.Errorf("flux: vae latent_channels %d x 4 does not match the transformer in_channels %d", v.Latent, tr.InChannels)
	case !slices.Equal(v.Blocks, []int{128, 256, 512, 512}):
		return cfg, fmt.Errorf("flux: vae block_out_channels %v not supported, want [128 256 512 512]", v.Blocks)
	case v.QuantConv || v.PostQuant:
		return cfg, fmt.Errorf("flux: vae with quant_conv/post_quant_conv is not supported (the FLUX VAE has neither)")
	case v.MidAttn != nil && !*v.MidAttn:
		return cfg, fmt.Errorf("flux: vae without mid-block attention is not supported")
	case v.Scaling <= 0:
		return cfg, fmt.Errorf("flux: vae scaling_factor %v invalid", v.Scaling)
	}
	cfg.LatentChannels = v.Latent
	cfg.VAEScale, cfg.VAEShift = float32(v.Scaling), float32(v.Shift)

	var t sdxlTextJSON
	if err := readJSONFile(filepath.Join(dir, "text_encoder", "config.json"), &t); err != nil {
		return cfg, fmt.Errorf("flux: %w", err)
	}
	if t.Hidden != tr.Pooled {
		return cfg, fmt.Errorf("flux: text_encoder hidden_size %d does not match pooled_projection_dim %d", t.Hidden, tr.Pooled)
	}
	if t.Hidden <= 0 || t.Layers < 1 || t.Heads <= 0 || t.Hidden%t.Heads != 0 || t.MLP <= 0 {
		return cfg, fmt.Errorf("flux: text_encoder/config.json has an invalid transformer shape (hidden %d, layers %d, heads %d, intermediate %d)", t.Hidden, t.Layers, t.Heads, t.MLP)
	}
	if t.MaxPos != 0 && t.MaxPos != 77 {
		return cfg, fmt.Errorf("flux: text_encoder max_position_embeddings %d not supported, want 77", t.MaxPos)
	}
	switch t.Act {
	case "quick_gelu", "":
		cfg.CLIP.ExactGELU = false
	case "gelu":
		cfg.CLIP.ExactGELU = true
	default:
		return cfg, fmt.Errorf("flux: text_encoder hidden_act %q not supported (quick_gelu, gelu)", t.Act)
	}
	cfg.CLIP.Hidden, cfg.CLIP.Layers, cfg.CLIP.Heads, cfg.CLIP.MLP, cfg.CLIP.SeqLen = t.Hidden, t.Layers, t.Heads, t.MLP, 77
	return cfg, nil
}
