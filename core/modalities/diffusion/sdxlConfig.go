package diffusion

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
)

// SDXLConfig is the architecture of an SDXL checkpoint, read from the config.json
// files of a diffusers folder (DefaultSDXLConfig is stabilityai/stable-diffusion-xl-base-1.0).
type SDXLConfig struct {
	// UNet is the U-Net family configuration: 64-wide attention heads, a 2048-wide
	// cross-attention context and the 2816-wide add_embedding input.
	UNet UNetConfig
	// CLIP1 is OpenAI CLIP ViT-L/14 (text_encoder), CLIP2 OpenCLIP ViT-bigG/14
	// (text_encoder_2); both run in penultimate-layer mode, CLIP2 with its text
	// projection.
	CLIP1, CLIP2 CLIPConfig
	// CLIP2PadToken is the pad id of the second tokenizer: OpenCLIP pads with "!" (0).
	CLIP2PadToken int
	// AddTimeEmbedDim is the width of every micro-conditioning time-id embedding (256).
	AddTimeEmbedDim int
	// VAEScale is the latent scaling factor of the VAE (0.13025 for SDXL, 0.18215 for SD 1.5).
	VAEScale float32
	// Scheduler parameters (scaled-linear betas, as the engine's Euler scheduler requires).
	NumTrainSteps      int
	BetaStart, BetaEnd float32
	// TransformerDepth is transformer_layers_per_block: the number of transformer
	// blocks per spatial transformer at 320, 640 and 1280 channels (the last also
	// the middle block).
	TransformerDepth []int
	// ForceZerosForEmptyPrompt makes an unset negative prompt condition on all-zero
	// embeddings instead of the embedding of the empty string (diffusers default for SDXL base).
	ForceZerosForEmptyPrompt bool
}

// DefaultSDXLConfig returns the SDXL base 1.0 configuration.
func DefaultSDXLConfig() SDXLConfig {
	return SDXLConfig{
		UNet:  UNetConfig{HeadDim: 64, ContextDim: 2048, AddEmbedIn: 2816},
		CLIP1: CLIPConfig{Hidden: 768, Heads: 12, Layers: 12, MLP: 3072, SeqLen: 77, Penultimate: true},
		CLIP2: CLIPConfig{Hidden: 1280, Heads: 20, Layers: 32, MLP: 5120, SeqLen: 77, ExactGELU: true,
			ProjDim: 1280, ProjName: "text_projection.weight", Penultimate: true},
		CLIP2PadToken:            0,
		AddTimeEmbedDim:          256,
		VAEScale:                 0.13025,
		NumTrainSteps:            1000,
		BetaStart:                0.00085,
		BetaEnd:                  0.012,
		ForceZerosForEmptyPrompt: true,
	}
}

type sdxlUNetJSON struct {
	AddEmbedType        string  `json:"addition_embed_type"`
	AddTimeEmbedDim     int     `json:"addition_time_embed_dim"`
	CrossAttentionDim   int     `json:"cross_attention_dim"`
	ProjClassEmbedInput int     `json:"projection_class_embeddings_input_dim"`
	BlockOutChannels    []int   `json:"block_out_channels"`
	LayersPerBlock      int     `json:"layers_per_block"`
	TransformerLayers   []int   `json:"transformer_layers_per_block"`
	AttentionHeadDim    []int   `json:"attention_head_dim"`
	InChannels          int     `json:"in_channels"`
	UseLinearProj       bool    `json:"use_linear_projection"`
	NormEps             float64 `json:"norm_eps"`
}

type sdxlTextJSON struct {
	Hidden  int      `json:"hidden_size"`
	Layers  int      `json:"num_hidden_layers"`
	Heads   int      `json:"num_attention_heads"`
	MLP     int      `json:"intermediate_size"`
	Act     string   `json:"hidden_act"`
	ProjDim int      `json:"projection_dim"`
	MaxPos  int      `json:"max_position_embeddings"`
	Arch    []string `json:"architectures"`
}

type sdxlVAEJSON struct {
	Scaling float64 `json:"scaling_factor"`
	Latent  int     `json:"latent_channels"`
	Blocks  []int   `json:"block_out_channels"`
}

type sdxlSchedulerJSON struct {
	Class    string  `json:"_class_name"`
	Schedule string  `json:"beta_schedule"`
	Start    float64 `json:"beta_start"`
	End      float64 `json:"beta_end"`
	Steps    int     `json:"num_train_timesteps"`
	Pred     string  `json:"prediction_type"`
}

type sdxlIndexJSON struct {
	Class      string `json:"_class_name"`
	ForceZeros *bool  `json:"force_zeros_for_empty_prompt"`
}

func readJSONFile(path string, v any) error {
	data, err := os.ReadFile(path) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

// LoadSDXLConfig reads the configuration of a diffusers SDXL folder (model_index.json,
// unet/, text_encoder/, text_encoder_2/, vae/ and scheduler/ config files) and
// validates that it is an SDXL base-family checkpoint this engine can run: an
// unsupported architecture is an error naming the offending field.
func LoadSDXLConfig(dir string) (SDXLConfig, error) {
	cfg := DefaultSDXLConfig()

	var index sdxlIndexJSON
	if err := readJSONFile(filepath.Join(dir, "model_index.json"), &index); err != nil {
		return cfg, fmt.Errorf("sdxl: %w", err)
	}
	if index.Class != "" && index.Class != "StableDiffusionXLPipeline" {
		return cfg, fmt.Errorf("sdxl: model_index.json describes a %s, only StableDiffusionXLPipeline is supported", index.Class)
	}
	if index.ForceZeros != nil {
		cfg.ForceZerosForEmptyPrompt = *index.ForceZeros
	}

	var u sdxlUNetJSON
	if err := readJSONFile(filepath.Join(dir, "unet", "config.json"), &u); err != nil {
		return cfg, fmt.Errorf("sdxl: %w", err)
	}
	switch {
	case u.AddEmbedType != "text_time":
		return cfg, fmt.Errorf("sdxl: unet addition_embed_type is %q, want text_time", u.AddEmbedType)
	case !slices.Equal(u.BlockOutChannels, []int{320, 640, 1280}):
		return cfg, fmt.Errorf("sdxl: unet block_out_channels %v not supported, want [320 640 1280]", u.BlockOutChannels)
	case u.LayersPerBlock != 2:
		return cfg, fmt.Errorf("sdxl: unet layers_per_block %d not supported, want 2", u.LayersPerBlock)
	case u.InChannels != 4:
		return cfg, fmt.Errorf("sdxl: unet in_channels %d not supported, want 4", u.InChannels)
	case u.CrossAttentionDim <= 0:
		return cfg, fmt.Errorf("sdxl: unet cross_attention_dim %d invalid", u.CrossAttentionDim)
	case u.ProjClassEmbedInput <= 0:
		return cfg, fmt.Errorf("sdxl: unet projection_class_embeddings_input_dim %d invalid", u.ProjClassEmbedInput)
	}
	cfg.UNet.ContextDim = u.CrossAttentionDim
	if len(u.TransformerLayers) == 3 {
		cfg.TransformerDepth = u.TransformerLayers
	}
	cfg.UNet.AddEmbedIn = u.ProjClassEmbedInput
	if u.AddTimeEmbedDim > 0 {
		cfg.AddTimeEmbedDim = u.AddTimeEmbedDim
	}
	// diffusers calls the per-level head COUNT attention_head_dim for SDXL: 5, 10, 20
	// heads of width 64 at 320, 640 and 1280 channels.
	if len(u.AttentionHeadDim) == 3 {
		cfg.UNet.HeadDim = u.BlockOutChannels[0] / u.AttentionHeadDim[0]
		for i, ch := range u.BlockOutChannels {
			if ch/u.AttentionHeadDim[i] != cfg.UNet.HeadDim {
				return cfg, fmt.Errorf("sdxl: unet attention heads %v do not give one head width at channels %v", u.AttentionHeadDim, u.BlockOutChannels)
			}
		}
	}
	// the conditioning is 1 pooled vector + 6 time ids
	if want := 1280 + 6*cfg.AddTimeEmbedDim; u.ProjClassEmbedInput != want {
		return cfg, fmt.Errorf("sdxl: unet projection_class_embeddings_input_dim %d != pooled 1280 + 6 x %d", u.ProjClassEmbedInput, cfg.AddTimeEmbedDim)
	}

	text := func(sub string, out *CLIPConfig, projection bool) error {
		var t sdxlTextJSON
		if err := readJSONFile(filepath.Join(dir, sub, "config.json"), &t); err != nil {
			return err
		}
		if t.Hidden <= 0 || t.Layers < 2 || t.Heads <= 0 || t.Hidden%t.Heads != 0 || t.MLP <= 0 {
			return fmt.Errorf("sdxl: %s/config.json has an invalid transformer shape (hidden %d, layers %d, heads %d, intermediate %d)", sub, t.Hidden, t.Layers, t.Heads, t.MLP)
		}
		if t.MaxPos != 0 && t.MaxPos != 77 {
			return fmt.Errorf("sdxl: %s max_position_embeddings %d not supported, want 77", sub, t.MaxPos)
		}
		switch t.Act {
		case "quick_gelu":
			out.ExactGELU = false
		case "gelu":
			out.ExactGELU = true
		default:
			return fmt.Errorf("sdxl: %s hidden_act %q not supported (quick_gelu, gelu)", sub, t.Act)
		}
		out.Hidden, out.Layers, out.Heads, out.MLP, out.SeqLen = t.Hidden, t.Layers, t.Heads, t.MLP, 77
		out.Penultimate = true
		out.ProjDim, out.ProjName = 0, ""
		if projection {
			if t.ProjDim <= 0 {
				return fmt.Errorf("sdxl: %s/config.json has no projection_dim: the second text encoder needs its text projection", sub)
			}
			out.ProjDim, out.ProjName = t.ProjDim, "text_projection.weight"
		}
		return nil
	}
	if err := text("text_encoder", &cfg.CLIP1, false); err != nil {
		return cfg, err
	}
	if err := text("text_encoder_2", &cfg.CLIP2, true); err != nil {
		return cfg, err
	}
	if cfg.CLIP1.Hidden+cfg.CLIP2.Hidden != cfg.UNet.ContextDim {
		return cfg, fmt.Errorf("sdxl: text encoder widths %d + %d do not add up to the U-Net cross_attention_dim %d", cfg.CLIP1.Hidden, cfg.CLIP2.Hidden, cfg.UNet.ContextDim)
	}
	if cfg.CLIP2.ProjDim != 1280 {
		return cfg, fmt.Errorf("sdxl: text projection width %d, the add_embedding expects the pooled embedding to be 1280 wide", cfg.CLIP2.ProjDim)
	}

	var v sdxlVAEJSON
	if err := readJSONFile(filepath.Join(dir, "vae", "config.json"), &v); err != nil {
		return cfg, fmt.Errorf("sdxl: %w", err)
	}
	if v.Latent != 4 || !slices.Equal(v.Blocks, []int{128, 256, 512, 512}) {
		return cfg, fmt.Errorf("sdxl: vae latent_channels %d / block_out_channels %v not supported, want 4 / [128 256 512 512]", v.Latent, v.Blocks)
	}
	if v.Scaling <= 0 {
		return cfg, fmt.Errorf("sdxl: vae scaling_factor %v invalid", v.Scaling)
	}
	cfg.VAEScale = float32(v.Scaling)

	var sc sdxlSchedulerJSON
	if err := readJSONFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), &sc); err != nil {
		return cfg, fmt.Errorf("sdxl: %w", err)
	}
	if sc.Schedule != "scaled_linear" {
		return cfg, fmt.Errorf("sdxl: scheduler beta_schedule %q not supported, want scaled_linear", sc.Schedule)
	}
	if sc.Pred != "" && sc.Pred != "epsilon" {
		return cfg, fmt.Errorf("sdxl: scheduler prediction_type %q not supported, want epsilon", sc.Pred)
	}
	cfg.NumTrainSteps, cfg.BetaStart, cfg.BetaEnd = sc.Steps, float32(sc.Start), float32(sc.End)
	if cfg.NumTrainSteps <= 0 {
		cfg.NumTrainSteps = 1000
	}
	return cfg, nil
}

// sdxlWeightFiles lists the checkpoint file names tried inside a component directory.
var sdxlWeightFiles = map[string][]string{
	"unet":           {"diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"},
	"vae":            {"diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"},
	"text_encoder":   {"model.fp16.safetensors", "model.safetensors"},
	"text_encoder_2": {"model.fp16.safetensors", "model.safetensors"},
}

// findSDXLWeights returns the safetensors file of a component of the folder.
func findSDXLWeights(dir, component string) (string, error) {
	names, ok := sdxlWeightFiles[component]
	if !ok {
		return "", fmt.Errorf("sdxl: unknown component %q", component)
	}
	for _, n := range names {
		p := filepath.Join(dir, component, n)
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p, nil
		}
	}
	return "", fmt.Errorf("sdxl: no weights for %s in %s (looked for %v; pickle .bin/.ckpt files are not supported)", component, filepath.Join(dir, component), names)
}
