package vlm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// hfVisionConfigJSON mirrors the "vision_config" object inside a Qwen2.5-VL
// HF-native config.json (e.g. olmOCR-2-7B-1025/config.json) -- just the
// fields LoadQwen25VLVisionConfigFromHF actually needs. Deliberately
// self-contained rather than reusing formats/safetensors' own hfConfigJSON:
// that struct is scoped to the TEXT backbone's config extraction (no
// vision_config field at all) and lives in a different package this one
// shouldn't reach into just to duplicate a handful of int fields.
type hfVisionConfigJSON struct {
	Depth               int    `json:"depth"`
	FullattBlockIndexes []int  `json:"fullatt_block_indexes"`
	HiddenAct           string `json:"hidden_act"`
	HiddenSize          int    `json:"hidden_size"`
	IntermediateSize    int    `json:"intermediate_size"`
	NumHeads            int    `json:"num_heads"`
	OutHiddenSize       int    `json:"out_hidden_size"`
	PatchSize           int    `json:"patch_size"`
	WindowSize          int    `json:"window_size"`
}

type hfRootConfigJSON struct {
	VisionConfig *hfVisionConfigJSON `json:"vision_config"`
}

// TODO: add comment
func LoadQwen25VLVisionConfigFromHF(configPath string) (*Qwen25VLVisionConfig, error) {
	if fi, err := os.Stat(configPath); err == nil && fi.IsDir() {
		configPath = filepath.Join(configPath, "config.json")
	}
	data, err := os.ReadFile(configPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: reading %q: %w", configPath, err)
	}
	var root hfRootConfigJSON
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: parsing %q: %w", configPath, err)
	}
	vc := root.VisionConfig
	if vc == nil {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: %q has no vision_config section", configPath)
	}
	if vc.HiddenAct != "" && vc.HiddenAct != "silu" {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: expected vision_config.hidden_act=silu (this encoder only implements a SiLU/SwiGLU vision MLP), got %q", vc.HiddenAct)
	}

	cfg := &Qwen25VLVisionConfig{
		EmbeddingDim: vc.HiddenSize,
		Depth:        vc.Depth,
		NumHeads:     vc.NumHeads,
		InterDim:     vc.IntermediateSize,
		PatchSize:    vc.PatchSize,
		OutHiddenDim: vc.OutHiddenSize,
		NormEps:      1e-6,
		WindowSize:   vc.WindowSize,
	}
	if cfg.WindowSize <= 0 {
		cfg.WindowSize = DEFAULT_QWEN_25_VL_WINDOW_SIZE
	}

	if cfg.NumHeads <= 0 || cfg.EmbeddingDim%cfg.NumHeads != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: hidden_size %d not divisible by num_heads %d", cfg.EmbeddingDim, cfg.NumHeads)
	}
	if cfg.HeadDim()%4 != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: head_dim %d must be a multiple of 4 (2D rope splits it into quarters)", cfg.HeadDim())
	}

	if len(vc.FullattBlockIndexes) == 0 || cfg.Depth <= 0 || cfg.Depth%len(vc.FullattBlockIndexes) != 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: depth %d not evenly divided by len(fullatt_block_indexes) %d", cfg.Depth, len(vc.FullattBlockIndexes))
	}
	cfg.WAPattern = cfg.Depth / len(vc.FullattBlockIndexes)
	for i, want := range vc.FullattBlockIndexes {
		got := (i+1)*cfg.WAPattern - 1
		if got != want {
			return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: fullatt_block_indexes %v is not evenly spaced every %d layers (expected index %d at position %d, got %d)",
				vc.FullattBlockIndexes, cfg.WAPattern, got, i, want)
		}
	}
	if cfg.WAPattern <= 0 {
		return nil, fmt.Errorf("LoadQwen25VLVisionConfigFromHF: derived WAPattern %d is not positive", cfg.WAPattern)
	}

	return cfg, nil
}

// hfRopeScalingConfigJSON reads just enough of an HF config.json to recover M-RoPE's frequency-section split -- the safetensors counterpart
// to a GGUF's "<arch>.rope.dimension_sections" metadata key. Qwen2.5-VL has it as rope_scaling.mrope_section at the top level, newer
// checkpoints (Qwen 4) in text_config.rope_parameters.
type hfRopeScalingConfigJSON struct {
	RopeScaling hfMRoPESection `json:"rope_scaling"`
	Text        struct {
		RopeParameters hfMRoPESection `json:"rope_parameters"`
	} `json:"text_config"`
}

type hfMRoPESection struct {
	MRoPESection []int `json:"mrope_section"`
}

// readMRoPESectionsFromHFConfig returns the frequencies of the T and the H axis from the config.json of a checkpoint directory.
func readMRoPESectionsFromHFConfig(checkpointDir string) ([2]int, error) {
	data, err := os.ReadFile(filepath.Join(checkpointDir, "config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return [2]int{}, fmt.Errorf("reading config.json: %w", err)
	}
	var hf hfRopeScalingConfigJSON
	if err := json.Unmarshal(data, &hf); err != nil {
		return [2]int{}, fmt.Errorf("parsing config.json: %w", err)
	}
	for _, sec := range [][]int{hf.RopeScaling.MRoPESection, hf.Text.RopeParameters.MRoPESection} {
		if len(sec) >= 2 {
			return [2]int{sec[0], sec[1]}, nil
		}
	}
	return [2]int{}, fmt.Errorf("config.json is missing rope_scaling.mrope_section (M-RoPE frequency-section split)")
}
