package vlm

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// Qwen3VLVisionConfig is the shape of the Qwen3-VL vision tower, which Qwen 4 uses too: LayerNorm blocks with a plain GELU feed forward, full
// attention everywhere and a learned position table that is resized to the image.
type Qwen3VLVisionConfig struct {
	EmbeddingDim, Depth, NumHeads, InterDim int
	PositionGrid                            int // the position table has PositionGrid x PositionGrid entries
	Merge                                   int // Merge x Merge patches become one token
	OutHiddenDim                            int
}

// HeadDim is the width of one attention head.
func (c Qwen3VLVisionConfig) HeadDim() int { return c.EmbeddingDim / c.NumHeads }

// Qwen3VLCheckpoint is what the files next to a Hugging Face checkpoint say about its images.
type Qwen3VLCheckpoint struct {
	Vision        Qwen3VLVisionConfig
	Preprocess    mediaimage.Qwen2VLPreprocessConfig
	Positions     MRoPEConfig
	MRoPESections [2]int // frequencies of the T and the H axis
}

// LoadQwen3VLCheckpoint reads config.json and preprocessor_config.json of a checkpoint directory.
func LoadQwen3VLCheckpoint(dir string) (*Qwen3VLCheckpoint, error) {
	var c struct {
		ImageToken  int32 `json:"image_token_id"`
		VideoToken  int32 `json:"video_token_id"`
		VisionStart int32 `json:"vision_start_token_id"`
		Vision      *struct {
			Depth        int    `json:"depth"`
			Deepstack    []int  `json:"deepstack_visual_indexes"`
			HiddenAct    string `json:"hidden_act"`
			Hidden       int    `json:"hidden_size"`
			Intermediate int    `json:"intermediate_size"`
			Heads        int    `json:"num_heads"`
			Positions    int    `json:"num_position_embeddings"`
			OutHidden    int    `json:"out_hidden_size"`
		} `json:"vision_config"`
	}
	var p struct {
		Size struct {
			Longest  int `json:"longest_edge"`
			Shortest int `json:"shortest_edge"`
		} `json:"size"`
		Patch    int       `json:"patch_size"`
		Temporal int       `json:"temporal_patch_size"`
		Merge    int       `json:"merge_size"`
		Mean     []float32 `json:"image_mean"`
		Std      []float32 `json:"image_std"`
	}
	for name, dst := range map[string]any{"config.json": &c, "preprocessor_config.json": &p} {
		data, err := os.ReadFile(filepath.Join(dir, name)) // #nosec G304 -- a file of the checkpoint the caller names
		if err != nil {
			return nil, fmt.Errorf("qwen3vl: %w", err)
		}
		if err := json.Unmarshal(data, dst); err != nil {
			return nil, fmt.Errorf("qwen3vl: %s: %w", name, err)
		}
	}
	v := c.Vision
	if v == nil || v.Depth <= 0 || v.Heads <= 0 || v.Intermediate <= 0 || v.OutHidden <= 0 || v.Hidden <= 0 || v.Hidden%(4*v.Heads) != 0 {
		return nil, fmt.Errorf("qwen3vl: %s has no usable vision_config (heads must be a multiple of 4 wide)", dir)
	}
	grid := int(math.Round(math.Sqrt(float64(v.Positions))))
	if grid < 2 || grid*grid != v.Positions || v.HiddenAct != "gelu_pytorch_tanh" || len(v.Deepstack) > 0 {
		return nil, fmt.Errorf("qwen3vl: this tower has %d positions, activation %q and deepstack layers %v; supported are a square position table, gelu_pytorch_tanh and no deepstack",
			v.Positions, v.HiddenAct, v.Deepstack)
	}
	if p.Patch <= 0 || p.Temporal <= 0 || p.Merge <= 0 || len(p.Mean) != 3 || len(p.Std) != 3 || p.Size.Longest < p.Size.Shortest || p.Size.Shortest <= 0 {
		return nil, fmt.Errorf("qwen3vl: preprocessor_config.json of %s is incomplete", dir)
	}
	sections, err := readMRoPESectionsFromHFConfig(dir)
	if err != nil {
		return nil, fmt.Errorf("qwen3vl: %w", err)
	}
	return &Qwen3VLCheckpoint{
		Vision: Qwen3VLVisionConfig{EmbeddingDim: v.Hidden, Depth: v.Depth, NumHeads: v.Heads, InterDim: v.Intermediate, PositionGrid: grid, Merge: p.Merge, OutHiddenDim: v.OutHidden},
		Preprocess: mediaimage.Qwen2VLPreprocessConfig{PatchSize: p.Patch, TemporalPatchSize: p.Temporal, MergeSize: p.Merge,
			MinPixels: p.Size.Shortest, MaxPixels: p.Size.Longest, ImageMean: p.Mean, ImageStd: p.Std},
		Positions:     MRoPEConfig{SpatialMergeSize: p.Merge, ImageTokenID: c.ImageToken, VideoTokenID: c.VideoToken, VisionStartTokenID: c.VisionStart},
		MRoPESections: sections,
	}, nil
}
