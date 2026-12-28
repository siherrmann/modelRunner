package vlm

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// senses are the towers of one file or checkpoint directory; nil fields are towers it does not have.
type senses struct {
	eyes *eyes
	ears *ears
}

// GiveSenses lets a loaded language model see and hear when the towers that belong to it are there: in its own checkpoint, or next to it as an
// mmproj file or a Hugging Face checkpoint of the same model. A model without them stays a text model. The error names the towers that could
// not be read; the model works without them.
func GiveSenses(mr *llm.ModelRunner, modelPath string) error {
	return giveSenses(mr, towerPaths(modelPath))
}

// GiveSensesFrom is GiveSenses with the towers of an mmproj file or checkpoint directory that is somewhere else. It is an error when they do
// not belong to the model.
func GiveSensesFrom(mr *llm.ModelRunner, towerPath string) error {
	if err := giveSenses(mr, []string{towerPath}); err != nil {
		return err
	}
	if mr.Sight == nil && mr.Hearing == nil {
		return fmt.Errorf("%s has no tower for this model", towerPath)
	}
	return nil
}

// giveSenses takes the towers of the first path that has some for the model.
func giveSenses(mr *llm.ModelRunner, paths []string) error {
	if mr == nil || mr.Tokenizer == nil || mr.Extractor == nil {
		return errors.New("no language model with a tokenizer is loaded")
	}
	var failed error
	for _, path := range paths {
		found, err := openSenses(path, mr)
		if err != nil {
			failed = errors.Join(failed, fmt.Errorf("tower %s: %w", path, err))
		}
		fits := func(width int, token string) bool {
			return width == int(mr.Extractor.GetModelConfig().EmbeddingDim) && mr.Tokenizer.LookupToken(token) >= 0
		}
		if e := found.eyes; e != nil && fits(e.width, e.token) {
			mr.Sight = newSight(mr.Gpuer, e)
		}
		if e := found.ears; e != nil && fits(e.width, e.token) {
			mr.Hearing = newHearing(mr.Gpuer, e)
		}
		if mr.Sight != nil || mr.Hearing != nil {
			return nil
		}
	}
	return failed
}

// towerPaths are the places a model's towers can be: its own directory, then mmproj files and checkpoint directories next to it, those whose
// name has most in common with the model's first.
func towerPaths(modelPath string) []string {
	info, err := os.Stat(modelPath)
	if err != nil {
		return nil
	}
	dir := modelPath
	if !info.IsDir() {
		dir = filepath.Dir(modelPath)
	}
	var paths []string
	if isCheckpoint(dir) {
		paths = append(paths, dir)
	}
	if info.IsDir() {
		return paths
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return paths
	}
	own, shared := strings.ToLower(filepath.Base(modelPath)), map[string]int{}
	var near []string
	for _, entry := range entries {
		name, path := strings.ToLower(entry.Name()), filepath.Join(dir, entry.Name())
		if (strings.HasPrefix(name, "mmproj") && strings.HasSuffix(name, ".gguf")) || isCheckpoint(path) {
			near = append(near, path)
			shared[path] = commonPrefix(own, strings.TrimPrefix(name, "mmproj-"))
		}
	}
	sort.SliceStable(near, func(a, b int) bool { return shared[near[a]] > shared[near[b]] })
	return append(paths, near...)
}

// isCheckpoint reports whether dir is a Hugging Face checkpoint directory.
func isCheckpoint(dir string) bool {
	info, err := os.Stat(filepath.Join(dir, "config.json"))
	return err == nil && !info.IsDir()
}

// commonPrefix is the length of the beginning a and b share.
func commonPrefix(a, b string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// openSenses reads what towers are at path. Those of another kind of model are left out.
func openSenses(path string, mr *llm.ModelRunner) (senses, error) {
	if strings.HasSuffix(strings.ToLower(path), ".gguf") {
		return openProjector(path, mr)
	}
	return openCheckpoint(path, mr)
}

// openProjector is openSenses for an mmproj file.
func openProjector(path string, mr *llm.ModelRunner) (out senses, err error) {
	f, err := mmproj.Open(path)
	if err != nil {
		return out, err
	}
	defer f.Close()
	cfg, vision, audio := mr.Extractor.GetModelConfig(), f.Config(mmproj.VISION), f.Config(mmproj.AUDIO)
	fits := func(c *mmproj.EncoderConfig) bool {
		return c != nil && (c.ProjectionDim <= 0 || c.ProjectionDim == int(cfg.EmbeddingDim))
	}
	if fits(vision) {
		switch {
		case vision.ProjectorType == "gemma4v" && isArch(cfg, "gemma4"):
			out.eyes, err = gemma4Eyes("", path)
		case vision.ProjectorType == "qwen2.5vl_merger" && isArch(cfg, "qwen2vl", "qwen25vl"):
			out.eyes, err = qwen25Eyes(projectorQwen25(path), mr)
		case vision.ProjectorType == "idefics3" && isArch(cfg, "llama"):
			out.eyes, err = idefics3Eyes(path, vision, int(cfg.EmbeddingDim))
		case vision.ProjectorType == "pixtral" && isArch(cfg, "nemochonk"):
			out.eyes, err = pixtralEyes(path)
		}
	}
	if err == nil && fits(audio) && isArch(cfg, "gemma4") {
		out.ears, err = gemma4Ears("", path)
	}
	return out, err
}

// openCheckpoint is openSenses for a Hugging Face checkpoint directory.
func openCheckpoint(dir string, mr *llm.ModelRunner) (out senses, err error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json")) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return out, err
	}
	var hf struct {
		ModelType string          `json:"model_type"`
		Layers    int             `json:"num_hidden_layers"` // of a checkpoint without text_config
		Vision    json.RawMessage `json:"vision_config"`
		Audio     json.RawMessage `json:"audio_config"`
		Text      struct {
			Layers int `json:"num_hidden_layers"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &hf); err != nil {
		return out, fmt.Errorf("config.json: %w", err)
	}
	cfg := mr.Extractor.GetModelConfig()
	if layers := max(hf.Layers, hf.Text.Layers); layers != int(cfg.BlockCount) {
		return out, nil // another size of the same family
	}
	has := func(tower json.RawMessage) bool { return len(tower) > 0 && string(tower) != "null" }
	weights := filepath.Join(dir, "model.safetensors")
	if has(hf.Vision) {
		switch {
		case hf.ModelType == "gemma4" && isArch(cfg, "gemma4"):
			out.eyes, err = gemma4Eyes(weights, "")
		case hf.ModelType == "qwen2_5_vl" && isArch(cfg, "qwen2vl", "qwen25vl"):
			out.eyes, err = qwen25Eyes(checkpointQwen25(dir), mr)
		case strings.HasPrefix(hf.ModelType, "qwen4") && cfg.Architecture == "qwen4":
			out.eyes, err = qwen4Eyes(dir)
		}
	}
	if err == nil && has(hf.Audio) && hf.ModelType == "gemma4" && isArch(cfg, "gemma4") {
		out.ears, err = gemma4Ears(weights, "")
	}
	return out, err
}

// isArch reports whether the architecture of a model starts with one of names, whatever separators it is written with.
func isArch(cfg formats.ModelConfig, names ...string) bool {
	arch := strings.NewReplacer("-", "", "_", "", ".", "").Replace(strings.ToLower(cfg.Architecture))
	for _, n := range names {
		if strings.HasPrefix(arch, n) {
			return true
		}
	}
	return false
}
