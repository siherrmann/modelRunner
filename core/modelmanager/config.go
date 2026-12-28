// Package modelmanager owns a catalogue of several models and switches
// between them: only the active model is loaded, a switch unloads the previous
// one (parking its KV prefix cache in host RAM), loads the next one at its
// minimal VRAM floor and promotes it to full residency in the background.
//
// The host application (an agent, a server) never touches that machinery. It
// builds a Manager from a Config, calls ActivateModel(id), and receives the
// freshly loaded pipeline through the Options hooks (Prepare, OnActivate) so it
// can swap whatever it builds on top of it (a scheduler, a chat template).
package modelmanager

import (
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/model"
)

// SamplingJSON is one model sampling settings, as the config file spells them.
type SamplingJSON struct {
	Temperature       float32 `json:"temperature"`
	TopP              float32 `json:"topP"`
	TopK              int     `json:"topK,omitempty"`
	RepetitionPenalty float32 `json:"repetitionPenalty"`
}

// ModelConfig is one entry of the "models" array of a host config file (the
// keys match coder.json). It is turned into a model.Model by NewManager, which
// defaults the fields left out.
type ModelConfig struct {
	ID          string  `json:"id"`
	DisplayName string  `json:"displayName"`
	Path        string  `json:"path"`
	Quant       string  `json:"quant"`
	WeightQuant string  `json:"weightQuant,omitempty"` // empty = native quantization as stored (default); "q8_0", "q6_k", "q4_1", "q4_k" convert every larger weight, "native" none
	KVQuant     string  `json:"kvQuant,omitempty"`     // "q8_0" default when empty
	KVOffload   string  `json:"kvOffload,omitempty"`   // "memory" default when empty; "ram" leaves the VRAM to the weights, "disk" only on devices that map host memory
	PinnedRatio float64 `json:"pinnedRatio,omitempty"` // 0 (default) = no pinned pinned rows
	// LoRARank > 0 loads the model with a low-rank adapter branch of that rank compiled in, so a
	// trained adapter (gpuer/core/learn/adapter) can be installed and swapped without a reload. 0
	// (default) loads exactly the programs the model always had.
	LoRARank int `json:"loraRank,omitempty"`
	// LoRATargets are the projections that carry the adapter (substrings such as "attn_q"); empty
	// means all of them. A short list keeps most of the inference speed.
	LoRATargets []string `json:"loraTargets,omitempty"`
	// LoRAMinLayer is the first layer that carries the adapter (the trainer's -min-layer); 0: all.
	LoRAMinLayer int `json:"loraMinLayer,omitempty"`

	// KVBudgetMB is how much VRAM the KV cache of this model may take, and
	// MaxBatch how many conversations share it. The context window of one
	// conversation is the largest power of two that fits: budget / batch / what a
	// token costs this model. Left out: 2560 MB, and DEFAULT_MAX_BATCH rows.
	KVBudgetMB int `json:"kvBudgetMB,omitempty"`
	MaxBatch   int `json:"maxBatch,omitempty"`
	// ContextLength fixes the window instead of letting the budget choose the
	// largest one. Left out: the largest power of two the budget allows.
	ContextLength int `json:"contextLength,omitempty"`

	// Sampling is how this model generates free text. Left out, DefaultSampling.
	Sampling *SamplingJSON `json:"sampling,omitempty"`
	// PromptAddendum is a few lines, one string each, the host tells every agent
	// on top of its own instructions when this model is the active one.
	PromptAddendum []string `json:"promptAddendum,omitempty"`
}

// Config is a set of models and which one is the default. Its json keys match
// the "models" and "defaultModel" keys of coder.json.
type Config struct {
	Models       []ModelConfig `json:"models"`
	DefaultModel string        `json:"defaultModel,omitempty"`
}

// kvBudgetBytes is the KV budget of a model with KVBudgetMB set, or the default
// of 2.5 GB. The cache is quantized (q8_0), so 2.5 GB holds twice the context
// 4 GB of fp32 did.
func kvBudgetBytes(mb int) int64 {
	if mb <= 0 {
		return 2560 << 20
	}
	return int64(mb) << 20
}

// DefaultSampling is what a model without a "sampling" entry uses.
var DefaultSampling = model.Sampling{Temperature: 0.2, TopP: 0.9, RepetitionPenalty: 1.1}

// SamplingConfig is the sampler configuration of s, which a host hands the
// runner of the model.
func SamplingConfig(s model.Sampling) text.SamplingConfig {
	return text.SamplingConfig{
		Temperature: s.Temperature, TopK: s.TopK, TopP: s.TopP, MinP: s.MinP,
		RepetitionPenalty: s.RepetitionPenalty, FrequencyPenalty: s.FrequencyPenalty, PresencePenalty: s.PresencePenalty,
		Seed: s.Seed,
	}
}

// buildModels validates cfg and returns the models by id, their display order
// and the default id, which is marked Default. An unknown or empty
// DefaultModel falls back to the first model.
func buildModels(cfg Config) (models map[string]model.Model, order []string, defaultID string, err error) {
	if len(cfg.Models) == 0 {
		return nil, nil, "", fmt.Errorf("modelmanager: needs at least one model")
	}
	models = make(map[string]model.Model, len(cfg.Models))
	order = make([]string, 0, len(cfg.Models))
	for _, c := range cfg.Models {
		if c.ID == "" || c.Path == "" {
			return nil, nil, "", fmt.Errorf("modelmanager: every model needs an id and a path (got %+v)", c)
		}
		if _, dup := models[c.ID]; dup {
			return nil, nil, "", fmt.Errorf("modelmanager: duplicate model id %q", c.ID)
		}
		if _, err := core.ParseKVOffload(c.KVOffload); err != nil {
			return nil, nil, "", fmt.Errorf("modelmanager: model %q: %w", c.ID, err)
		}
		kvQuant := c.KVQuant
		if kvQuant == "" {
			kvQuant = "q8_0"
		}
		sampling := DefaultSampling
		if s := c.Sampling; s != nil {
			sampling = model.Sampling{Temperature: s.Temperature, TopP: s.TopP, TopK: s.TopK, RepetitionPenalty: s.RepetitionPenalty}
		}
		models[c.ID] = model.Model{
			ID:           c.ID,
			Kind:         model.KIND_COMPLETION,
			Name:         c.DisplayName,
			Path:         c.Path,
			Quant:        c.Quant,
			WeightQuant:  c.WeightQuant,
			KVQuant:      kvQuant,
			KVOffload:    c.KVOffload,
			PinnedRatio:  c.PinnedRatio,
			LoRARank:     c.LoRARank,
			LoRATargets:  c.LoRATargets,
			LoRAMinLayer: c.LoRAMinLayer,

			KVBudgetBytes:  kvBudgetBytes(c.KVBudgetMB),
			MaxBatch:       c.MaxBatch,
			ContextLength:  c.ContextLength,
			Sampling:       &sampling,
			PromptAddendum: strings.TrimSpace(strings.Join(c.PromptAddendum, "\n")),
		}
		order = append(order, c.ID)
	}
	defaultID = cfg.DefaultModel
	if _, ok := models[defaultID]; !ok {
		defaultID = order[0]
	}
	d := models[defaultID]
	d.Default = true
	models[defaultID] = d
	return models, order, defaultID, nil
}
