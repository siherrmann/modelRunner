package llm

import (
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
)

// stackKind names the graphs.Stack a model runs.
type stackKind int

const (
	STACK_NONE       stackKind = iota // no graph for this architecture
	STACK_LLAMA                       // LLaMA, Mistral, Qwen 2/3, SmolLM, Phi, Gemma 1/2
	STACK_GEMMA_4_E                   // Gemma 4 with per-layer embeddings (E2B, E4B)
	STACK_GEMMA_4_A                   // Gemma 4 with experts instead
	STACK_QWEN_35                     // the DeltaNet / attention hybrid
	STACK_QWEN_4                      // the same hybrid with hyper-connections, routed experts and sparse attention
	STACK_INKLING                     // residual sources, a loop over the middle layers and short convolutions
	STACK_FLINT                       // routed experts and attention sinks
	STACK_NEMO_CHONK                  // delta products and attention without positions, residual streams, routed experts in a latent space
)

// family is everything the runner has to know about an architecture beyond the sizes in its configuration. It is the only place that looks at
// architecture names to choose a path; the rest asks for the property it needs. Whatever is not listed as a property -- quantized KV cache, KV
// and weight offloading, prefix cache, chunk store, batching, speculation -- works the same for every family.
type family struct {
	stack     stackKind
	recurrent bool // some layers keep a state per sequence besides K/V (stateShape), which only resumes from checkpoints
	routed    bool // experts are chosen per token and read through the expert store
	rotations bool // the graph can undo Hadamard-folded weights
	images    bool // image rows can take the place of token embeddings
	mrope     bool // the graph can rotate by three-axis positions
	adapters  bool // the graph has a LoRA branch
	normed    bool // the stack ends with the final norm
}

// familyOf describes a model by its configuration. perLayerEmbeddings: the model has a per-layer embedding table (Gemma 4 E).
func familyOf(cfg formats.ModelConfig, perLayerEmbeddings bool) family {
	arch := strings.ToLower(cfg.Architecture)
	has := func(names ...string) bool {
		for _, n := range names {
			if strings.Contains(arch, n) {
				return true
			}
		}
		return false
	}
	gemma4, hybrid := has("gemma4", "gemma-4"), len(cfg.LayerIsLinearAttn) > 0
	f := family{images: true, adapters: true}
	switch {
	case cfg.Qwen4 != nil:
		f.stack, f.recurrent, f.routed, f.rotations, f.mrope, f.normed = STACK_QWEN_4, hybrid, true, true, true, true
	case cfg.NemoChonk != nil:
		f.stack, f.recurrent, f.routed, f.normed, f.adapters = STACK_NEMO_CHONK, hybrid, true, true, false
	case cfg.Inkling != nil:
		f.stack, f.recurrent, f.routed = STACK_INKLING, true, true
	case gemma4 && perLayerEmbeddings:
		f.stack = STACK_GEMMA_4_E
	case gemma4 && (has("gemma4a", "gemma-4-a") || cfg.ExpertCount > 0):
		f.stack = STACK_GEMMA_4_A
	case has("qwen35", "qwen3.5", "qwen3_5") && hybrid:
		f.stack, f.recurrent, f.rotations, f.mrope = STACK_QWEN_35, true, true, true
	case has("llama", "mistral", "qwen", "smol", "phi", "gemma") && !hybrid:
		f.stack, f.mrope = STACK_LLAMA, true
	case cfg.RoutedExperts > 0:
		f.stack, f.routed = STACK_FLINT, true
	}
	return f
}

// hasPerLayerEmbeddings reports whether the model has a per-layer embedding table. Qwen 4 stores its hashed n-gram table under the same name.
func hasPerLayerEmbeddings(extractor formats.LayerWeightExtractor, cfg formats.ModelConfig) bool {
	_, ok := extractor.GetTensorInfo("per_layer_token_embd.weight")
	return ok && cfg.Qwen4 == nil
}

// family describes the loaded model.
func (mr *ModelRunner) family() family {
	return familyOf(mr.Extractor.GetModelConfig(), mr.pleEmbedder != nil)
}

// request is what a call asks of the graph beyond text generation.
type request struct {
	images, mrope, adapters bool
}

// supports reports what this family's graph cannot do of a request.
func (f family) supports(r request) error {
	var missing []string
	for _, c := range []struct {
		asked, can bool
		name       string
	}{
		{r.images, f.images, "images"},
		{r.mrope, f.mrope, "three-axis (M-RoPE) positions"},
		{r.adapters, f.adapters, "LoRA adapters"},
	} {
		if c.asked && !c.can {
			missing = append(missing, c.name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("this architecture's graph does not support %s", strings.Join(missing, ", "))
	}
	return nil
}
