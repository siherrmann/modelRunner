package arch

import (
	"fmt"
	"sort"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/training/ops"
)

// PresetFunc builds a Spec from the checkpoint's model description (formats.ModelConfig, parsed once by modelrunner/formats) and its
// Hadamard folding (nil for an ordinary checkpoint); vocab is the number of embedding rows. A preset reads the values the description
// carries as stated (the plain dimensions and the "stated" group of ModelConfig) and sets the defaults of its family.
type PresetFunc func(c formats.ModelConfig, h *formats.Hadamard, vocab int) (Spec, error)

var presets = map[string]PresetFunc{}

// Register adds a family preset. A new architecture is one call to Register
// from an init() or from the application; nothing in the executor changes.
func Register(archName string, f PresetFunc) { presets[archName] = f }

// Families lists the registered architecture names.
func Families() []string {
	var n []string
	for k := range presets {
		n = append(n, k)
	}
	sort.Strings(n)
	return n
}

// FromConfig runs the preset of the checkpoint's architecture.
func FromConfig(c formats.ModelConfig, h *formats.Hadamard, vocab int) (Spec, error) {
	f, ok := presets[c.Architecture]
	if !ok {
		return Spec{}, fmt.Errorf("arch: no preset for architecture %q (registered: %v)", c.Architecture, Families())
	}
	s, err := f(c, h, vocab)
	if err != nil {
		return s, err
	}
	perLayerFFN(&s, c.LayerIntermediateDims)
	return s, nil
}

// perLayerFFN applies stated per-layer dense FFN widths (feed_forward_length as
// an array, e.g. Gemma 4 E2B) that differ from the model-wide width. MoE layers
// keep their own widths from Spec.MoE.
func perLayerFFN(s *Spec, dims []uint32) {
	if len(dims) != s.Layers {
		return
	}
	differs := false
	for _, d := range dims {
		if d > 0 && int(d) != s.FFN {
			differs = true
		}
	}
	if !differs {
		return
	}
	if s.PerLayer == nil {
		s.PerLayer = make([]LayerSpec, s.Layers)
	}
	for i, d := range dims {
		if d > 0 && !s.PerLayer[i].MoE {
			s.PerLayer[i].FFN = int(d)
		}
	}
}

// or returns v, or def when v is zero (the key is absent).
func or[T int | float64](v, def T) T {
	if v == 0 {
		return def
	}
	return v
}

// base reads the values every llama.cpp architecture shares.
func base(c formats.ModelConfig, vocab int) Spec {
	s := Spec{
		Name: c.Architecture, Family: c.Architecture, Vocab: vocab,
		Hidden: int(c.EmbeddingDim),
		Layers: int(c.TotalBlockCount),
		NHeads: int(c.HeadCount),
		FFN:    int(c.IntermediateDim),
		Eps:    float32(or(float64(c.RMSNormEPS), 1e-5)),
		Norm:   NormRMS, Gated: true, Act: ops.ActSiLU,
		RopeTheta: or(float64(c.RopeTheta), 10000),
		RotaryDim: int(c.RopeDimensionCount),
	}
	s.NKV = or(int(c.KVHeadCount), s.NHeads)
	s.HeadDim = int(c.KeyLength)
	if s.HeadDim == 0 && s.NHeads > 0 {
		s.HeadDim = s.Hidden / s.NHeads
	}
	return s
}

func init() {
	// LLaMA / Mistral / SmolLM / TinyLlama: no QK-norm, no sandwich norm, no
	// bias. llama.cpp's converter permutes Q/K rows for this family, so the
	// GGUF layout pairs elements (2i, 2i+1): RoPEInterleaved.
	Register("llama", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
		s := base(c, vocab)
		s.RopeStyle = ops.RoPEInterleaved
		return s, nil
	})

	// Qwen2 / Qwen2.5: LLaMA-shaped plus bias on Q/K/V, NeoX rope layout.
	Register("qwen2", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
		s := base(c, vocab)
		s.QKVBias = true
		s.RopeStyle = ops.RoPENeoX
		return s, nil
	})

	// Qwen3: drops the bias, adds per-head QK-norm.
	Register("qwen3", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
		s := base(c, vocab)
		s.QKNorm = true
		s.RopeStyle = ops.RoPENeoX
		return s, nil
	})

	// Gemma 2: sandwich norms, GeGLU, embedding scale, tied head, attention and
	// final softcap, alternating sliding-window / global layers.
	//
	// NormRMS, not NormRMSGemma: llama.cpp's converter folds Gemma's "+1" into
	// the stored norm weights, so a GGUF holds the effective scale already.
	// (A Hugging Face safetensors loader would set NormRMSGemma instead.)
	Register("gemma2", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
		s := base(c, vocab)
		s.Act = ops.ActGELUTanh
		s.PostAttnNorm, s.PostFFNNorm = true, true
		s.RopeStyle = ops.RoPENeoX
		s.EmbedScale = Sqrt32(s.Hidden)
		s.TiedHead = true
		s.AttnSoftcap = c.AttnSoftcapping
		s.FinalSoftcap = c.FinalLogitSoftcapping
		win := int(c.SlidingWindow)
		s.PerLayer = make([]LayerSpec, s.Layers)
		for i := range s.PerLayer {
			if i%2 == 0 {
				s.PerLayer[i].Window = win
			}
		}
		return s, nil
	})

	// Gemma 3: Gemma 2's shape with QK-norm, no softcaps, and a 5:1
	// local:global pattern where local layers use rope theta 10000.
	Register("gemma3", func(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
		s := base(c, vocab)
		s.Act = ops.ActGELUTanh
		s.QKNorm = true
		s.PostAttnNorm, s.PostFFNNorm = true, true
		s.RopeStyle = ops.RoPENeoX
		s.EmbedScale = Sqrt32(s.Hidden)
		s.TiedHead = true
		win := int(c.SlidingWindow)
		localTheta := or(float64(c.RopeThetaSWA), 10000)
		s.PerLayer = make([]LayerSpec, s.Layers)
		for i := range s.PerLayer {
			if (i+1)%6 != 0 { // local layer
				s.PerLayer[i].Window = win
				s.PerLayer[i].RopeTheta = localTheta
			}
		}
		return s, nil
	})
}
