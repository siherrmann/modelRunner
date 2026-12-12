package arch

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/training/ops"
)

// Recursive Flint (flint-int4-gguf): a 49-layer sparse decoder. Per layer
//
//   - attention with per-head QK RMSNorm, GQA (32 heads over 4 KV heads, head dim 128, q width 4096 over hidden 2048), a learned
//     attention sink per query head in the softmax denominator, no value norm and no sandwich norms;
//   - two kinds of layers by flint.attention.rope_pattern / sliding_window_pattern: pattern true = sliding window (513) WITH RoPE
//     (NeoX half-split pairs, theta 10000), pattern false = global attention WITHOUT positional encoding (NoPE);
//   - the first flint.leading_dense_block_count layers have a dense SwiGLU MLP; the rest a routed-expert block: sigmoid router over 256
//     experts, top-6 on the raw logits, renormalised scores, SwiGLU experts of width 512, plus a shared dense SwiGLU of width 1024.
//
// The numbers mirror modelrunner's graphs/flint.go and the moe kernels (platform/cpu/math/kernels_moe.go).
func flint(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
	s := base(c, vocab)
	s.Act = ops.ActSiLU
	s.QKNorm = true
	s.RopeStyle = ops.RoPENeoX // modelrunner: ggufArchUsesNeoXRope("flint") = half-split pairs
	s.TiedHead = false
	window := int(c.SlidingWindow)
	rope := c.RopePattern
	if len(rope) < s.Layers {
		return Spec{}, fmt.Errorf("arch flint: metadata has no rope_pattern for %d layers", s.Layers)
	}
	swa := c.SlidingWindowPattern
	if len(swa) < s.Layers {
		return Spec{}, fmt.Errorf("arch flint: metadata has no sliding_window_pattern for %d layers", s.Layers)
	}
	dense := int(c.LeadingDenseBlocks)
	s.Packing = true
	s.MoE = &MoESpec{
		NExperts: int(c.RoutedExperts), TopK: int(c.RoutedExpertsUsed), Inter: int(c.RoutedExpertFF), SharedInter: int(c.SharedExpertFF),
		Sigmoid: c.RouterSigmoid, Renorm: c.RouterRenorm, Scale: float32(or(float64(c.RouterScale), 1)),
	}
	if s.MoE.NExperts == 0 || s.MoE.TopK == 0 || s.MoE.Inter == 0 {
		return Spec{}, fmt.Errorf("arch flint: metadata lacks the expert geometry (count %d, used %d, width %d)", s.MoE.NExperts, s.MoE.TopK, s.MoE.Inter)
	}
	s.PerLayer = make([]LayerSpec, s.Layers)
	for i := range s.PerLayer {
		l := &s.PerLayer[i]
		l.Sinks = true
		l.NoRoPE = !rope[i]
		if swa[i] {
			l.Window = window
		}
		l.MoE = i >= dense
	}
	return s, nil
}

func init() { Register("flint", flint) }
