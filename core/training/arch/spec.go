// Package arch describes model architectures as data and builds the training
// graph from them.
//
// The same rule gpuer's LayerConfig follows applies here (AGENTS.md section 6):
// no architecture is the silent default. Every behaviour that differs between
// families -- per-head QK-norm, a post-attention "sandwich" norm, RoPE layout,
// attention softcap, bias terms, gated vs plain MLP, tied vs separate LM head,
// embedding scale -- is a named field on Spec whose zero value is the plain
// LLaMA-style behaviour, and every family preset sets exactly the flags it
// needs. Adding a Gemma-only behaviour means adding the field that turns it off
// in the same change.
//
// Anything the flags cannot express goes through Hooks: a layer type that is
// not attention+MLP (a state-space layer, a mixture-of-experts block, a
// per-layer-embedding gate) replaces or extends a layer without touching the
// builder.
package arch

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/ops"
)

// NormKind selects the normalization every norm site uses.
type NormKind string

const (
	// NormRMS is y = x*rsqrt(mean(x^2)+eps)*w (LLaMA, Qwen, Mistral).
	NormRMS NormKind = "rms"
	// NormRMSGemma is the same with (1+w): the stored weight is a delta from 1.
	NormRMSGemma NormKind = "rms_gemma"
	// NormLayer is mean-centred LayerNorm with scale and bias (GPT-2, Phi, BERT).
	NormLayer NormKind = "layer"
)

// LayerSpec holds the per-layer values that vary inside one model. Zero
// fields inherit the model-wide value from Spec.
type LayerSpec struct {
	Window    int     // sliding window; 0 = full attention
	RopeTheta float64 // 0 = Spec.RopeTheta
	RotaryDim int     // 0 = Spec.RotaryDim (0 there = whole head)
	HeadDim   int     // 0 = Spec.HeadDim
	NHeads    int     // 0 = Spec.NHeads
	NKV       int     // 0 = Spec.NKV
	FFN       int     // 0 = Spec.FFN
	// ShareKV makes the layer reuse the K and V computed by layer ShareKVFrom
	// (an earlier layer) instead of projecting its own (Gemma 3n /
	// Gemma 4 KV sharing). Because the graph shares
	// the value, gradients from both layers sum into it correctly.
	ShareKV     bool
	ShareKVFrom int
	// NoRoPE skips the rotary embedding on this layer (NoPE global layers of Recursive Flint).
	NoRoPE bool
	// Sinks reads blk.N.attn_sinks.weight (one frozen logit per query head) into the attention softmax denominator.
	Sinks bool
	// MoE replaces the dense MLP of this layer by the routed-expert block of Spec.MoE.
	MoE bool
}

// Spec is a complete architecture description.
type Spec struct {
	Name   string
	Family string // "llama", "qwen2", "gemma2", ... (informational + preset key)

	Vocab, Hidden, Layers int
	NHeads, NKV, HeadDim  int
	FFN                   int
	Eps                   float32

	Norm NormKind // default NormRMS

	// Attention-side flags.
	QKNorm        bool    // per-head RMSNorm on Q and K (Qwen3, Gemma3/4)
	VNorm         bool    // unscaled per-head RMSNorm on V (Gemma4)
	PostAttnNorm  bool    // norm after Wo, before the residual add ("sandwich")
	QKVBias       bool    // bias on Q/K/V projections (Qwen2)
	OutBias       bool    // bias on the attention output projection
	AttnScale     float32 // 0 = 1/sqrt(headDim)
	AttnSoftcap   float32 // 0 = none
	Bidirectional bool

	// MLP-side flags.
	Gated       bool // gate*up (SwiGLU/GeGLU) vs plain up->act->down
	Act         ops.ActKind
	PostFFNNorm bool
	MLPBias     bool

	// Positional encoding.
	RopeStyle ops.RoPEStyle
	RopeTheta float64
	RotaryDim int // 0 = whole head

	// Embedding / head.
	EmbedScale   float32 // 0 = 1; Gemma uses sqrt(hidden)
	TiedHead     bool    // LM head shares token_embd
	FinalSoftcap float32 // 0 = none
	LayerScale   float32 // multiply the residual stream by this after each layer (0 = off)

	// MoE, when set, describes the routed-expert block of the layers whose LayerSpec.MoE is true.
	MoE *MoESpec

	// PerLayer overrides, len == Layers or nil.
	PerLayer []LayerSpec

	// Rot is non-nil for Hadamard-folded checkpoints.
	Rot *Rotation

	// Packing declares the optional graph input InSegs (per-row segment starts): independent examples may share one sequence and attention
	// is masked to each segment. Off for every family but those that opt in (a model without it ignores SegStart).
	Packing bool

	Hooks Hooks
}

// Hooks lets an architecture step outside the standard layer.
type Hooks struct {
	// Layer, when set and returning handled=true, builds the whole layer and
	// returns the new residual-stream value. The standard attention+MLP layer is
	// skipped for it.
	Layer func(c *Ctx, layer int, x string) (out string, handled bool)
	// AfterEmbed runs once after the token embedding and may build values the
	// layers read later (via Ctx.Vals). It returns the residual-stream value.
	AfterEmbed func(c *Ctx, embed string) string
	// BeforeHead runs on the final normed hidden state, before the LM head.
	BeforeHead func(c *Ctx, hidden string) string
	// AfterLayer runs after every layer (standard or hooked) and may add
	// further ops, e.g. Gemma's per-layer-embedding gate. It returns the new
	// stream value.
	AfterLayer func(c *Ctx, layer int, x string) string
}

// LayerAt returns the effective per-layer spec with model-wide defaults filled in.
func (s *Spec) LayerAt(i int) LayerSpec {
	var l LayerSpec
	if i < len(s.PerLayer) {
		l = s.PerLayer[i]
	}
	if l.RopeTheta == 0 {
		l.RopeTheta = s.RopeTheta
	}
	if l.RotaryDim == 0 {
		l.RotaryDim = s.RotaryDim
	}
	if l.HeadDim == 0 {
		l.HeadDim = s.HeadDim
	}
	if l.NHeads == 0 {
		l.NHeads = s.NHeads
	}
	if l.NKV == 0 {
		l.NKV = s.NKV
	}
	if l.FFN == 0 {
		l.FFN = s.FFN
	}
	return l
}

// Validate rejects a spec that cannot build.
func (s *Spec) Validate() error {
	switch {
	case s.Vocab <= 0 || s.Hidden <= 0 || s.Layers <= 0:
		return fmt.Errorf("arch %q: vocab/hidden/layers must be positive", s.Name)
	case s.NHeads <= 0 || s.NKV <= 0 || s.HeadDim <= 0:
		return fmt.Errorf("arch %q: heads/kv heads/head dim must be positive", s.Name)
	case s.NHeads%s.NKV != 0:
		return fmt.Errorf("arch %q: %d heads not divisible by %d kv heads", s.Name, s.NHeads, s.NKV)
	case s.FFN <= 0:
		return fmt.Errorf("arch %q: ffn width must be positive", s.Name)
	case len(s.PerLayer) != 0 && len(s.PerLayer) != s.Layers:
		return fmt.Errorf("arch %q: PerLayer has %d entries for %d layers", s.Name, len(s.PerLayer), s.Layers)
	case s.Act == "":
		return fmt.Errorf("arch %q: Act is required (silu or gelu_tanh)", s.Name)
	}
	for i := 0; i < s.Layers; i++ {
		l := s.LayerAt(i)
		if l.NHeads%l.NKV != 0 {
			return fmt.Errorf("arch %q layer %d: %d heads not divisible by %d kv heads", s.Name, i, l.NHeads, l.NKV)
		}
		if l.ShareKV && (l.ShareKVFrom < 0 || l.ShareKVFrom >= i) {
			return fmt.Errorf("arch %q layer %d: ShareKVFrom %d must be an earlier layer", s.Name, i, l.ShareKVFrom)
		}
	}
	return nil
}

// MoESpec describes a sparse mixture-of-experts feed-forward (see ops.MoE). Every behaviour is explicit.
type MoESpec struct {
	NExperts, TopK int
	Inter          int // routed expert width
	SharedInter    int // always-on dense expert width, 0 = none
	Sigmoid        bool
	Renorm         bool
	Scale          float32
	RouterStopGrad bool
}
