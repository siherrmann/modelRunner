package arch

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
)

// Qwen3.5 / Qwen3.8 ("qwen35") and the Prism ternary Bonsai models built on the same
// architecture are hybrids. Layer i is full attention when (i+1) % full_attention_interval
// == 0, a Gated DeltaNet layer otherwise. Both keep the pre-norm residual shape and share
// one SwiGLU MLP (whose pre-norm is stored as post_attention_norm).
//
// Full attention: attn_q projects [query, gate] per head into one 2*headDim-wide block;
// per-head QK RMSNorm; partial NeoX rotary (rope.dimension_count of headDim); causal GQA
// with scale 1/sqrt(headDim); the context is multiplied by sigmoid(gate) before attn_output.
//
// Gated DeltaNet: attn_qkv -> depthwise causal conv (+SiLU) -> split [q|k|v] -> per-head L2
// norm of q and k, q scaled by 1/sqrt(D) -> the delta-rule recurrence (key heads tiled over
// the value heads) -> RMSNorm gated by silu(attn_gate) -> ssm_out. beta/alpha come from the
// small ssm_beta/ssm_alpha projections of the same normed input.
//
// The last nextn_predict_layers blocks are the multi-token-prediction head and are not part
// of the language-model forward.
//
// Hadamard-folded checkpoints (Bonsai) additionally rotate the input of every listed
// projection; see Rotation. ssm_alpha/ssm_beta are not folded and see the unrotated input.
func qwen35(c formats.ModelConfig, hd *formats.Hadamard, vocab int) (Spec, error) {
	s := base(c, vocab)
	s.Layers = int(c.BlockCount) // the main stack: the next-N (MTP) blocks are not part of the forward pass
	s.QKNorm = true
	s.RopeStyle = ops.RoPENeoX
	s.Gated = true
	s.Act = ops.ActSiLU

	interval := or(int(c.FullAttentionInterval), 4)
	nk := int(c.SSMGroupCount)
	d := int(c.SSMStateSize)
	nv := int(c.SSMTimeStepRank)
	convK := or(int(c.SSMConvKernel), 4)
	inner := int(c.SSMInnerSize)
	if nk <= 0 || d <= 0 || nv <= 0 || nv%nk != 0 || nv*d != inner {
		return Spec{}, fmt.Errorf("arch qwen35: inconsistent ssm metadata (group_count=%d state_size=%d time_step_rank=%d inner_size=%d)", nk, d, nv, inner)
	}

	rot := rotationOf(hd, nk, nv, d)
	s.Rot = rot

	h := &qwen35Layers{interval: interval, nk: nk, nv: nv, d: d, convK: convK}
	s.Hooks.Layer = h.layer
	if rot != nil && rot.InverseEmbed {
		s.Hooks.AfterEmbed = func(c *Ctx, embed string) string { return c.UnrotateEmbedding(embed) }
	}
	if rot != nil && rot.Folded["output.weight"] {
		s.Hooks.BeforeHead = func(c *Ctx, hidden string) string {
			return c.Rotate("output.weight", hidden, c.Spec.Hidden)
		}
	}
	return s, nil
}

// rotationOf is the activation rotation of a Hadamard-folded checkpoint (nil for an ordinary one). With a grouped Gated DeltaNet value
// projection the value rotation runs per key-head group.
func rotationOf(h *formats.Hadamard, nk, nv, d int) *Rotation {
	if h == nil {
		return nil
	}
	r := &Rotation{Block: h.Block, Signs: h.Signs, Folded: h.Folded, InverseEmbed: h.InverseEmbed}
	if h.GDNVGrouped {
		if rep := nv / nk; rep > 1 {
			r.GroupedPerm = intconv.To[uint32](d) | intconv.To[uint32](nk)<<12 | intconv.To[uint32](rep)<<22
		}
	}
	return r
}

type qwen35Layers struct {
	interval, nk, nv, d, convK int
}

func (h *qwen35Layers) layer(c *Ctx, i int, x string) (string, bool) {
	if (i+1)%h.interval == 0 {
		x = h.fullAttention(c, i, x)
	} else {
		x = h.deltaNet(c, i, x)
	}
	if c.Err != nil {
		return x, true
	}
	return c.MLP(i, x, "post_attention_norm"), true
}

func (h *qwen35Layers) fullAttention(c *Ctx, i int, x string) string {
	s := c.Spec
	ls := s.LayerAt(i)
	hd, nh, nkv := ls.HeadDim, ls.NHeads, ls.NKV
	n := func(t string) string { return lname(i, t) }

	a := c.Norm(n("attn_norm"), s.Hidden, x)
	a = c.Rotate(n("attn_q.weight"), a, s.Hidden)
	qg := c.Linear(n("attn_q"), nh*2*hd, s.Hidden, false, a)
	q := c.B.Add(&ops.HeadSlice{Name: n("q_half"), NHeads: nh, Stride: 2 * hd, Offset: 0, Len: hd}, n("q_half"), qg)
	gate := c.B.Add(&ops.HeadSlice{Name: n("gate_half"), NHeads: nh, Stride: 2 * hd, Offset: hd, Len: hd}, n("gate_half"), qg)
	k := c.Linear(n("attn_k"), nkv*hd, s.Hidden, false, a)
	v := c.Linear(n("attn_v"), nkv*hd, s.Hidden, false, a)
	q = c.Norm(n("attn_q_norm"), hd, q)
	k = c.Norm(n("attn_k_norm"), hd, k)
	rope := func(name string, heads int, in string) string {
		return c.B.Add(&ops.RoPE{Name: name, NHeads: heads, HeadDim: hd, RotaryDim: ls.RotaryDim, Theta: ls.RopeTheta, Style: s.RopeStyle}, name, in)
	}
	q = rope(n("rope_q"), nh, q)
	k = rope(n("rope_k"), nkv, k)
	att := c.B.Add(&ops.Attention{Name: n("attn"), NHeads: nh, NKV: nkv, HeadDim: hd, Scale: s.AttnScale}, n("attn_ctx"), q, k, v)
	g := c.B.Add(&ops.Act{Name: n("attn_gate_sigmoid"), Fn: ops.ActSigmoid}, n("attn_gate_sigmoid"), gate)
	att = c.B.Add(&ops.Mul{Name: n("attn_gated")}, n("attn_gated"), att, g)
	att = c.Rotate(n("attn_output.weight"), att, nh*hd)
	o := c.Linear(n("attn_output"), s.Hidden, nh*hd, false, att)
	return c.B.Add(&ops.Add{Name: n("attn_res")}, n("attn_res"), x, o)
}

func (h *qwen35Layers) deltaNet(c *Ctx, i int, x string) string {
	s := c.Spec
	n := func(t string) string { return lname(i, t) }
	keyDim, valDim := h.nk*h.d, h.nv*h.d
	convDim := 2*keyDim + valDim

	a := c.Norm(n("attn_norm"), s.Hidden, x)
	// alpha/beta are tiny projections of the UNROTATED input
	alpha := c.Linear(n("ssm_alpha"), h.nv, s.Hidden, false, a)
	beta := c.Linear(n("ssm_beta"), h.nv, s.Hidden, false, a)
	ar := c.Rotate(n("attn_qkv.weight"), a, s.Hidden)
	qkv := c.Linear(n("attn_qkv"), convDim, s.Hidden, false, ar)
	z := c.Linear(n("attn_gate"), valDim, s.Hidden, false, ar)

	convW, err := c.W.Vector(n("ssm_conv1d.weight"), convDim*h.convK, 0)
	if err != nil {
		c.fail(err)
		return x
	}
	conv := c.B.Add(&ops.CausalConv1D{Name: n("ssm_conv1d"), C: convDim, K: h.convK, Weight: convW, Act: ops.ActSiLU}, n("ssm_conv"), qkv)
	q := c.B.Add(&ops.SliceCols{Name: n("ssm_q"), Start: 0, Len: keyDim}, n("ssm_q"), conv)
	k := c.B.Add(&ops.SliceCols{Name: n("ssm_k"), Start: keyDim, Len: keyDim}, n("ssm_k"), conv)
	v := c.B.Add(&ops.SliceCols{Name: n("ssm_v"), Start: 2 * keyDim, Len: valDim}, n("ssm_v"), conv)
	q = c.B.Add(&ops.L2Norm{Name: n("ssm_q_l2"), Dim: h.d, Eps: 1e-6}, n("ssm_q_l2"), q)
	k = c.B.Add(&ops.L2Norm{Name: n("ssm_k_l2"), Dim: h.d, Eps: 1e-6}, n("ssm_k_l2"), k)
	q = c.B.Add(&ops.Scale{Name: n("ssm_q_scale"), Factor: float32(1 / math.Sqrt(float64(h.d)))}, n("ssm_q_scale"), q)

	ssmA, err := c.W.Vector(n("ssm_a"), h.nv, -1)
	if err != nil {
		c.fail(err)
		return x
	}
	dt, err := c.W.Vector(n("ssm_dt.bias"), h.nv, 0)
	if err != nil {
		c.fail(err)
		return x
	}
	o := c.B.Add(&ops.GatedDeltaRule{Name: n("ssm_delta"), NV: h.nv, NK: h.nk, D: h.d, A: ssmA, DtBias: dt}, n("ssm_delta"), q, k, v, beta, alpha)
	nw, err := c.W.Vector(n("ssm_norm.weight"), h.d, 1)
	if err != nil {
		c.fail(err)
		return x
	}
	y := c.B.Add(&ops.GatedRMSNorm{Name: n("ssm_norm"), D: h.d, Eps: s.Eps, Weight: nw}, n("ssm_gated"), o, z)
	y = c.RotateGrouped(n("ssm_out.weight"), y, valDim)
	out := c.Linear(n("ssm_out"), s.Hidden, valDim, false, y)
	return c.B.Add(&ops.Add{Name: n("ssm_res")}, n("ssm_res"), x, out)
}

func init() { Register("qwen35", qwen35) }
