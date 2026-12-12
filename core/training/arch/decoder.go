package arch

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Graph input and output value names.
const (
	InIDs      = "ids"     // token ids [T]
	InTargets  = "targets" // target ids + loss weights [T]
	InSegs     = "segs"    // per-row segment start (only models with Spec.Packing)
	OutLoss    = "loss"    // scalar sum of weighted cross-entropy
	OutHidden  = "hidden"  // final normed hidden states [T,H]
	OutLogits1 = "logits_last"
)

// Model is a built training graph plus the handles other packages need.
type Model struct {
	Spec  Spec
	Graph *autograd.Graph
	// Linears are the adaptable projections in graph order, named by their
	// GGUF tensor name; package lora attaches adapters to them.
	Linears []*ops.Linear
	// Head is the fused head+loss op (read LastWeight/LastCorrect after a run).
	Head *ops.HeadLoss
	// Device, when set, runs the graph on the device (see autograd.Options.Device).
	Device ops.Dev
	// Frozen, when set, caches the output of the frozen layers per example (see autograd.FrozenCache);
	// it only pays off with an adapter on the last layers (lora.Config.MinLayer).
	Frozen *autograd.FrozenCache
}

// Ctx is what layer builders and hooks work with. Errors are collected so
// builder code reads linearly; Build returns the first one.
type Ctx struct {
	B    *autograd.Builder
	Spec *Spec
	W    Weights
	Err  error

	linears []*ops.Linear
	kv      map[int][2]string // layer -> post-rope K and V value names
	// Vals lets hooks hand named graph values to each other (the PLE tensor built
	// after the embedding and read by every layer).
	Vals map[string]string
}

func (c *Ctx) fail(err error) {
	if c.Err == nil {
		c.Err = err
	}
}

// Linear adds a projection reading GGUF tensor name (".weight" appended) and,
// when bias is set, "<name>.bias". Returns the output value name.
func (c *Ctx) Linear(name string, out, in int, bias bool, x string) string {
	w, err := c.W.Matrix(name+".weight", out, in)
	if err != nil {
		c.fail(err)
		return x
	}
	l := &ops.Linear{Name: name + ".weight", W: w}
	if bias {
		b, err := c.W.Vector(name+".bias", out, 0)
		if err != nil {
			c.fail(err)
			return x
		}
		l.Bias = b
	}
	c.linears = append(c.linears, l)
	return c.B.Add(l, name, x)
}

// Norm adds the model's normalization over groups of dim, reading
// "<name>.weight" (and ".bias" for LayerNorm).
func (c *Ctx) Norm(name string, dim int, x string) string {
	switch c.Spec.Norm {
	case NormLayer:
		w, err := c.W.Vector(name+".weight", dim, 1)
		if err != nil {
			c.fail(err)
			return x
		}
		b, err := c.W.Vector(name+".bias", dim, 0)
		if err != nil {
			c.fail(err)
			return x
		}
		return c.B.Add(&ops.LayerNorm{Name: name, Dim: dim, Eps: c.Spec.Eps, Weight: w, Bias: b}, name, x)
	default:
		off := float32(0)
		if c.Spec.Norm == NormRMSGemma {
			off = 1
		}
		w, err := c.W.Vector(name+".weight", dim, 1-off)
		if err != nil {
			c.fail(err)
			return x
		}
		return c.B.Add(&ops.RMSNorm{Name: name, Dim: dim, Eps: c.Spec.Eps, Weight: w, Offset: off}, name, x)
	}
}

// NormUnscaled adds an RMS norm with no learned scale (Gemma's value norm).
func (c *Ctx) NormUnscaled(name string, dim int, x string) string {
	return c.B.Add(&ops.RMSNorm{Name: name, Dim: dim, Eps: c.Spec.Eps}, name, x)
}

// Add records a linear that a hook built by hand so LoRA can target it.
func (c *Ctx) Register(l *ops.Linear) { c.linears = append(c.linears, l) }

func lname(layer int, tensor string) string { return fmt.Sprintf("blk.%d.%s", layer, tensor) }

// Build assembles the training graph for spec from weights w.
func Build(spec Spec, w Weights) (*Model, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	inputs := []string{InIDs, InTargets}
	if spec.Packing {
		inputs = append(inputs, InSegs)
	}
	c := &Ctx{B: autograd.NewBuilder(inputs...), Spec: &spec, W: w, kv: map[int][2]string{}, Vals: map[string]string{}}

	table, err := w.Rows("token_embd.weight", spec.Vocab, spec.Hidden)
	if err != nil {
		return nil, err
	}
	x := c.B.Add(&ops.Embedding{Name: "token_embd", Table: table, Scale: spec.EmbedScale}, "embed", InIDs)
	if spec.Hooks.AfterEmbed != nil {
		x = spec.Hooks.AfterEmbed(c, x)
		if c.Err != nil {
			return nil, c.Err
		}
	}

	for i := 0; i < spec.Layers; i++ {
		c.B.BeginBlock()
		var handled bool
		if spec.Hooks.Layer != nil {
			x, handled = spec.Hooks.Layer(c, i, x)
		}
		if !handled {
			x = c.standardLayer(i, x)
		}
		if spec.Hooks.AfterLayer != nil {
			x = spec.Hooks.AfterLayer(c, i, x)
		}
		if spec.LayerScale != 0 && spec.LayerScale != 1 {
			x = c.B.Add(&ops.Scale{Name: lname(i, "layer_scale"), Factor: spec.LayerScale}, lname(i, "out"), x)
		}
		c.B.EndBlock()
		if c.Err != nil {
			return nil, c.Err
		}
	}

	hidden := c.Norm("output_norm", spec.Hidden, x)
	if spec.Hooks.BeforeHead != nil {
		hidden = spec.Hooks.BeforeHead(c, hidden)
		if c.Err != nil {
			return nil, c.Err
		}
	}
	// the graph value for the final norm is named after the tensor; alias it
	headName := "output.weight"
	if spec.TiedHead || !w.Has("output.weight") {
		headName = "token_embd.weight"
	}
	hw, err := w.Matrix(headName, spec.Vocab, spec.Hidden)
	if err != nil {
		return nil, err
	}
	head := &ops.HeadLoss{Name: "head_loss", W: hw, Softcap: spec.FinalSoftcap}
	c.B.Add(head, OutLoss, hidden, InTargets)
	last := c.B.Add(&ops.LastRow{Name: "last_row", Index: -1}, "last_hidden", hidden)
	lg := c.B.Add(&ops.Linear{Name: "lm_head", W: hw}, OutLogits1+"_raw", last)
	if spec.FinalSoftcap > 0 {
		c.B.Add(&ops.Softcap{Name: "final_softcap", Cap: spec.FinalSoftcap}, OutLogits1, lg)
	} else {
		c.B.Add(&ops.Scale{Name: "logits_id", Factor: 1}, OutLogits1, lg)
	}
	if c.Err != nil {
		return nil, c.Err
	}
	return &Model{Spec: spec, Graph: c.B.Build(), Linears: c.linears, Head: head}, nil
}

// standardLayer is the pre-norm attention + MLP block every flag in Spec
// parameterizes.
func (c *Ctx) standardLayer(i int, x string) string {
	s := c.Spec
	ls := s.LayerAt(i)
	hd, nh, nkv := ls.HeadDim, ls.NHeads, ls.NKV
	qw, kw := nh*hd, nkv*hd

	a := c.Norm(lname(i, "attn_norm"), s.Hidden, x)
	q := c.Linear(lname(i, "attn_q"), qw, s.Hidden, s.QKVBias, a)
	if s.QKNorm {
		q = c.Norm(lname(i, "attn_q_norm"), hd, q)
	}
	if !ls.NoRoPE {
		q = c.B.Add(&ops.RoPE{Name: lname(i, "rope_q"), NHeads: nh, HeadDim: hd, RotaryDim: ls.RotaryDim, Theta: ls.RopeTheta, Style: s.RopeStyle}, lname(i, "q_rope"), q)
	}

	var k, v string
	if ls.ShareKV {
		src, ok := c.kv[ls.ShareKVFrom]
		if !ok {
			c.fail(fmt.Errorf("layer %d shares KV with layer %d, which has no K/V", i, ls.ShareKVFrom))
			return x
		}
		k, v = src[0], src[1]
	} else {
		k = c.Linear(lname(i, "attn_k"), kw, s.Hidden, s.QKVBias, a)
		v = c.Linear(lname(i, "attn_v"), kw, s.Hidden, s.QKVBias, a)
		if s.QKNorm {
			k = c.Norm(lname(i, "attn_k_norm"), hd, k)
		}
		if s.VNorm {
			v = c.NormUnscaled(lname(i, "attn_v_norm"), hd, v)
		}
		if !ls.NoRoPE {
			k = c.B.Add(&ops.RoPE{Name: lname(i, "rope_k"), NHeads: nkv, HeadDim: hd, RotaryDim: ls.RotaryDim, Theta: ls.RopeTheta, Style: s.RopeStyle}, lname(i, "k_rope"), k)
		}
		c.kv[i] = [2]string{k, v}
	}
	var sinks []float32
	if ls.Sinks {
		sv, err := c.W.Vector(lname(i, "attn_sinks.weight"), nh, 0)
		if err != nil {
			c.fail(err)
			return x
		}
		sinks = sv.W.Data
	}
	att := c.B.Add(&ops.Attention{
		Name: lname(i, "attn"), NHeads: nh, NKV: nkv, HeadDim: hd,
		Scale: s.AttnScale, Window: ls.Window, Softcap: s.AttnSoftcap, Bidirectional: s.Bidirectional, Sinks: sinks,
	}, lname(i, "attn_out_heads"), attnInputs(s, i, q, k, v)...)
	o := c.Linear(lname(i, "attn_output"), s.Hidden, qw, s.OutBias, att)
	if s.PostAttnNorm {
		o = c.Norm(lname(i, "post_attention_norm"), s.Hidden, o)
	}
	x = c.B.Add(&ops.Add{Name: lname(i, "attn_res")}, lname(i, "attn_res"), x, o)

	if ls.MoE {
		return c.moeMLP(i, x, "ffn_norm")
	}
	return c.MLP(i, x, "ffn_norm")
}

// MLP is the feed-forward half of a layer, including its residual add: pre-norm
// named preNorm (GGUF calls it ffn_norm, but Qwen3.5 stores it as
// post_attention_norm), gate/up/down, optional post-norm. When the checkpoint is
// Hadamard-folded, the inputs of the folded projections are rotated first.
func (c *Ctx) MLP(i int, x, preNorm string) string {
	s := c.Spec
	ls := s.LayerAt(i)
	f := c.Norm(lname(i, preNorm), s.Hidden, x)
	f = c.Rotate(lname(i, "ffn_up.weight"), f, s.Hidden)
	up := c.Linear(lname(i, "ffn_up"), ls.FFN, s.Hidden, s.MLPBias, f)
	var h string
	if s.Gated {
		gate := c.Linear(lname(i, "ffn_gate"), ls.FFN, s.Hidden, s.MLPBias, f)
		h = c.B.Add(&ops.GLU{Name: lname(i, "glu"), Act: s.Act}, lname(i, "glu"), gate, up)
	} else {
		h = c.B.Add(&ops.Act{Name: lname(i, "act"), Fn: s.Act}, lname(i, "act"), up)
	}
	h = c.Rotate(lname(i, "ffn_down.weight"), h, ls.FFN)
	d := c.Linear(lname(i, "ffn_down"), s.Hidden, ls.FFN, s.MLPBias, h)
	if s.PostFFNNorm {
		d = c.Norm(lname(i, "post_ffw_norm"), s.Hidden, d)
	}
	return c.B.Add(&ops.Add{Name: lname(i, "ffn_res")}, lname(i, "ffn_res"), x, d)
}

// Sqrt32 is a convenience for EmbedScale = sqrt(hidden).
func Sqrt32(n int) float32 { return float32(math.Sqrt(float64(n))) }

// EnableFrozenCache turns on the frozen-prefix cache with a budget in megabytes (0: off). The cache
// lives on the device when the model runs there.
func (m *Model) EnableFrozenCache(mb int) {
	if m.Frozen != nil {
		m.Frozen.Clear()
	}
	m.Frozen = nil
	if mb > 0 {
		m.Frozen = autograd.NewFrozenCache(int64(mb) << 20)
	}
}

func attnInputs(s *Spec, layer int, q, k, v string) []string {
	if s.Packing {
		return []string{q, k, v, InSegs}
	}
	return []string{q, k, v}
}

// InputsOf builds the graph inputs of an example for model m: a packing model always gets its segment input (all rows in segment 0 when the
// example is a single sequence).
func InputsOf(m *Model, e data.Example) map[string]*tensor.T {
	in := e.Inputs(InIDs, InTargets)
	if m.Spec.Packing {
		if _, ok := in[InSegs]; !ok {
			in[InSegs] = tensor.Ids(make([]int32, len(e.Tokens)-1))
		}
	} else {
		delete(in, InSegs)
	}
	return in
}

// EnableFrozenHostCache adds the host tier to the frozen-prefix cache (a budget in megabytes of system memory, 0: off): every example's boundary
// is also kept on the host, so later epochs skip the frozen layers for all examples, not only for those that fit on the device. It creates the
// cache when EnableFrozenCache was not called (device tier size 0).
func (m *Model) EnableFrozenHostCache(mb int) {
	if mb <= 0 {
		return
	}
	if m.Frozen == nil {
		m.Frozen = autograd.NewFrozenCache(0)
	}
	m.Frozen.SetHostBudget(int64(mb) << 20)
}
