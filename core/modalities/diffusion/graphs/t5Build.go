package graphs

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

// T5Spec is the architecture of a T5 encoder (T5 v1.1: gated-GELU feed-forward,
// RMS norms without bias, no attention scaling, one relative position bias table
// shared by all layers).
type T5Spec struct {
	Layers, Dim, Heads, HeadDim, FF int
	// Eps is the epsilon of the RMS layer norms.
	Eps float32
}

// Inner returns the width of the attention projections (Heads x HeadDim).
func (s T5Spec) Inner() int { return s.Heads * s.HeadDim }

// Validate rejects a spec the graph cannot be built for.
func (s T5Spec) Validate() error {
	if s.Layers <= 0 || s.Dim <= 0 || s.Heads <= 0 || s.HeadDim <= 0 || s.FF <= 0 || s.Eps <= 0 {
		return fmt.Errorf("t5 spec: %d layers, width %d, %d heads of %d, ff %d, eps %g", s.Layers, s.Dim, s.Heads, s.HeadDim, s.FF, s.Eps)
	}
	return nil
}

// T5Layer holds the weights of one encoder layer.
type T5Layer struct {
	AttnNorm     backend.DevicePtr
	Q, K, V, O   Linear
	FFNorm       backend.DevicePtr
	Gate, Up, Dn Linear
}

// T5Weights are the weights of the encoder stack.
type T5Weights struct {
	Layers    []T5Layer
	FinalNorm backend.DevicePtr
}

// T5Handles are the tensors a caller stages or reads.
type T5Handles struct {
	// Embeddings is the input [seq, Dim] (the token embeddings), Bias the relative
	// position bias [Heads, seq, seq] and Out the encoder output [seq, Dim].
	Embeddings, Bias, Out ggraph.TensorID
}

// BuildT5Encoder emits the T5 encoder over a sequence of seq tokens (no padding
// mask: FLUX feeds the padded sequence as is).
func (g *Builder) BuildT5Encoder(w *T5Weights, s T5Spec, seq int) (*T5Handles, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	have := 0
	if w != nil {
		have = len(w.Layers)
	}
	if seq <= 0 || have != s.Layers {
		return nil, fmt.Errorf("t5: %d tokens, %d layers of weights for a %d-layer spec", seq, have, s.Layers)
	}
	h := &T5Handles{
		Embeddings: g.P.Pinned("t5.embeddings", seq*s.Dim),
		Bias:       g.P.Pinned("t5.bias", s.Heads*seq*seq),
		Out:        g.P.Pinned("t5.out", seq*s.Dim),
	}
	inner := s.Inner()
	x := h.Embeddings
	for i := range w.Layers {
		l := &w.Layers[i]
		name := fmt.Sprintf("t5.l%d", i)

		xn := g.P.Tensor(name+".attn_norm", seq*s.Dim)
		g.rmsNormInto(name+".attn_norm", x, l.AttnNorm, xn, seq, s.Dim, s.Eps)
		q := g.Linear(name+".q", xn, l.Q, seq, s.Dim, inner)
		k := g.Linear(name+".k", xn, l.K, seq, s.Dim, inner)
		v := g.Linear(name+".v", xn, l.V, seq, s.Dim, inner)
		qP := g.TransposePermute(name+".qT", q, []int{1, seq, s.Heads, s.HeadDim}, []int{0, 2, 1, 3})
		kP := g.TransposePermute(name+".kT", k, []int{1, seq, s.Heads, s.HeadDim}, []int{0, 2, 1, 3})
		vP := g.TransposePermute(name+".vT", v, []int{1, seq, s.Heads, s.HeadDim}, []int{0, 2, 3, 1})
		attn := g.AttendHeads(name+".attn", qP, kP, vP, seq, seq, s.Heads, s.HeadDim, AttendOptions{Scale: 1, Bias: h.Bias})
		flat := g.TransposePermute(name+".attnT", attn, []int{1, s.Heads, seq, s.HeadDim}, []int{0, 2, 1, 3})
		o := g.Linear(name+".o", flat, l.O, seq, inner, s.Dim)
		x = g.elementwiseAdd(name+".res1", x, o, seq*s.Dim)

		fn := g.P.Tensor(name+".ff_norm", seq*s.Dim)
		g.rmsNormInto(name+".ff_norm", x, l.FFNorm, fn, seq, s.Dim, s.Eps)
		gate := g.Linear(name+".gate", fn, l.Gate, seq, s.Dim, s.FF)
		up := g.Linear(name+".up", fn, l.Up, seq, s.Dim, s.FF)
		act := g.GeGLU(name+".geglu", gate, up, seq*s.FF)
		down := g.Linear(name+".down", act, l.Dn, seq, s.FF, s.Dim)
		x = g.elementwiseAdd(name+".res2", x, down, seq*s.Dim)
	}
	g.rmsNormInto("t5.final_norm", x, w.FinalNorm, h.Out, seq, s.Dim, s.Eps)
	return h, g.Err()
}
