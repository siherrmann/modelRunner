package graphs

import (
	"fmt"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

// attnChunkRows bounds the score tensor of one attention step. Without it a
// 64x64-spatial self-attention would want a [4096, 4096] scratch (67 MB) per
// head instead of [1024, 4096] (16 MB).
const attnChunkRows = 1024

// AttendOptions are the knobs of AttendHeads. The zero value is NOT valid: Scale
// is the factor applied to the raw scores (1/sqrt(headDim) for scaled
// dot-product attention, 1 for T5), and Bias must be INVALID_TENSOR when unused.
type AttendOptions struct {
	// Scale multiplies the scores inside the softmax.
	Scale float32
	// Causal masks keys after the query position.
	Causal bool
	// Bias, when it is a valid tensor, is an additive score bias laid out
	// [heads, seqQ, seqKV] in the activation pool (T5 relative position bias). It is
	// added to the raw scores BEFORE the softmax scale, so a bias model must use
	// Scale 1.
	Bias ggraph.TensorID
}

// AttendHeads emits multi-head attention over already projected, head-major
// operands: qP is [heads, seqQ, headDim], kP [heads, seqKV, headDim] and vP the
// TRANSPOSED values [heads, headDim, seqKV]. It returns the attention output
// [heads, seqQ, headDim]. The scores are computed in row chunks per head, so the
// scratch stays [attnChunkRows, seqKV] regardless of the sequence length.
//
// It is the one attention core of the diffusion graphs: the U-Net's spatial
// transformers, the FLUX joint attention and the T5 encoder all call it.
func (g *Builder) AttendHeads(name string, qP, kP, vP ggraph.TensorID, seqLenQ, seqLenKV, numHeads, headDim int, o AttendOptions) ggraph.TensorID {
	attn := g.P.Tensor(name+".attn", numHeads*seqLenQ*headDim)

	chunk := attnChunkRows
	if chunk > seqLenQ {
		chunk = seqLenQ
	}
	for hIdx := 0; hIdx < numHeads; hIdx++ {
		kH := g.P.SubView(fmt.Sprintf("%s.kH%d", name, hIdx), kP, hIdx*seqLenKV*headDim, seqLenKV*headDim)
		vH := g.P.SubView(fmt.Sprintf("%s.vH%d", name, hIdx), vP, hIdx*headDim*seqLenKV, headDim*seqLenKV)
		for c := 0; c < seqLenQ; c += chunk {
			rows := chunk
			if c+rows > seqLenQ {
				rows = seqLenQ - c
			}
			tag := fmt.Sprintf("%s.h%d.c%d", name, hIdx, c)
			qC := g.P.SubView(tag+".q", qP, hIdx*seqLenQ*headDim+c*headDim, rows*headDim)
			oC := g.P.SubView(tag+".o", attn, hIdx*seqLenQ*headDim+c*headDim, rows*headDim)
			scores := g.P.Tensor(tag+".scores", rows*seqLenKV)
			g.matmulActBInto(tag+".qk", qC, kH, scores, rows, headDim, seqLenKV)
			if o.Bias != ggraph.INVALID_TENSOR {
				bC := g.P.SubView(tag+".bias", o.Bias, hIdx*seqLenQ*seqLenKV+c*seqLenKV, rows*seqLenKV)
				g.elementwiseAddInto(tag+".bias_add", scores, bC, scores, rows*seqLenKV)
			}
			if o.Causal {
				g.softmaxRowsCausalInto(tag+".softmax", scores, scores, rows, seqLenKV, c, o.Scale)
			} else {
				g.softmaxRowsInto(tag+".softmax", scores, scores, rows, seqLenKV, o.Scale)
			}
			g.matmulActBInto(tag+".av", scores, vH, oC, rows, seqLenKV, headDim)
		}
	}
	return attn
}

// elementwiseAddInto computes out = a + b over n floats; out may alias a or b.
func (g *Builder) elementwiseAddInto(name string, a, b, out ggraph.TensorID, n int) {
	g.P.Touch(a)
	g.P.Touch(b)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.ElementwiseAdd(g.Off(a), g.Off(b), g.Off(out), n)
	}
	g.P.Op()
}
