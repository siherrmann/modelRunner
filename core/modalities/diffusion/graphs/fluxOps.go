package graphs

import (
	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

// Small op helpers of the FLUX (MMDiT) graphs. Every helper declares the same
// tensors in both planner passes and touches every tensor it reads or writes,
// as the rest of this package does.

// sliceInto copies columns [start, start+length) of every row of in
// ([outer, inner]) into out ([outer, length]).
func (g *Builder) sliceInto(name string, in, out ggraph.TensorID, outer, inner, start, length int) {
	g.P.Touch(in)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.Slice(g.Off(in), g.Off(out), outer, inner, start, length)
	}
	g.P.Op()
}

// mulInto computes out = a * b elementwise over n floats; out may alias a or b.
func (g *Builder) mulInto(name string, a, b, out ggraph.TensorID, n int) {
	g.P.Touch(a)
	g.P.Touch(b)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.ElementwiseMul(g.Off(a), g.Off(b), g.Off(out), n)
	}
	g.P.Op()
}

// resAddInto computes out = a + scaleB*b elementwise over n floats; out may alias a or b.
func (g *Builder) resAddInto(name string, a, b, out ggraph.TensorID, n int, scaleB float32) {
	g.P.Touch(a)
	g.P.Touch(b)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.ResidualAdd(g.Off(a), g.Off(b), g.Off(out), n, scaleB)
	}
	g.P.Op()
}

// transposeInto permutes in (of the given shape) into the existing tensor out.
func (g *Builder) transposeInto(name string, in, out ggraph.TensorID, shape, perm []int) {
	g.P.Touch(in)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.TransposePermute(g.Off(in), g.Off(out), shape, perm)
	}
	g.P.Op()
}

// rmsNormInto normalises every dim-wide row of in (rows of them) into out with
// the learned scale weight (float32 [dim], applied as x * rsqrt(mean(x^2)+eps) * w,
// the RMSNorm of FLUX and T5; not the "1 + w" form of Gemma).
func (g *Builder) rmsNormInto(name string, in ggraph.TensorID, weight backend.DevicePtr, out ggraph.TensorID, rows, dim int, eps float32) {
	g.P.Touch(in)
	g.P.Touch(out)
	wo := g.reqWeight(name+".scale", weight)
	if g.Emitting() {
		g.KB.RMSNormBatched(g.Off(in), wo, g.Off(out), dim, eps, rmsNormPlain, rows)
	}
	g.P.Op()
}

// rmsNormPlain is the RMS_NORM normType of the plain "x * w" scale (0 selects the "1 + w" form).
const rmsNormPlain = 1

// siluInto computes out = silu(in) over n floats.
func (g *Builder) siluInto(name string, in, out ggraph.TensorID, n int) {
	g.P.Touch(in)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.SiLU(g.Off(in), g.Off(out), n)
	}
	g.P.Op()
}

// geluTanh computes the tanh-approximated GELU of the first n floats of in as
// GeGLU(in, ones): the only compiled kernel with the tanh form is the gated
// one, and gelu(x) * 1 is exactly gelu(x). ones must hold at least n ones.
func (g *Builder) geluTanh(name string, in, ones ggraph.TensorID, n int) ggraph.TensorID {
	onesView := g.P.SubView(name+".ones", ones, 0, n)
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	g.P.Touch(onesView)
	if g.Emitting() {
		g.KB.GeGLU(g.Off(in), g.Off(onesView), g.Off(out), n)
	}
	g.P.Op()
	return out
}

// adaLN is the adaptive layer norm of FLUX: norm(x) * (1 + scale) + shift with
// a parameter-free LayerNorm over dim features of every row, and shift/scale the
// [dim] vectors of the modulation. It runs as one GroupNorm over (rows, dim, 1,
// 1) with a single group and the per-feature affine taken from the activation
// pool, which is exactly a per-row layer norm with a per-feature scale and
// shift; the (1 + scale) is formed first with the ones vector.
func (g *Builder) adaLN(name string, x, shift, scale, ones ggraph.TensorID, rows, dim int, eps float32) ggraph.TensorID {
	onesDim := g.P.SubView(name+".ones", ones, 0, dim)
	gamma := g.P.Tensor(name+".gamma", dim)
	g.resAddInto(name+".gamma", scale, onesDim, gamma, dim, 1)
	out := g.P.Tensor(name, rows*dim)
	g.P.Touch(x)
	g.P.Touch(gamma)
	g.P.Touch(shift)
	if g.Emitting() {
		g.KB.GroupNorm(g.Off(x), g.Off(gamma), g.Off(shift), g.Off(out), rows, dim, 1, 1, 1, eps, true)
	}
	g.P.Op()
	return out
}

// tileRows broadcasts the [dim] vector vec to rows rows by adding it to a zero
// tensor (the shared pinned zeros).
func (g *Builder) tileRows(name string, vec, zeros ggraph.TensorID, rows, dim int) ggraph.TensorID {
	zv := g.P.SubView(name+".zeros", zeros, 0, rows*dim)
	out := g.P.Tensor(name, rows*dim)
	g.P.Touch(zv)
	g.P.Touch(vec)
	if g.Emitting() {
		g.KB.BiasAddNCHW(g.Off(zv), g.Off(vec), g.Off(out), rows, dim, 1, true)
	}
	g.P.Op()
	return out
}

// gatedAdd computes out = x + gate * y where gate is a [dim] vector broadcast over
// the rows of x and y (the gated residual of the FLUX blocks); out may alias x.
func (g *Builder) gatedAdd(name string, x, y, gate, zeros, out ggraph.TensorID, rows, dim int) {
	tile := g.tileRows(name+".gate", gate, zeros, rows, dim)
	g.mulInto(name+".scaled", y, tile, tile, rows*dim)
	g.resAddInto(name+".res", x, tile, out, rows*dim, 1)
}
