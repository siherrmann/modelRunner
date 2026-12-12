package graphs

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
)

// FluxSpec is the architecture of a FLUX.1 transformer (FluxTransformer2DModel).
type FluxSpec struct {
	// Heads x HeadDim is the model width (24 x 128 = 3072).
	Heads, HeadDim int
	// MLPHidden is the width of the MLP of every block (4 x width).
	MLPHidden int
	// InChannels is the width of a packed latent token (16 channels x 2 x 2 = 64).
	InChannels int
	// JointDim is the width of the text embeddings (T5-XXL: 4096), PooledDim the
	// width of the pooled CLIP vector (768) and TimeDim the width of the sinusoidal
	// timestep embedding (256).
	JointDim, PooledDim, TimeDim int
	// NormEps is the epsilon of the layer norms and the QK RMS norms.
	NormEps float32
}

// Dim returns the model width.
func (s FluxSpec) Dim() int { return s.Heads * s.HeadDim }

// Validate rejects a spec the graph cannot be built for.
func (s FluxSpec) Validate() error {
	switch {
	case s.Heads <= 0 || s.HeadDim <= 0 || s.HeadDim%2 != 0:
		return fmt.Errorf("flux spec: %d heads of width %d (the width must be even for the rotary embedding)", s.Heads, s.HeadDim)
	case s.MLPHidden <= 0 || s.InChannels <= 0 || s.JointDim <= 0 || s.PooledDim <= 0 || s.TimeDim <= 0 || s.TimeDim%2 != 0:
		return fmt.Errorf("flux spec: invalid widths mlp %d in %d joint %d pooled %d time %d", s.MLPHidden, s.InChannels, s.JointDim, s.PooledDim, s.TimeDim)
	case s.NormEps <= 0:
		return fmt.Errorf("flux spec: norm epsilon %g", s.NormEps)
	}
	return nil
}

// FluxStream holds the weights of one stream (image or text) of a double-stream block.
type FluxStream struct {
	Mod          Linear // modulation: dim -> 6 x dim (shift, scale, gate for the attention, then for the MLP)
	QKV          Linear // dim -> 3 x dim (query, key, value)
	QNorm, KNorm backend.DevicePtr
	Proj         Linear // attention output projection
	MLP0, MLP2   Linear // dim -> MLPHidden and back, GELU (tanh) in between
}

// FluxDoubleBlock is a double-stream (MM-DiT) block.
type FluxDoubleBlock struct{ Img, Txt FluxStream }

// FluxSingleBlock is a single-stream block: attention and MLP run in parallel on
// the concatenated tokens.
type FluxSingleBlock struct {
	Mod          Linear // dim -> 3 x dim (shift, scale, gate)
	Linear1      Linear // dim -> 3 x dim (qkv) + MLPHidden
	Linear2      Linear // dim + MLPHidden -> dim
	QNorm, KNorm backend.DevicePtr
}

// FluxWeights are the weights of the transformer.
type FluxWeights struct {
	ImgIn, TxtIn          Linear
	TimeIn0, TimeIn1      Linear // sinusoid(TimeDim) -> dim -> dim with SiLU
	VecIn0, VecIn1        Linear // pooled(PooledDim) -> dim -> dim with SiLU
	FinalMod, FinalLinear Linear // dim -> 2 x dim (shift, scale); dim -> InChannels
	Double                []FluxDoubleBlock
	Single                []FluxSingleBlock
}

// FluxHandles are the tensors a caller stages or reads around one denoising step.
type FluxHandles struct {
	// Latents is the packed latent [imgN, InChannels]; the step updates it in place.
	Latents ggraph.TensorID
	// Txt is the text embedding [txtN, JointDim], Pooled the pooled vector
	// [PooledDim], TSin the sinusoidal timestep embedding [TimeDim] and DTile the
	// Euler step size broadcast to [imgN, InChannels].
	Txt, Pooled, TSin, DTile ggraph.TensorID
	// Cos and Sin are the rotary tables [Heads x (txtN+imgN) x HeadDim/2]: row
	// (head, token) holds the angle terms of the token, see FluxRopeTables.
	Cos, Sin ggraph.TensorID
	// Zeros (must stay zero) and Ones (must be filled with ones) hold
	// (txtN+imgN) x max(Dim, MLPHidden) floats.
	Zeros, Ones ggraph.TensorID
	// Velocity is the model output [imgN, InChannels] of the last step.
	Velocity ggraph.TensorID
	// Image is the updated latents unpacked to the VAE layout [InChannels/4, 2 gridH, 2 gridW].
	Image ggraph.TensorID
}

// FluxOnesFloats returns the size of the Ones tensor, FluxZerosFloats of Zeros.
func FluxOnesFloats(s FluxSpec, imgN, txtN int) int { return (imgN + txtN) * s.MLPHidden }

// FluxZerosFloats returns the size of the Zeros tensor.
func FluxZerosFloats(s FluxSpec, imgN, txtN int) int { return (imgN + txtN) * s.Dim() }

// ApplyRope rotates the [heads, hd] features of every one of the n token rows of
// x with the tables cos/sin ([heads, n, hd/2]) and returns them head-major,
// [heads, n, hd], with the features of every row reordered to (all even-index
// outputs, then all odd-index outputs). The reordering is the same for queries and
// keys, so their dot products are unchanged; values are never rotated.
//
// The rotation pairs adjacent features (x[2i], x[2i+1]) as FLUX does:
// out[2i] = x[2i] cos - x[2i+1] sin, out[2i+1] = x[2i+1] cos + x[2i] sin.
func (g *Builder) ApplyRope(name string, x, cos, sin ggraph.TensorID, heads, n, hd int) ggraph.TensorID {
	half := hd / 2
	rows := heads * n
	split := g.TransposePermute(name+".split", x, []int{n, heads, half, 2}, []int{1, 0, 3, 2})
	xe := g.P.Tensor(name+".xe", rows*half)
	xo := g.P.Tensor(name+".xo", rows*half)
	g.sliceInto(name+".even", split, xe, rows, hd, 0, half)
	g.sliceInto(name+".odd", split, xo, rows, hd, half, half)

	rot := g.P.Tensor(name+".rot", 2*rows*half)
	re := g.P.SubView(name+".re", rot, 0, rows*half)
	ro := g.P.SubView(name+".ro", rot, rows*half, rows*half)
	a := g.P.Tensor(name+".xe_cos", rows*half)
	b := g.P.Tensor(name+".xo_sin", rows*half)
	g.mulInto(name+".xe_cos", xe, cos, a, rows*half)
	g.mulInto(name+".xo_sin", xo, sin, b, rows*half)
	g.resAddInto(name+".re", a, b, re, rows*half, -1)
	c := g.P.Tensor(name+".xo_cos", rows*half)
	d := g.P.Tensor(name+".xe_sin", rows*half)
	g.mulInto(name+".xo_cos", xo, cos, c, rows*half)
	g.mulInto(name+".xe_sin", xe, sin, d, rows*half)
	g.resAddInto(name+".ro", c, d, ro, rows*half, 1)
	return g.TransposePermute(name+".out", rot, []int{2, rows, half}, []int{1, 0, 2})
}

// attendJoint runs scaled dot-product attention over the joint sequence of n
// tokens whose queries/keys/values are the [n, heads x hd] tensors q, k, v (before
// the rotary embedding) and returns the head-major attention output
// [heads, n, hd].
func (g *Builder) attendJoint(name string, s FluxSpec, q, k, v, cos, sin ggraph.TensorID, n int) ggraph.TensorID {
	qr := g.ApplyRope(name+".rq", q, cos, sin, s.Heads, n, s.HeadDim)
	kr := g.ApplyRope(name+".rk", k, cos, sin, s.Heads, n, s.HeadDim)
	vt := g.TransposePermute(name+".vT", v, []int{1, n, s.Heads, s.HeadDim}, []int{0, 2, 3, 1})
	scale := float32(1.0 / math.Sqrt(float64(s.HeadDim)))
	return g.AttendHeads(name, qr, kr, vt, n, n, s.Heads, s.HeadDim, AttendOptions{Scale: scale, Bias: ggraph.INVALID_TENSOR})
}

// fluxConsts bundles the shared constant tensors of one transformer build.
type fluxConsts struct {
	s          FluxSpec
	cos, sin   ggraph.TensorID
	zeros      ggraph.TensorID
	ones       ggraph.TensorID
	imgN, txtN int
}

// modulation returns the shift/scale/gate chunk views of a modulation vector
// [chunks x dim].
func (g *Builder) modChunk(name string, mod ggraph.TensorID, dim, i int) ggraph.TensorID {
	return g.P.SubView(fmt.Sprintf("%s.%d", name, i), mod, i*dim, dim)
}

// BuildFluxDoubleBlock emits one double-stream block and returns the new image
// and text streams. svec is silu(vec), the conditioning vector.
func (g *Builder) BuildFluxDoubleBlock(name string, c *fluxConsts, w *FluxDoubleBlock, img, txt, svec ggraph.TensorID) (ggraph.TensorID, ggraph.TensorID) {
	s := c.s
	dim := s.Dim()
	n := c.txtN + c.imgN
	q := g.P.Tensor(name+".q", n*dim)
	k := g.P.Tensor(name+".k", n*dim)
	v := g.P.Tensor(name+".v", n*dim)

	type streamState struct {
		mod      ggraph.TensorID
		tokens   int
		rowStart int
		w        *FluxStream
		x        ggraph.TensorID
		tag      string
	}
	streams := []*streamState{
		{tokens: c.txtN, rowStart: 0, w: &w.Txt, x: txt, tag: ".txt"},
		{tokens: c.imgN, rowStart: c.txtN, w: &w.Img, x: img, tag: ".img"},
	}
	for _, st := range streams {
		sn := name + st.tag
		st.mod = g.Linear(sn+".mod", svec, st.w.Mod, 1, dim, 6*dim)
		xm := g.adaLN(sn+".norm1", st.x, g.modChunk(sn+".mod", st.mod, dim, 0), g.modChunk(sn+".mod", st.mod, dim, 1), c.ones, st.tokens, dim, s.NormEps)
		qkv := g.Linear(sn+".qkv", xm, st.w.QKV, st.tokens, dim, 3*dim)
		qs := g.P.Tensor(sn+".qs", st.tokens*dim)
		ks := g.P.Tensor(sn+".ks", st.tokens*dim)
		g.sliceInto(sn+".qs", qkv, qs, st.tokens, 3*dim, 0, dim)
		g.sliceInto(sn+".ks", qkv, ks, st.tokens, 3*dim, dim, dim)
		qd := g.P.SubView(sn+".qd", q, st.rowStart*dim, st.tokens*dim)
		kd := g.P.SubView(sn+".kd", k, st.rowStart*dim, st.tokens*dim)
		vd := g.P.SubView(sn+".vd", v, st.rowStart*dim, st.tokens*dim)
		g.rmsNormInto(sn+".qnorm", qs, st.w.QNorm, qd, st.tokens*s.Heads, s.HeadDim, s.NormEps)
		g.rmsNormInto(sn+".knorm", ks, st.w.KNorm, kd, st.tokens*s.Heads, s.HeadDim, s.NormEps)
		g.sliceInto(sn+".vs", qkv, vd, st.tokens, 3*dim, 2*dim, dim)
	}

	attn := g.attendJoint(name+".attn", s, q, k, v, c.cos, c.sin, n)
	flat := g.TransposePermute(name+".attnT", attn, []int{1, s.Heads, n, s.HeadDim}, []int{0, 2, 1, 3})

	out := make([]ggraph.TensorID, 2)
	for i, st := range streams {
		sn := name + st.tag
		part := g.P.SubView(sn+".part", flat, st.rowStart*dim, st.tokens*dim)
		proj := g.Linear(sn+".proj", part, st.w.Proj, st.tokens, dim, dim)
		x1 := g.P.Tensor(sn+".x1", st.tokens*dim)
		g.gatedAdd(sn+".attn_res", st.x, proj, g.modChunk(sn+".mod", st.mod, dim, 2), c.zeros, x1, st.tokens, dim)
		xm := g.adaLN(sn+".norm2", x1, g.modChunk(sn+".mod", st.mod, dim, 3), g.modChunk(sn+".mod", st.mod, dim, 4), c.ones, st.tokens, dim, s.NormEps)
		h := g.Linear(sn+".mlp0", xm, st.w.MLP0, st.tokens, dim, s.MLPHidden)
		act := g.geluTanh(sn+".mlp_act", h, c.ones, st.tokens*s.MLPHidden)
		y := g.Linear(sn+".mlp2", act, st.w.MLP2, st.tokens, s.MLPHidden, dim)
		x2 := g.P.Tensor(sn+".x2", st.tokens*dim)
		g.gatedAdd(sn+".mlp_res", x1, y, g.modChunk(sn+".mod", st.mod, dim, 5), c.zeros, x2, st.tokens, dim)
		out[i] = x2
	}
	return out[1], out[0]
}

// BuildFluxSingleBlock emits one single-stream block over the joint sequence x
// ([txtN+imgN, dim]) and returns the new sequence.
func (g *Builder) BuildFluxSingleBlock(name string, c *fluxConsts, w *FluxSingleBlock, x, svec ggraph.TensorID) ggraph.TensorID {
	s := c.s
	dim := s.Dim()
	n := c.txtN + c.imgN
	mod := g.Linear(name+".mod", svec, w.Mod, 1, dim, 3*dim)
	xm := g.adaLN(name+".norm", x, g.modChunk(name+".mod", mod, dim, 0), g.modChunk(name+".mod", mod, dim, 1), c.ones, n, dim, s.NormEps)
	l1 := g.Linear(name+".linear1", xm, w.Linear1, n, dim, 3*dim+s.MLPHidden)

	qs := g.P.Tensor(name+".qs", n*dim)
	ks := g.P.Tensor(name+".ks", n*dim)
	v := g.P.Tensor(name+".v", n*dim)
	mlp := g.P.Tensor(name+".mlp", n*s.MLPHidden)
	g.sliceInto(name+".qs", l1, qs, n, 3*dim+s.MLPHidden, 0, dim)
	g.sliceInto(name+".ks", l1, ks, n, 3*dim+s.MLPHidden, dim, dim)
	g.sliceInto(name+".vs", l1, v, n, 3*dim+s.MLPHidden, 2*dim, dim)
	g.sliceInto(name+".mlp", l1, mlp, n, 3*dim+s.MLPHidden, 3*dim, s.MLPHidden)
	q := g.P.Tensor(name+".q", n*dim)
	k := g.P.Tensor(name+".k", n*dim)
	g.rmsNormInto(name+".qnorm", qs, w.QNorm, q, n*s.Heads, s.HeadDim, s.NormEps)
	g.rmsNormInto(name+".knorm", ks, w.KNorm, k, n*s.Heads, s.HeadDim, s.NormEps)

	attn := g.attendJoint(name+".attn", s, q, k, v, c.cos, c.sin, n)
	act := g.geluTanh(name+".mlp_act", mlp, c.ones, n*s.MLPHidden)

	// linear2 reads [attention | mlp] per row. The two halves are produced
	// feature-major into one [dim+MLPHidden, n] tensor (adjacent in memory) and
	// transposed once.
	cat := g.P.Tensor(name+".cat", (dim+s.MLPHidden)*n)
	catAttn := g.P.SubView(name+".cat_attn", cat, 0, dim*n)
	catMLP := g.P.SubView(name+".cat_mlp", cat, dim*n, s.MLPHidden*n)
	g.transposeInto(name+".attn_fm", attn, catAttn, []int{s.Heads, n, s.HeadDim}, []int{0, 2, 1})
	g.transposeInto(name+".mlp_fm", act, catMLP, []int{n, s.MLPHidden}, []int{1, 0})
	rowMajor := g.TransposePermute(name+".cat_rm", cat, []int{dim + s.MLPHidden, n}, []int{1, 0})

	y := g.Linear(name+".linear2", rowMajor, w.Linear2, n, dim+s.MLPHidden, dim)
	out := g.P.Tensor(name+".out", n*dim)
	g.gatedAdd(name+".res", x, y, g.modChunk(name+".mod", mod, dim, 2), c.zeros, out, n, dim)
	return out
}

// embedMLP is the MLPEmbedder of FLUX: Linear, SiLU, Linear.
func (g *Builder) embedMLP(name string, in ggraph.TensorID, l0, l1 Linear, k, dim int) ggraph.TensorID {
	h := g.Linear(name+".0", in, l0, 1, k, dim)
	a := g.P.Tensor(name+".act", dim)
	g.siluInto(name+".act", h, a, dim)
	return g.Linear(name+".1", a, l1, 1, dim, dim)
}

// BuildFluxTransformer emits one denoising step of FLUX for imgN image tokens and
// txtN text tokens: it computes the velocity v of the packed latents and updates
// them in place, latents += dtile * v (the Euler step of the flow-matching
// scheduler). The tensors the caller must stage are in the returned handles.
func (g *Builder) BuildFluxTransformer(w *FluxWeights, s FluxSpec, gridH, gridW, txtN int) (*FluxHandles, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	if gridH <= 0 || gridW <= 0 || txtN <= 0 {
		return nil, fmt.Errorf("flux: %dx%d image tokens and %d text tokens", gridH, gridW, txtN)
	}
	if s.InChannels%4 != 0 {
		return nil, fmt.Errorf("flux: %d latent token channels are not 4 x the latent channels", s.InChannels)
	}
	imgN := gridH * gridW
	latC := s.InChannels / 4
	if w == nil || len(w.Double) == 0 && len(w.Single) == 0 {
		return nil, fmt.Errorf("flux: no transformer blocks")
	}
	dim := s.Dim()
	n := imgN + txtN
	h := &FluxHandles{
		Latents:  g.P.Pinned("flux.latents", imgN*s.InChannels),
		Txt:      g.P.Pinned("flux.txt", txtN*s.JointDim),
		Pooled:   g.P.Pinned("flux.pooled", s.PooledDim),
		TSin:     g.P.Pinned("flux.tsin", s.TimeDim),
		DTile:    g.P.Pinned("flux.dtile", imgN*s.InChannels),
		Cos:      g.P.Pinned("flux.cos", s.Heads*n*(s.HeadDim/2)),
		Sin:      g.P.Pinned("flux.sin", s.Heads*n*(s.HeadDim/2)),
		Velocity: g.P.Pinned("flux.velocity", imgN*s.InChannels),
		Image:    g.P.Pinned("flux.image", imgN*s.InChannels),
		Zeros:    g.P.Pinned("flux.zeros", FluxZerosFloats(s, imgN, txtN)),
		Ones:     g.P.Pinned("flux.ones", FluxOnesFloats(s, imgN, txtN)),
	}
	c := &fluxConsts{s: s, cos: h.Cos, sin: h.Sin, zeros: h.Zeros, ones: h.Ones, imgN: imgN, txtN: txtN}

	// conditioning vector: time MLP + pooled-text MLP, then SiLU for the modulations
	tv := g.embedMLP("flux.time_in", h.TSin, w.TimeIn0, w.TimeIn1, s.TimeDim, dim)
	pv := g.embedMLP("flux.vec_in", h.Pooled, w.VecIn0, w.VecIn1, s.PooledDim, dim)
	vec := g.P.Tensor("flux.vec", dim)
	g.resAddInto("flux.vec", tv, pv, vec, dim, 1)
	svec := g.P.Tensor("flux.svec", dim)
	g.siluInto("flux.svec", vec, svec, dim)

	img := g.Linear("flux.img_in", h.Latents, w.ImgIn, imgN, s.InChannels, dim)
	txt := g.Linear("flux.txt_in", h.Txt, w.TxtIn, txtN, s.JointDim, dim)
	for i := range w.Double {
		img, txt = g.BuildFluxDoubleBlock(fmt.Sprintf("flux.double%d", i), c, &w.Double[i], img, txt, svec)
	}

	// joint sequence: text tokens first, then image tokens
	x := g.P.Tensor("flux.joint", n*dim)
	g.CopyInto("flux.joint_txt", txt, g.P.SubView("flux.joint.txt", x, 0, txtN*dim), txtN*dim)
	g.CopyInto("flux.joint_img", img, g.P.SubView("flux.joint.img", x, txtN*dim, imgN*dim), imgN*dim)
	for i := range w.Single {
		x = g.BuildFluxSingleBlock(fmt.Sprintf("flux.single%d", i), c, &w.Single[i], x, svec)
	}

	// final layer on the image tokens only
	xi := g.P.SubView("flux.final.img", x, txtN*dim, imgN*dim)
	fmod := g.Linear("flux.final.mod", svec, w.FinalMod, 1, dim, 2*dim)
	fx := g.adaLN("flux.final.norm", xi, g.modChunk("flux.final.mod", fmod, dim, 0), g.modChunk("flux.final.mod", fmod, dim, 1), c.ones, imgN, dim, s.NormEps)
	vel := g.Linear("flux.final.linear", fx, w.FinalLinear, imgN, dim, s.InChannels)
	g.CopyInto("flux.velocity", vel, h.Velocity, imgN*s.InChannels)

	// Euler step: latents += dt * v
	scaled := g.P.Tensor("flux.dv", imgN*s.InChannels)
	g.mulInto("flux.dv", vel, h.DTile, scaled, imgN*s.InChannels)
	g.resAddInto("flux.euler", h.Latents, scaled, h.Latents, imgN*s.InChannels, 1)

	// unpack the updated tokens [grid, c x 2 x 2] into the latent image [c, 2 gridH, 2 gridW]
	step := g.TransposePermute("flux.unpack.a", h.Latents, []int{gridH, gridW, latC * 2, 2}, []int{0, 2, 1, 3})
	g.transposeInto("flux.unpack.b", step, h.Image, []int{gridH, latC, 2, gridW * 2}, []int{1, 0, 2, 3})
	return h, g.Err()
}
