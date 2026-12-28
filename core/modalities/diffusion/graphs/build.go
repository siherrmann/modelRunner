package graphs

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/model"
)

const (
	VAE_STOP_NONE      VAEStopAfter = ""         // TODO: add info
	VAE_STOP_CONV_IN   VAEStopAfter = "conv_in"  // TODO: add info
	VAE_STOP_MID_RES_1 VAEStopAfter = "mid_res1" // TODO: add info
	VAE_STOP_MID_ATTN  VAEStopAfter = "mid_attn" // TODO: add info
	VAE_STOP_MID       VAEStopAfter = "mid"      // TODO: add info
	VAE_STOP_CONV_OUT  VAEStopAfter = "conv_out" // before the unit-range scaling and clamp
)

// Graph construction for the ICB U-Net.
//
// Every helper below runs in BOTH planner passes. The measure pass declares
// tensors and advances the op counter (kb == nil, nothing is emitted); the emit
// pass replays exactly the same calls against a ProgramBuilder with resolved
// offsets. Weight offsets are assigned in the first pass and are stable in the
// second because the packer dedupes by pointer, so a helper can ask for them
// unconditionally in both.
//
// The invariant that keeps the two passes in lockstep: a helper must declare
// the same tensors, in the same order, with the same sizes, regardless of pass.
// ggraph.TensorPlanner.declare panics on divergence rather than mis-addressing memory.

// Builder carries the planner, the weight packer and (in the emit pass) the
// builder being filled.
type Builder struct {
	P  *ggraph.TensorPlanner
	W  *ggraph.WeightPacker
	KB *gprogram.ProgramBuilder // nil during the measure pass
	// batch is 1 for a single CFG branch. The free-concat layout in
	// ggraph.TensorPlanner.SubView is only valid at batch 1 (an NCHW channel concat is
	// plain adjacency only when the batch dimension does not interleave), so
	// this is asserted rather than parameterised.
	batch int
	errs  []error
}

func NewBuilder() *Builder {
	return &Builder{P: ggraph.NewTensorPlanner(), W: ggraph.NewWeightPacker(), batch: 1}
}

func (g *Builder) fail(format string, args ...any) {
	g.errs = append(g.errs, fmt.Errorf(format, args...))
}

func (g *Builder) Err() error {
	if len(g.errs) == 0 {
		return nil
	}
	return g.errs[0]
}

func (g *Builder) Emitting() bool { return g.KB != nil }

func (g *Builder) Off(id ggraph.TensorID) uint64 {
	if !g.Emitting() {
		return 0
	}
	return g.P.Offset(id)
}

// TODO: add comment
func (g *Builder) wOff(name string, ptr backend.DevicePtr) uint64 {
	off, err := g.W.Add(name, ptr)
	if err != nil {
		g.fail("%s: %w", name, err)
		return 0
	}
	return intconv.To[uint64](off)
}

// TODO: add comment
func (g *Builder) wOrZeros(name string, ptr backend.DevicePtr, floats int) uint64 {
	if ptr == nil {
		off, err := g.W.Zeros(floats)
		if err != nil {
			g.fail("%s: %w", name, err)
			return 0
		}
		return intconv.To[uint64](off)
	}
	return g.wOff(name, ptr)
}

// TODO: add comment
func (g *Builder) wOptOff(name string, ptr backend.DevicePtr) uint64 {
	if ptr == nil {
		return 0
	}
	return g.wOff(name, ptr)
}

// TODO: add comment
func (g *Builder) wBiasOff(name string, ptr backend.DevicePtr, floats int) uint64 {
	if ptr == nil {
		off, err := g.W.Zeros(floats)
		if err != nil {
			g.fail("%s: %w", name, err)
			return 0
		}
		return intconv.To[uint64](off)
	}
	return g.wOff(name, ptr)
}

// --- op helpers ------------------------------------------------------------

// TODO: add comment
func (g *Builder) GroupNorm32(name string, in ggraph.TensorID, gamma, beta backend.DevicePtr,
	channels, h, w int) ggraph.TensorID {
	out := g.P.Tensor(name, channels*h*w)
	g.P.Touch(in)
	gOff := g.wOptOff(name+".gamma", gamma)
	bOff := g.wOptOff(name+".beta", beta)
	groups := 32
	if channels < groups {
		groups = channels
	}
	if g.Emitting() {
		g.KB.GroupNorm(g.Off(in), gOff, bOff, g.Off(out), g.batch, channels, h, w, groups, 1e-5, false)
	}
	g.P.Op()
	return out
}

func (g *Builder) SiLU(name string, in ggraph.TensorID, n int) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.SiLU(g.Off(in), g.Off(out), n)
	}
	g.P.Op()
	return out
}

func (g *Builder) Conv2D(name string, in ggraph.TensorID, weight, bias backend.DevicePtr,
	inC, outC, h, w, kH, kW, sH, sW, pH, pW int) ggraph.TensorID {
	outH := (h+2*pH-kH)/sH + 1
	outW := (w+2*pW-kW)/sW + 1
	if outH <= 0 || outW <= 0 {
		g.fail("%s: conv produces empty output %dx%d", name, outH, outW)
		return in
	}
	out := g.P.Tensor(name, g.batch*outC*outH*outW)
	g.P.Touch(in)
	wo := g.wOrZeros(name+".w", weight, outC*inC*kH*kW)
	bo := g.wBiasOff(name+".b", bias, outC)
	if g.Emitting() {
		g.KB.Conv2D(g.Off(in), wo, bo, g.Off(out), g.batch, inC, outC, h, w, kH, kW, sH, sW, pH, pW, false)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) denseGEMV(name string, in ggraph.TensorID, weight backend.DevicePtr, k, n int) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	wo := g.wOrZeros(name+".w", weight, n*k)
	if g.Emitting() {
		g.KB.QuantizedGEMM(g.Off(in), wo, g.Off(out), 1, k, n, gprogram.QUANT_FP_32)
	}
	g.P.Op()
	return out
}

func (g *Builder) elementwiseAdd(name string, a, b ggraph.TensorID, n int) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(a)
	g.P.Touch(b)
	if g.Emitting() {
		g.KB.ElementwiseAdd(g.Off(a), g.Off(b), g.Off(out), n)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) biasAddNCHW(name string, in, bias ggraph.TensorID, channels, spatial int) ggraph.TensorID {
	out := g.P.Tensor(name, g.batch*channels*spatial)
	g.P.Touch(in)
	g.P.Touch(bias)
	if g.Emitting() {
		g.KB.BiasAddNCHW(g.Off(in), g.Off(bias), g.Off(out), g.batch, channels, spatial, true)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) AddBias(name string, in ggraph.TensorID, bias backend.DevicePtr, rows, cols int) ggraph.TensorID {
	out := g.P.Tensor(name, rows*cols)
	g.P.Touch(in)
	bo := g.wOrZeros(name+".bias", bias, cols)
	if g.Emitting() {
		g.KB.AddBias(g.Off(in), bo, g.Off(out), rows, cols)
	}
	g.P.Op()
	return out
}

// --- blocks ----------------------------------------------------------------

// TODO: add comment
func (g *Builder) BuildResNet2DBlock(name string, blk *ResNet2DBlock, in, temb ggraph.TensorID, h, w int) ggraph.TensorID {
	inC, outC := blk.InChannels, blk.OutChannels
	wts := &blk.Weights

	x := g.GroupNorm32(name+".norm1", in, wts.InNormWeight, wts.InNormBias, inC, h, w)
	x = g.SiLU(name+".act1", x, g.batch*inC*h*w)
	x = g.Conv2D(name+".conv1", x, wts.InConvWeight, wts.InConvBias, inC, outC, h, w, 3, 3, 1, 1, 1, 1)

	if temb != ggraph.INVALID_TENSOR && wts.EmbProjWeight != nil {
		t := g.SiLU(name+".temb_act", temb, blk.EmbDim)
		t = g.denseGEMV(name+".temb_proj", t, wts.EmbProjWeight, blk.EmbDim, outC)
		if wts.EmbProjBias != nil {
			t = g.AddBias(name+".temb_bias", t, wts.EmbProjBias, 1, outC)
		}
		x = g.biasAddNCHW(name+".temb_add", x, t, outC, h*w)
	}

	x = g.GroupNorm32(name+".norm2", x, wts.OutNormWeight, wts.OutNormBias, outC, h, w)
	x = g.SiLU(name+".act2", x, g.batch*outC*h*w)
	x = g.Conv2D(name+".conv2", x, wts.OutConvWeight, wts.OutConvBias, outC, outC, h, w, 3, 3, 1, 1, 1, 1)

	skip := in
	if wts.SkipConvWeight != nil {
		skip = g.Conv2D(name+".skip", in, wts.SkipConvWeight, wts.SkipConvBias, inC, outC, h, w, 1, 1, 1, 1, 0, 0)
	}
	if inC == outC || wts.SkipConvWeight != nil {
		x = g.elementwiseAdd(name+".residual", x, skip, g.batch*outC*h*w)
	}
	return x
}

// TODO: add comment
func (g *Builder) upsample2D(name string, in ggraph.TensorID, channels, h, w int) ggraph.TensorID {
	out := g.P.Tensor(name, g.batch*channels*h*2*w*2)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.NearestUpsample2D(g.Off(in), g.Off(out), g.batch, channels, h, w, 2)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) BuildDownsample2DBlock(name string, blk *Downsample2DBlock, in ggraph.TensorID, h, w int) ggraph.TensorID {
	return g.Conv2D(name+".conv", in, blk.ConvW, blk.ConvB,
		blk.Channels, blk.Channels, h, w, 3, 3, 2, 2, 1, 1)
}

// TODO: add comment
func (g *Builder) BuildUpsample2DBlock(name string, blk *Upsample2DBlock, in ggraph.TensorID, h, w int) ggraph.TensorID {
	up := g.upsample2D(name+".up", in, blk.Channels, h, w)
	return g.Conv2D(name+".conv", up, blk.ConvW, blk.ConvB,
		blk.Channels, blk.Channels, h*2, w*2, 3, 3, 1, 1, 1, 1)
}

// TODO: add comment
func (g *Builder) layerNorm(name string, in ggraph.TensorID, gamma, beta backend.DevicePtr,
	rows, dim int) ggraph.TensorID {
	out := g.P.Tensor(name, rows*dim)
	g.P.Touch(in)
	go_ := g.wOrZeros(name+".gamma", gamma, dim)
	bo := g.wOrZeros(name+".beta", beta, dim)
	if g.Emitting() {
		g.KB.LayerNorm(g.Off(in), go_, bo, g.Off(out), rows, dim, 1e-5)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) Matmul(name string, in ggraph.TensorID, weight backend.DevicePtr, m, k, n int) ggraph.TensorID {
	out := g.P.Tensor(name, m*n)
	g.P.Touch(in)
	wo := g.wOrZeros(name+".w", weight, n*k)
	if g.Emitting() {
		g.KB.QuantizedGEMM(g.Off(in), wo, g.Off(out), m, k, n, gprogram.QUANT_FP_32)
	}
	g.P.Op()
	return out
}

func (g *Builder) GeGLU(name string, gate, up ggraph.TensorID, dim int) ggraph.TensorID {
	out := g.P.Tensor(name, dim)
	g.P.Touch(gate)
	g.P.Touch(up)
	if g.Emitting() {
		g.KB.GeGLU(g.Off(gate), g.Off(up), g.Off(out), dim)
	}
	g.P.Op()
	return out
}

func (g *Builder) slice(name string, in ggraph.TensorID, outerDim, innerDim, start, length int) ggraph.TensorID {
	out := g.P.Tensor(name, outerDim*length)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.Slice(g.Off(in), g.Off(out), outerDim, innerDim, start, length)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) BuildFeedForward(name string, ff *FeedForward, in ggraph.TensorID, totalTokens int) ggraph.TensorID {
	outDim := ff.InnerDim
	if ff.IsGeGLU {
		outDim = ff.InnerDim * 2
	}

	hidden := g.Matmul(name+".gate", in, ff.GateWeight, totalTokens, ff.Dim, outDim)
	if ff.GateBias != nil {
		hidden = g.AddBias(name+".gate_bias", hidden, ff.GateBias, totalTokens, outDim)
	}

	var act ggraph.TensorID
	if ff.IsGeGLU {
		up := g.slice(name+".up", hidden, totalTokens, outDim, 0, ff.InnerDim)
		gate := g.slice(name+".gate_half", hidden, totalTokens, outDim, ff.InnerDim, ff.InnerDim)
		act = g.GeGLU(name+".geglu", gate, up, totalTokens*ff.InnerDim)
	} else {
		act = g.SiLU(name+".act", hidden, totalTokens*ff.InnerDim)
	}

	out := g.Matmul(name+".out", act, ff.OutWeight, totalTokens, ff.InnerDim, ff.Dim)
	if ff.OutBias != nil {
		out = g.AddBias(name+".out_bias", out, ff.OutBias, totalTokens, ff.Dim)
	}
	return out
}

// --- attention ---------------------------------------------------------------

// TODO: add comment
func (g *Builder) matmulActBInto(name string, a, b, out ggraph.TensorID, m, k, n int) {
	g.P.Touch(a)
	g.P.Touch(b)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.QuantizedGEMMActB(g.Off(a), g.Off(b), g.Off(out), m, k, n)
	}
	g.P.Op()
}

func (g *Builder) TransposePermute(name string, in ggraph.TensorID, shape, perm []int) ggraph.TensorID {
	n := 1
	for _, s := range shape {
		n *= s
	}
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.TransposePermute(g.Off(in), g.Off(out), shape, perm)
	}
	g.P.Op()
	return out
}

func (g *Builder) softmaxRowsInto(name string, in, out ggraph.TensorID, rows, cols int, scale float32) {
	g.P.Touch(in)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.SoftmaxRows(g.Off(in), g.Off(out), rows, cols, scale)
	}
	g.P.Op()
}

// TODO: add comment
func (g *Builder) softmaxRowsCausalInto(name string, in, out ggraph.TensorID, rows, cols, rowOffset int, scale float32) {
	g.P.Touch(in)
	g.P.Touch(out)
	if g.Emitting() {
		g.KB.SoftmaxRowsCausal(g.Off(in), g.Off(out), rows, cols, rowOffset, scale)
	}
	g.P.Op()
}

// AttnWeights is the shared shape of SelfAttentionWeights and
// CrossAttentionWeights (they are field-for-field identical).
type AttnWeights struct {
	QueryWeight, QueryBias backend.DevicePtr
	KeyWeight, KeyBias     backend.DevicePtr
	ValueWeight, ValueBias backend.DevicePtr
	OutWeight, OutBias     backend.DevicePtr
}

// TODO: add comment
func (g *Builder) BuildAttention(name string, w AttnWeights, q, kv ggraph.TensorID,
	seqLenQ, seqLenKV, embDim, contextDim, numHeads, headDim int) ggraph.TensorID {
	return g.BuildAttentionMasked(name, w, q, kv, seqLenQ, seqLenKV, embDim, contextDim, numHeads, headDim, false)
}

// TODO: add comment
func (g *Builder) BuildAttentionMasked(name string, w AttnWeights, q, kv ggraph.TensorID,
	seqLenQ, seqLenKV, embDim, contextDim, numHeads, headDim int, causal bool) ggraph.TensorID {

	if headDim <= 0 {
		headDim = embDim / numHeads
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	proj := func(pname string, src ggraph.TensorID, rows, inDim int, weight, bias backend.DevicePtr) ggraph.TensorID {
		t := g.Matmul(pname, src, weight, rows, inDim, embDim)
		if bias != nil {
			t = g.AddBias(pname+"_bias", t, bias, rows, embDim)
		}
		return t
	}
	dQ := proj(name+".q", q, seqLenQ, embDim, w.QueryWeight, w.QueryBias)
	dK := proj(name+".k", kv, seqLenKV, contextDim, w.KeyWeight, w.KeyBias)
	dV := proj(name+".v", kv, seqLenKV, contextDim, w.ValueWeight, w.ValueBias)

	qP := g.TransposePermute(name+".qT", dQ, []int{1, seqLenQ, numHeads, headDim}, []int{0, 2, 1, 3})
	kP := g.TransposePermute(name+".kT", dK, []int{1, seqLenKV, numHeads, headDim}, []int{0, 2, 1, 3})
	vP := g.TransposePermute(name+".vT", dV, []int{1, seqLenKV, numHeads, headDim}, []int{0, 2, 3, 1})

	attn := g.AttendHeads(name, qP, kP, vP, seqLenQ, seqLenKV, numHeads, headDim,
		AttendOptions{Scale: scale, Causal: causal, Bias: ggraph.INVALID_TENSOR})

	flat := g.TransposePermute(name+".attnT", attn,
		[]int{1, numHeads, seqLenQ, headDim}, []int{0, 2, 1, 3})

	out := g.Matmul(name+".out", flat, w.OutWeight, seqLenQ, embDim, embDim)
	if w.OutBias != nil {
		out = g.AddBias(name+".out_bias", out, w.OutBias, seqLenQ, embDim)
	}
	return out
}

// TODO: add comment
func attnWeightsFrom(w model.CrossAttentionWeights) AttnWeights {
	return AttnWeights{
		QueryWeight: w.QueryWeight, QueryBias: w.QueryBias,
		KeyWeight: w.KeyWeight, KeyBias: w.KeyBias,
		ValueWeight: w.ValueWeight, ValueBias: w.ValueBias,
		OutWeight: w.OutWeight, OutBias: w.OutBias,
	}
}

// TODO: add comment
func (g *Builder) BuildTransformerBlock(name string, tb *TransformerBlock,
	in, context ggraph.TensorID, seqLenQ, seqLenKV int) ggraph.TensorID {
	embDim := tb.Dim
	tokens := seqLenQ
	n := tokens * embDim
	headDim := tb.HeadDim
	if headDim <= 0 {
		headDim = embDim / tb.NumHeads
	}
	w := &tb.Weights

	x := in
	norm1 := g.layerNorm(name+".norm1", x, w.Norm1Weight, w.Norm1Bias, tokens, embDim)
	attn1 := g.BuildAttention(name+".attn1", attnWeightsFrom(w.Attn1), norm1, norm1,
		seqLenQ, seqLenQ, embDim, embDim, tb.NumHeads, headDim)
	x = g.elementwiseAdd(name+".res1", x, attn1, n)

	if context != ggraph.INVALID_TENSOR && w.Attn2.QueryWeight != nil {
		norm2 := g.layerNorm(name+".norm2", x, w.Norm2Weight, w.Norm2Bias, tokens, embDim)
		attn2 := g.BuildAttention(name+".attn2", attnWeightsFrom(w.Attn2), norm2, context,
			seqLenQ, seqLenKV, embDim, tb.ContextDim, tb.NumHeads, headDim)
		x = g.elementwiseAdd(name+".res2", x, attn2, n)
	}

	norm3 := g.layerNorm(name+".norm3", x, w.Norm3Weight, w.Norm3Bias, tokens, embDim)
	ff := &FeedForward{
		Prefix: name + ".ff", Dim: embDim, InnerDim: tb.InnerDim, IsGeGLU: true,
		GateWeight: w.FFN.GateWeight, GateBias: w.FFN.GateBias,
		OutWeight: w.FFN.DownWeight, OutBias: w.FFN.DownBias,
	}
	ffOut := g.BuildFeedForward(name+".ff", ff, norm3, tokens)
	return g.elementwiseAdd(name+".res3", x, ffOut, n)
}

// TODO: add comment
func (g *Builder) BuildSpatialTransformerBlock(name string, st *SpatialTransformerBlock,
	in, context ggraph.TensorID, channels, h, w, seqLenKV int) ggraph.TensorID {
	innerDim := st.Weights.InnerDim
	if innerDim <= 0 {
		innerDim = channels
	}
	seqLen := h * w
	wts := &st.Weights

	x := g.GroupNorm32(name+".norm", in, wts.NormWeight, wts.NormBias, channels, h, w)
	x = g.Conv2D(name+".proj_in", x, wts.ProjInWeight, wts.ProjInBias,
		channels, innerDim, h, w, 1, 1, 1, 1, 0, 0)
	seq := g.TransposePermute(name+".to_seq", x, []int{1, innerDim, h, w}, []int{0, 2, 3, 1})

	headDim := st.HeadDim
	if headDim <= 0 && st.NumHeads > 0 {
		headDim = innerDim / st.NumHeads
	}
	tb := &TransformerBlock{
		Prefix: name + ".tb", Dim: innerDim, NumHeads: st.NumHeads, HeadDim: st.HeadDim,
		ContextDim: st.ContextDim, InnerDim: innerDim * 4,
		Weights: model.TransformerBlockWeights{
			Norm1Weight: wts.Norm1Weight, Norm1Bias: wts.Norm1Bias,
			Attn1:       model.CrossAttentionWeights(wts.Attn1),
			Norm2Weight: wts.Norm2Weight, Norm2Bias: wts.Norm2Bias,
			Attn2:       wts.Attn2,
			Norm3Weight: wts.Norm3Weight, Norm3Bias: wts.Norm3Bias,
			FFN: model.FeedForwardWeights{
				GateWeight: wts.FFProjWeight, GateBias: wts.FFProjBias,
				DownWeight: wts.FFOutWeight, DownBias: wts.FFOutBias,
			},
		},
	}
	_ = headDim
	seq = g.BuildTransformerBlock(name+".tb", tb, seq, context, seqLen, seqLenKV)

	for k := range wts.ExtraBlocks {
		extra := &TransformerBlock{
			Prefix: fmt.Sprintf("%s.tb%d", name, k+1), Dim: innerDim, NumHeads: st.NumHeads, HeadDim: st.HeadDim,
			ContextDim: st.ContextDim, InnerDim: innerDim * 4, Weights: wts.ExtraBlocks[k],
		}
		seq = g.BuildTransformerBlock(extra.Prefix, extra, seq, context, seqLen, seqLenKV)
	}

	x = g.TransposePermute(name+".to_map", seq, []int{1, h, w, innerDim}, []int{0, 3, 1, 2})
	x = g.Conv2D(name+".proj_out", x, wts.ProjOutWeight, wts.ProjOutBias,
		innerDim, channels, h, w, 1, 1, 1, 1, 0, 0)
	return g.elementwiseAdd(name+".residual", in, x, channels*seqLen)
}

// --- U-Net trunk -------------------------------------------------------------

// TODO: add comment
func (g *Builder) CopyInto(name string, src, dst ggraph.TensorID, n int) {
	g.P.Touch(src)
	g.P.Touch(dst)
	if g.Emitting() {
		g.KB.Slice(g.Off(src), g.Off(dst), 1, n, 0, n)
	}
	g.P.Op()
}

// TODO: add comment
func (g *Builder) ConcatChannels(name string, a, b ggraph.TensorID, aC, bC, h, w int) ggraph.TensorID {
	hw := h * w
	out := g.P.Tensor(name, (aC+bC)*hw)
	aHalf := g.P.SubView(name+".a", out, 0, aC*hw)
	bHalf := g.P.SubView(name+".b", out, aC*hw, bC*hw)
	g.CopyInto(name+".copy_a", a, aHalf, aC*hw)
	g.CopyInto(name+".copy_b", b, bHalf, bC*hw)
	return out
}

// TODO: add comment
func (g *Builder) BuildTimeEmbedding(r *UNetWeights, sinusoid ggraph.TensorID, inDim, outDim int) ggraph.TensorID {
	if r.TimeEmbed0W == nil || r.TimeEmbed2W == nil {
		return sinusoid
	}
	t := g.Matmul("temb.0", sinusoid, r.TimeEmbed0W, 1, inDim, outDim)
	if r.TimeEmbed0B != nil {
		t = g.AddBias("temb.0_bias", t, r.TimeEmbed0B, 1, outDim)
	}
	t = g.SiLU("temb.act", t, outDim)
	t = g.Matmul("temb.2", t, r.TimeEmbed2W, 1, outDim, outDim)
	if r.TimeEmbed2B != nil {
		t = g.AddBias("temb.2_bias", t, r.TimeEmbed2B, 1, outDim)
	}
	return t
}

// BuildAddEmbedding emits the SDXL add_embedding MLP on the conditioning vector
// addCond (inDim floats): linear_1, SiLU, linear_2. Its result has the width of
// the time embedding (outDim) and is added to it by the caller.
func (g *Builder) BuildAddEmbedding(r *UNetWeights, addCond ggraph.TensorID, inDim, outDim int) ggraph.TensorID {
	a := g.Matmul("aemb.0", addCond, r.AddEmbed1W, 1, inDim, outDim)
	if r.AddEmbed1B != nil {
		a = g.AddBias("aemb.0_bias", a, r.AddEmbed1B, 1, outDim)
	}
	a = g.SiLU("aemb.act", a, outDim)
	a = g.Matmul("aemb.2", a, r.AddEmbed2W, 1, outDim, outDim)
	if r.AddEmbed2B != nil {
		a = g.AddBias("aemb.2_bias", a, r.AddEmbed2B, 1, outDim)
	}
	return a
}

// unetSkip mirrors the eager skipConnection stack entry.
type unetSkip struct {
	id       ggraph.TensorID
	channels int
	h, w     int
}

// buildEncoder emits the input blocks and the middle block of a U-Net-shaped
// encoder, starting from the conv_in output feat0. It returns the middle block
// output together with the skip stack (feat0 first, then one entry per input
// block) and the resolution the encoder ended at. tag prefixes the planner
// names ("" for the U-Net, "ctrl." for a ControlNet) so the two encoders can
// live in one program.
func (g *Builder) buildEncoder(tag string, r *UNetWeights, feat0, temb, context ggraph.TensorID,
	h, w, seqLenKV int) (ggraph.TensorID, []unetSkip, int, int) {
	const baseChannels = 320
	feat := feat0
	currH, currW := h, w
	skips := []unetSkip{{feat, baseChannels, currH, currW}}

	for i, blk := range r.InputBlocks {
		name := fmt.Sprintf("%sin%d", tag, i)
		if blk.IsDownsample {
			feat = g.Conv2D(name+".down", feat, r.InputDownsampleW[i], r.InputDownsampleB[i],
				blk.InChannels, blk.OutChannels, currH, currW, 3, 3, 2, 2, 1, 1)
			currH, currW = maxInt(currH/2, 1), maxInt(currW/2, 1)
		} else {
			feat = g.BuildResNet2DBlock(name+".res", &r.InputResBlocks[i], feat, temb, currH, currW)
			if blk.HasTransformer {
				feat = g.BuildSpatialTransformerBlock(name+".st", &r.InputSTBlocks[i], feat, context,
					blk.OutChannels, currH, currW, seqLenKV)
			}
		}
		skips = append(skips, unetSkip{feat, blk.OutChannels, currH, currW})
	}

	if r.MidResBlock0.Weights.InNormWeight != nil {
		feat = g.BuildResNet2DBlock(tag+"mid.res0", &r.MidResBlock0, feat, temb, currH, currW)
		feat = g.BuildSpatialTransformerBlock(tag+"mid.st", &r.MidSTBlock1, feat, context,
			r.MidResBlock0.OutChannels, currH, currW, seqLenKV)
		feat = g.BuildResNet2DBlock(tag+"mid.res2", &r.MidResBlock2, feat, temb, currH, currW)
	}
	return feat, skips, currH, currW
}

// BuildControlNet emits a ControlNet into the program and returns its residuals.
//
// It runs the same computation as diffusers' ControlNetModel: conv_in on the
// latents plus the hint embedding of the control image, the U-Net encoder and
// middle block (with the ControlNet's own time embedding), then one 1x1 zero
// convolution per skip connection and one for the middle output, each scaled by
// scale. hint is the control image as a 3 x hintH x hintW tensor; its
// resolution must be 8x the latent resolution.
func (g *Builder) BuildControlNet(c *ControlNetWeights, latents, sinusoid, context, hint ggraph.TensorID,
	latentChannels, h, w, hintH, hintW, seqLenKV int, scale float32) (*ControlResiduals, error) {
	const baseChannels = 320
	if c == nil || c.Enc == nil {
		return nil, fmt.Errorf("BuildControlNet: no ControlNet weights")
	}
	r := c.Enc
	if len(c.Hint) == 0 {
		return nil, fmt.Errorf("BuildControlNet: the hint-embedding network has no convolutions")
	}
	if len(c.ZeroW) != len(r.InputBlocks)+1 || len(c.ZeroB) != len(c.ZeroW) || len(c.ZeroC) != len(c.ZeroW) {
		return nil, fmt.Errorf("BuildControlNet: %d zero convolutions for %d skip connections",
			len(c.ZeroW), len(r.InputBlocks)+1)
	}
	if c.MidW == nil {
		return nil, fmt.Errorf("BuildControlNet: the middle-block zero convolution is missing")
	}

	temb := g.BuildTimeEmbedding(r, sinusoid, baseChannels, baseChannels*4)
	feat := g.Conv2D("ctrl.conv_in", latents, r.ConvInW, r.ConvInB,
		latentChannels, baseChannels, h, w, 3, 3, 1, 1, 1, 1)

	x := hint
	hh, ww := hintH, hintW
	for i, hc := range c.Hint {
		stride := maxInt(hc.Stride, 1)
		x = g.Conv2D(fmt.Sprintf("ctrl.hint%d", i), x, hc.W, hc.B, hc.InC, hc.OutC, hh, ww, 3, 3, stride, stride, 1, 1)
		hh, ww = (hh+2-3)/stride+1, (ww+2-3)/stride+1
		if hc.Activate {
			x = g.SiLU(fmt.Sprintf("ctrl.hint%d.act", i), x, g.batch*hc.OutC*hh*ww)
		}
	}
	if hh != h || ww != w || c.Hint[len(c.Hint)-1].OutC != baseChannels {
		return nil, fmt.Errorf("BuildControlNet: the hint embedding yields %dx%d with %d channels, want %dx%d with %d (the control image must be 8x the latent size)",
			hh, ww, c.Hint[len(c.Hint)-1].OutC, h, w, baseChannels)
	}
	feat = g.elementwiseAdd("ctrl.hint_add", feat, x, baseChannels*h*w)

	feat, skips, currH, currW := g.buildEncoder("ctrl.", r, feat, temb, context, h, w, seqLenKV)

	res := &ControlResiduals{Down: make([]ggraph.TensorID, len(skips))}
	scaled := func(name string, id ggraph.TensorID, n int) ggraph.TensorID {
		if scale == 1 {
			return id
		}
		return g.scale(name, id, n, scale)
	}
	for i, sk := range skips {
		if sk.channels != c.ZeroC[i] {
			return nil, fmt.Errorf("BuildControlNet: skip %d has %d channels but its zero convolution has %d", i, sk.channels, c.ZeroC[i])
		}
		z := g.Conv2D(fmt.Sprintf("ctrl.zero%d", i), sk.id, c.ZeroW[i], c.ZeroB[i],
			sk.channels, sk.channels, sk.h, sk.w, 1, 1, 1, 1, 0, 0)
		res.Down[i] = scaled(fmt.Sprintf("ctrl.zero%d.scaled", i), z, sk.channels*sk.h*sk.w)
	}
	// The middle output has the width of the last skip unless a mid block changes it.
	midC := skips[len(skips)-1].channels
	if r.MidResBlock0.Weights.InNormWeight != nil {
		midC = r.MidResBlock0.OutChannels
	}
	z := g.Conv2D("ctrl.zero_mid", feat, c.MidW, c.MidB, midC, midC, currH, currW, 1, 1, 1, 1, 0, 0)
	res.Mid = scaled("ctrl.zero_mid.scaled", z, midC*currH*currW)
	return res, g.Err()
}

// BuildUNet emits the U-Net without ControlNet residuals.
func (g *Builder) BuildUNet(r *UNetWeights, latents, sinusoid, context, tembDirect ggraph.TensorID,
	latentChannels, h, w, seqLenKV int) (ggraph.TensorID, error) {
	return g.BuildUNetControlled(r, nil, latents, sinusoid, context, tembDirect, latentChannels, h, w, seqLenKV)
}

// BuildUNetControlled emits the U-Net, adding the ControlNet residuals ctrl (when
// non-nil) to the skip connections and to the middle block output, as diffusers
// does with down_block_additional_residuals / mid_block_additional_residual.
// The encoder keeps running on the unmodified features; only the copies pushed
// onto the skip stack (and the middle output feeding the decoder) carry the
// residuals.
func (g *Builder) BuildUNetControlled(r *UNetWeights, ctrl *ControlResiduals, latents, sinusoid, context, tembDirect ggraph.TensorID,
	latentChannels, h, w, seqLenKV int) (ggraph.TensorID, error) {
	return g.BuildUNetConditioned(r, ctrl, latents, sinusoid, context, tembDirect, ggraph.INVALID_TENSOR, latentChannels, h, w, seqLenKV)
}

// BuildUNetConditioned is BuildUNetControlled with the SDXL added conditioning:
// when addCond is a valid tensor and the weights hold an add_embedding MLP, its
// output is added to the time embedding that feeds every residual block.
func (g *Builder) BuildUNetConditioned(r *UNetWeights, ctrl *ControlResiduals, latents, sinusoid, context, tembDirect, addCond ggraph.TensorID,
	latentChannels, h, w, seqLenKV int) (ggraph.TensorID, error) {
	const baseChannels = 320
	temb := tembDirect
	if temb == ggraph.INVALID_TENSOR {
		temb = g.BuildTimeEmbedding(r, sinusoid, baseChannels, baseChannels*4)
	}
	if addCond != ggraph.INVALID_TENSOR {
		if r.AddEmbed1W == nil || r.AddEmbed2W == nil {
			return ggraph.INVALID_TENSOR, fmt.Errorf("BuildUNetConditioned: an added conditioning vector was given but the weights have no add_embedding")
		}
		aug := g.BuildAddEmbedding(r, addCond, r.AddEmbedIn, baseChannels*4)
		temb = g.elementwiseAdd("temb.plus_add", temb, aug, baseChannels*4)
	}

	feat := g.Conv2D("conv_in", latents, r.ConvInW, r.ConvInB,
		latentChannels, baseChannels, h, w, 3, 3, 1, 1, 1, 1)

	feat, skips, currH, currW := g.buildEncoder("", r, feat, temb, context, h, w, seqLenKV)

	if ctrl != nil {
		if len(ctrl.Down) != len(skips) {
			return ggraph.INVALID_TENSOR, fmt.Errorf("BuildUNetControlled: %d ControlNet residuals for %d skip connections",
				len(ctrl.Down), len(skips))
		}
		for i := range skips {
			sk := &skips[i]
			sk.id = g.elementwiseAdd(fmt.Sprintf("ctrl.skip_add%d", i), sk.id, ctrl.Down[i], sk.channels*sk.h*sk.w)
		}
		if r.MidResBlock0.Weights.InNormWeight != nil {
			feat = g.elementwiseAdd("ctrl.mid_add", feat, ctrl.Mid, r.MidResBlock0.OutChannels*currH*currW)
		}
	}

	for i, blk := range r.OutputBlocks {
		name := fmt.Sprintf("out%d", i)
		if blk.HasResBlock {
			if len(skips) == 0 {
				return ggraph.INVALID_TENSOR, fmt.Errorf("BuildUNet: %s: skip stack empty", name)
			}
			pop := skips[len(skips)-1]
			skips = skips[:len(skips)-1]
			if pop.channels != blk.SkipChannels {
				return ggraph.INVALID_TENSOR, fmt.Errorf("BuildUNet: %s: skip channels %d, want %d",
					name, pop.channels, blk.SkipChannels)
			}
			if pop.h != currH || pop.w != currW {
				return ggraph.INVALID_TENSOR, fmt.Errorf("BuildUNet: %s: skip is %dx%d, want %dx%d",
					name, pop.h, pop.w, currH, currW)
			}
			cat := g.ConcatChannels(name+".cat", feat, pop.id,
				blk.InChannels, blk.SkipChannels, currH, currW)
			feat = g.BuildResNet2DBlock(name+".res", &r.OutputResBlocks[i], cat, temb, currH, currW)
			if blk.HasTransformer {
				feat = g.BuildSpatialTransformerBlock(name+".st", &r.OutputSTBlocks[i], feat, context,
					blk.OutChannels, currH, currW, seqLenKV)
			}
		}
		if blk.IsUpsample {
			up := g.upsample2D(name+".up", feat, blk.OutChannels, currH, currW)
			currH, currW = currH*2, currW*2
			feat = g.Conv2D(name+".up_conv", up, r.OutputUpsampleW[i], r.OutputUpsampleB[i],
				blk.OutChannels, blk.OutChannels, currH, currW, 3, 3, 1, 1, 1, 1)
		}
	}

	feat = g.GroupNorm32("out.norm", feat, r.OutNormW, r.OutNormB, baseChannels, h, w)
	feat = g.SiLU("out.act", feat, baseChannels*h*w)
	feat = g.Conv2D("out.conv", feat, r.OutConvW, r.OutConvB,
		baseChannels, latentChannels, h, w, 3, 3, 1, 1, 1, 1)
	return feat, g.Err()
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// --- VAE decoder -------------------------------------------------------------

func (g *Builder) scale(name string, in ggraph.TensorID, n int, factor float32) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.Scale(g.Off(in), g.Off(out), n, factor)
	}
	g.P.Op()
	return out
}

func (g *Builder) clamp(name string, in ggraph.TensorID, n int, lo, hi float32) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.Clamp(g.Off(in), g.Off(out), n, lo, hi)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) biasAddNCHWWeight(name string, in ggraph.TensorID, bias backend.DevicePtr,
	channels, spatial int) ggraph.TensorID {
	out := g.P.Tensor(name, g.batch*channels*spatial)
	g.P.Touch(in)
	bo := g.wOrZeros(name+".bias", bias, channels)
	if g.Emitting() {
		g.KB.BiasAddNCHW(g.Off(in), bo, g.Off(out), g.batch, channels, spatial, false)
	}
	g.P.Op()
	return out
}

// TODO: add comment
func (g *Builder) buildVAEMidAttention(name string, r *VAEWeights,
	in ggraph.TensorID, channels, h, w int) ggraph.TensorID {
	seqLen := h * w
	x := g.GroupNorm32(name+".norm", in, r.MidNormW, r.MidNormB, channels, h, w)
	seq := g.TransposePermute(name+".to_seq", x, []int{1, channels, h, w}, []int{0, 2, 3, 1})

	attn := g.BuildAttention(name+".attn", AttnWeights{
		QueryWeight: r.MidQW, QueryBias: r.MidQB,
		KeyWeight: r.MidKW, KeyBias: r.MidKB,
		ValueWeight: r.MidVW, ValueBias: r.MidVB,
		OutWeight: r.MidOutW, OutBias: r.MidOutB,
	}, seq, seq, seqLen, seqLen, channels, channels, 1, channels)

	back := g.TransposePermute(name+".to_map", attn, []int{1, h, w, channels}, []int{0, 3, 1, 2})
	return g.elementwiseAdd(name+".residual", in, back, channels*seqLen)
}

// VAEUpStage mirrors the stage table in DecodeLatentsDev.
type VAEUpStage struct {
	InC, OutC int
	HasUp     bool
}

// BuildVAEDecoder is the graph form of VAEDecoder2D.DecodeLatentsDev.
//
//	scale(1/scaleFactor) -> post_quant_conv -> conv_in
//	mid: ResBlock -> self-attention -> ResBlock
//	4 up stages: up to three ResBlocks, then optional nearest-x2 + 3x3 conv
//	norm_out -> SiLU -> conv_out -> *0.5 -> +0.5 -> clamp[0,1]
//
// The ResNet blocks take no time embedding here (the VAE has none), which
// BuildResNet2DBlock already handles via ggraph.INVALID_TENSOR.
// VAEStopAfter truncates the decoder graph for bisecting a divergence against
// the eager decoder. "" builds the whole thing.
type VAEStopAfter string

func (g *Builder) BuildVAEDecoder(r *VAEWeights, latents ggraph.TensorID,
	latentChannels, latentH, latentW int, invScaleFactor float32,
	stages []VAEUpStage, bias05 backend.DevicePtr) (ggraph.TensorID, error) {
	return g.BuildVAEDecoderUpTo(r, latents, latentChannels, latentH, latentW,
		invScaleFactor, stages, bias05, VAE_STOP_NONE)
}

func (g *Builder) BuildVAEDecoderUpTo(r *VAEWeights, latents ggraph.TensorID,
	latentChannels, latentH, latentW int, invScaleFactor float32,
	stages []VAEUpStage, bias05 backend.DevicePtr, stop VAEStopAfter) (ggraph.TensorID, error) {
	n := latentChannels * latentH * latentW
	x := g.scale("vae.rescale", latents, n, invScaleFactor)
	if r.LatentShift != nil {
		x = g.biasAddNCHWWeight("vae.shift_factor", x, r.LatentShift, latentChannels, latentH*latentW)
	}
	if r.PostQuantConvW != nil {
		x = g.Conv2D("vae.post_quant", x, r.PostQuantConvW, r.PostQuantConvB,
			latentChannels, latentChannels, latentH, latentW, 1, 1, 1, 1, 0, 0)
	}
	x = g.Conv2D("vae.conv_in", x, r.ConvInW, r.ConvInB,
		latentChannels, 512, latentH, latentW, 3, 3, 1, 1, 1, 1)

	currH, currW := latentH, latentW
	if stop == VAE_STOP_CONV_IN {
		return x, g.Err()
	}
	x = g.BuildResNet2DBlock("vae.mid.res1", &r.MidResBlock1, x, ggraph.INVALID_TENSOR, currH, currW)
	if stop == VAE_STOP_MID_RES_1 {
		return x, g.Err()
	}
	x = g.buildVAEMidAttention("vae.mid.attn", r, x, 512, currH, currW)
	if stop == VAE_STOP_MID_ATTN {
		return x, g.Err()
	}
	x = g.BuildResNet2DBlock("vae.mid.res2", &r.MidResBlock2, x, ggraph.INVALID_TENSOR, currH, currW)
	if stop == VAE_STOP_MID {
		return x, g.Err()
	}

	for i, st := range stages {
		tag := fmt.Sprintf("vae.up%d", i)
		if i < len(r.UpResBlock0) && r.UpResBlock0[i].Weights.InConvWeight != nil {
			x = g.BuildResNet2DBlock(tag+".res0", &r.UpResBlock0[i], x, ggraph.INVALID_TENSOR, currH, currW)
		}
		if i < len(r.UpResBlock1) && r.UpResBlock1[i].Weights.InConvWeight != nil {
			x = g.BuildResNet2DBlock(tag+".res1", &r.UpResBlock1[i], x, ggraph.INVALID_TENSOR, currH, currW)
		}
		if i < len(r.UpResBlock2) && r.UpResBlock2[i].Weights.InConvWeight != nil {
			x = g.BuildResNet2DBlock(tag+".res2", &r.UpResBlock2[i], x, ggraph.INVALID_TENSOR, currH, currW)
		}
		if st.HasUp {
			x = g.upsample2D(tag+".up", x, st.OutC, currH, currW)
			currH, currW = currH*2, currW*2
			if i < len(r.UpConvW) && r.UpConvW[i] != nil {
				x = g.Conv2D(tag+".up_conv", x, r.UpConvW[i], r.UpConvB[i],
					st.OutC, st.OutC, currH, currW, 3, 3, 1, 1, 1, 1)
			}
		}
		if stop == VAEStopAfter(tag) {
			return x, g.Err()
		}
	}

	x = g.GroupNorm32("vae.norm_out", x, r.NormOutW, r.NormOutB, 128, currH, currW)
	x = g.SiLU("vae.act_out", x, 128*currH*currW)
	x = g.Conv2D("vae.conv_out", x, r.ConvOutW, r.ConvOutB,
		128, 3, currH, currW, 3, 3, 1, 1, 1, 1)
	if stop == VAE_STOP_CONV_OUT {
		return x, g.Err()
	}

	rgbN := 3 * currH * currW
	x = g.scale("vae.to_unit", x, rgbN, 0.5)
	if bias05 != nil {
		x = g.biasAddNCHWWeight("vae.shift", x, bias05, 3, currH*currW)
	}
	x = g.clamp("vae.clamp", x, rgbN, 0.0, 1.0)
	return x, g.Err()
}

// --- CLIP text encoder -------------------------------------------------------

func (g *Builder) quickGELU(name string, in ggraph.TensorID, n int) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.QuickGELUPlain(g.Off(in), g.Off(out), n)
	}
	g.P.Op()
	return out
}

// CLIPSpec describes a CLIP text transformer for BuildCLIPTextEncoderSpec.
type CLIPSpec struct {
	SeqLen, EmbDim, MLPHidden, Heads, Layers int
	// QuickGELU selects x*sigmoid(1.702x) (OpenAI CLIP ViT-L); false selects the
	// exact erf GELU (OpenCLIP bigG, hidden_act "gelu").
	QuickGELU bool
	// ProjDim > 0 applies Weights.ProjW (text_projection, no bias) to the
	// final-norm output of every position. A nil ProjW reads as zeros like every
	// other absent weight; checkpoint loaders validate that it exists.
	ProjDim int
	// Penultimate keeps the output of the layer before the last one, without the
	// final norm: the hidden state SDXL feeds to the U-Net cross-attention
	// (diffusers hidden_states[-2]).
	Penultimate bool
}

// CLIPOutputs are the tensors BuildCLIPTextEncoderSpec produces. Penultimate and
// Pooled are pinned copies (INVALID_TENSOR when not requested); Final is the
// final-norm output and is only valid until the next op when a projection follows.
type CLIPOutputs struct {
	Final, Penultimate, Pooled ggraph.TensorID
}

func (g *Builder) gelu(name string, in ggraph.TensorID, n int) ggraph.TensorID {
	out := g.P.Tensor(name, n)
	g.P.Touch(in)
	if g.Emitting() {
		g.KB.GELU(g.Off(in), g.Off(out), n)
	}
	g.P.Op()
	return out
}

// BuildCLIPTextEncoder is the SD 1.5 text encoder: quick-GELU CLIP, final-norm output.
func (g *Builder) BuildCLIPTextEncoder(r *CLIPWeights, embeddings ggraph.TensorID,
	seqLen, embDim, mlpHiddenDim, numHeads, numLayers int) (ggraph.TensorID, error) {
	o, err := g.BuildCLIPTextEncoderSpec(r, embeddings, CLIPSpec{
		SeqLen: seqLen, EmbDim: embDim, MLPHidden: mlpHiddenDim, Heads: numHeads, Layers: numLayers, QuickGELU: true,
	})
	if o == nil {
		return ggraph.INVALID_TENSOR, err
	}
	return o.Final, err
}

// BuildCLIPTextEncoderSpec emits a CLIP text transformer: pre-norm layers with
// causal self-attention and an MLP, then the final layer norm, optionally the
// text projection, and optionally a pinned copy of the penultimate hidden state.
func (g *Builder) BuildCLIPTextEncoderSpec(r *CLIPWeights, embeddings ggraph.TensorID, s CLIPSpec) (*CLIPOutputs, error) {
	seqLen, embDim, mlpHiddenDim := s.SeqLen, s.EmbDim, s.MLPHidden
	headDim := embDim / s.Heads
	n := seqLen * embDim
	x := embeddings
	out := &CLIPOutputs{Penultimate: ggraph.INVALID_TENSOR, Pooled: ggraph.INVALID_TENSOR}

	for l := 0; l < s.Layers; l++ {
		if l >= len(r.LN1W) || l >= len(r.QW) {
			break
		}
		tag := fmt.Sprintf("clip.l%d", l)
		norm1 := g.layerNorm(tag+".ln1", x, r.LN1W[l], r.LN1B[l], seqLen, embDim)
		attn := g.BuildAttentionMasked(tag+".attn", AttnWeights{
			QueryWeight: r.QW[l], QueryBias: idx(r.QB, l),
			KeyWeight: r.KW[l], KeyBias: idx(r.KB, l),
			ValueWeight: r.VW[l], ValueBias: idx(r.VB, l),
			OutWeight: r.OutW[l], OutBias: idx(r.OutB, l),
		}, norm1, norm1, seqLen, seqLen, embDim, embDim, s.Heads, headDim, true)
		x = g.elementwiseAdd(tag+".res1", x, attn, n)

		norm2 := g.layerNorm(tag+".ln2", x, r.LN2W[l], r.LN2B[l], seqLen, embDim)
		h1 := g.Matmul(tag+".fc1", norm2, r.MLP1W[l], seqLen, embDim, mlpHiddenDim)
		if b := idx(r.MLP1B, l); b != nil {
			h1 = g.AddBias(tag+".fc1_bias", h1, b, seqLen, mlpHiddenDim)
		}
		if s.QuickGELU {
			h1 = g.quickGELU(tag+".gelu", h1, seqLen*mlpHiddenDim)
		} else {
			h1 = g.gelu(tag+".gelu", h1, seqLen*mlpHiddenDim)
		}
		h2 := g.Matmul(tag+".fc2", h1, r.MLP2W[l], seqLen, mlpHiddenDim, embDim)
		if b := idx(r.MLP2B, l); b != nil {
			h2 = g.AddBias(tag+".fc2_bias", h2, b, seqLen, embDim)
		}
		x = g.elementwiseAdd(tag+".res2", x, h2, n)

		if s.Penultimate && l == s.Layers-2 {
			out.Penultimate = g.P.Pinned("clip.penultimate", n)
			g.CopyInto("clip.penultimate", x, out.Penultimate, n)
		}
	}
	if s.Penultimate && s.Layers < 2 {
		return nil, fmt.Errorf("BuildCLIPTextEncoderSpec: the penultimate hidden state needs at least 2 layers, have %d", s.Layers)
	}

	x = g.layerNorm("clip.final_ln", x, r.FinalNormW, r.FinalNormB, seqLen, embDim)
	out.Final = x
	if s.ProjDim > 0 {
		proj := g.Matmul("clip.proj", x, r.ProjW, seqLen, embDim, s.ProjDim)
		out.Pooled = g.P.Pinned("clip.pooled", seqLen*s.ProjDim)
		g.CopyInto("clip.pooled", proj, out.Pooled, seqLen*s.ProjDim)
	}
	return out, g.Err()
}

// TODO: add comment
func idx(s []backend.DevicePtr, i int) backend.DevicePtr {
	if i < len(s) {
		return s[i]
	}
	return nil
}

// TODO: add comment
func BuildProgram(g *ggraph.Graph, body func(*Builder) error) (*gprogram.KernelProgram, error) {
	bg := &Builder{P: g.Plan, W: g.Weights, batch: 1}
	if err := body(bg); err != nil {
		return nil, err
	}
	if err := bg.Err(); err != nil {
		return nil, fmt.Errorf("graph measure: %w", err)
	}
	if err := g.Plan.Plan(); err != nil {
		return nil, fmt.Errorf("graph plan: %w", err)
	}
	kb := gprogram.NewProgramBuilder()
	bg.KB = kb
	g.Plan.BeginEmit()
	if err := body(bg); err != nil {
		return nil, err
	}
	if err := bg.Err(); err != nil {
		return nil, fmt.Errorf("graph emit: %w", err)
	}
	return kb.Build()
}

// TODO: add comment
func (g *Builder) BuildCFG(cond, uncond, out ggraph.TensorID, numElements int, scale, rescaleFactor float32) {
	g.P.Touch(cond)
	g.P.Touch(uncond)
	if g.Emitting() {
		g.KB.CFGGuidance(g.Off(cond), g.Off(uncond), g.Off(out), numElements, scale)
	}
	g.P.Op()
	if rescaleFactor <= 0 {
		return
	}
	g.P.Touch(cond)
	if g.Emitting() {
		g.KB.CFGRescale(g.Off(cond), g.Off(out), numElements, rescaleFactor)
	}
	g.P.Op()
}

// TODO: add comment
func (g *Builder) BuildConcatDualEmb(a, b, out ggraph.TensorID, contextLen, dim1, dim2 int) {
	g.P.Touch(a)
	g.P.Touch(b)
	if g.Emitting() {
		g.KB.ConcatDualEmb(g.Off(a), g.Off(b), g.Off(out), contextLen, dim1, dim2)
	}
	g.P.Op()
}
