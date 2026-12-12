package graphs

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// permOf decodes the permutation of a TransposePermute op.
func permOf(op gprogram.VMMicroOp) [4]int {
	var p [4]int
	for i := range p {
		p[i] = int(op.Flags>>(uint(i)*2)) & 3
	}
	return p
}

// shapeOf decodes the (left-padded) shape of a TransposePermute op.
func shapeOf(op gprogram.VMMicroOp) [4]int {
	return [4]int{int(op.DimM), int(op.DimN), int(op.DimK), int(op.Pad[0])}
}

// newFluxTestConsts declares the pinned constant tensors of a transformer build.
func newFluxTestConsts(bg *Builder, s FluxSpec, imgN, txtN int) *fluxConsts {
	n := imgN + txtN
	return &fluxConsts{
		s: s, imgN: imgN, txtN: txtN,
		cos:   bg.P.Pinned("cos", s.Heads*n*(s.HeadDim/2)),
		sin:   bg.P.Pinned("sin", s.Heads*n*(s.HeadDim/2)),
		zeros: bg.P.Pinned("zeros", FluxZerosFloats(s, imgN, txtN)),
		ones:  bg.P.Pinned("ones", FluxOnesFloats(s, imgN, txtN)),
	}
}

func TestFluxSpec_Dim(t *testing.T) {
	assert.Equal(t, 3072, FluxSpec{Heads: 24, HeadDim: 128}.Dim())
	assert.Equal(t, 32, fakeFluxSpec().Dim())
}

func TestFluxSpec_Validate(t *testing.T) {
	assert.NoError(t, fakeFluxSpec().Validate())

	for _, tc := range []struct {
		name   string
		mutate func(*FluxSpec)
		want   string
	}{
		{"no heads", func(s *FluxSpec) { s.Heads = 0 }, "heads"},
		{"an odd head width cannot be rotated in pairs", func(s *FluxSpec) { s.HeadDim = 15 }, "even"},
		{"no mlp", func(s *FluxSpec) { s.MLPHidden = 0 }, "invalid widths"},
		{"no latent channels", func(s *FluxSpec) { s.InChannels = 0 }, "invalid widths"},
		{"an odd time embedding", func(s *FluxSpec) { s.TimeDim = 15 }, "invalid widths"},
		{"no pooled vector", func(s *FluxSpec) { s.PooledDim = 0 }, "invalid widths"},
		{"no epsilon", func(s *FluxSpec) { s.NormEps = 0 }, "epsilon"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := fakeFluxSpec()
			tc.mutate(&s)
			assert.ErrorContains(t, s.Validate(), tc.want)
		})
	}
}

func TestFluxOnesFloats(t *testing.T) {
	s := fakeFluxSpec()
	assert.Equal(t, (4+3)*s.MLPHidden, FluxOnesFloats(s, 4, 3), "one MLP-wide row for every token")
}

func TestFluxZerosFloats(t *testing.T) {
	s := fakeFluxSpec()
	assert.Equal(t, (4+3)*s.Dim(), FluxZerosFloats(s, 4, 3), "one model-wide row for every token")
}

func TestBuilder_ApplyRope(t *testing.T) {
	const heads, n, hd = 2, 5, 8
	const half, rows = hd / 2, heads * n
	prog, g, ids := runBuild(t, func(bg *Builder) [4]ggraph.TensorID {
		x := bg.P.Pinned("x", n*heads*hd)
		cos, sin := bg.P.Pinned("cos", rows*half), bg.P.Pinned("sin", rows*half)
		return [4]ggraph.TensorID{x, cos, sin, bg.ApplyRope("rope", x, cos, sin, heads, n, hd)}
	})
	ops := prog.Ops()
	assert.Equal(t, []gprogram.VMOpCode{
		gprogram.OP_TRANSPOSE_PERMUTE, gprogram.OP_SLICE, gprogram.OP_SLICE,
		gprogram.OP_ELEMENTWISE_MUL, gprogram.OP_ELEMENTWISE_MUL, gprogram.OP_ADD_RESIDUAL,
		gprogram.OP_ELEMENTWISE_MUL, gprogram.OP_ELEMENTWISE_MUL, gprogram.OP_ADD_RESIDUAL,
		gprogram.OP_TRANSPOSE_PERMUTE,
	}, opCodes(ops))

	split := ops[0]
	assert.Equal(t, [4]int{n, heads, half, 2}, shapeOf(split), "x as [token, head, pair, (even, odd)]")
	assert.Equal(t, [4]int{1, 0, 3, 2}, permOf(split), "to [head, token, (even, odd), pair]")
	assert.Equal(t, g.P.Offset(ids[0]), split.InAOffset)

	even, odd := ops[1], ops[2]
	assert.Equal(t, [4]int32{rows, hd, 0, half}, [4]int32{even.DimM, even.DimN, even.DimK, int32(even.Pad[0])}, "the even outputs of every (head, token) row")
	assert.Equal(t, [4]int32{rows, hd, half, half}, [4]int32{odd.DimM, odd.DimN, odd.DimK, int32(odd.Pad[0])}, "then the odd outputs")

	// even' = even*cos - odd*sin ; odd' = odd*cos + even*sin
	assert.Equal(t, even.OutOffset, ops[3].InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), ops[3].InBOffset, "even * cos")
	assert.Equal(t, odd.OutOffset, ops[4].InAOffset)
	assert.Equal(t, g.P.Offset(ids[2]), ops[4].InBOffset, "odd * sin")
	assert.Equal(t, float32(-1), ops[5].ScalarParam1, "the first output subtracts")
	assert.Equal(t, odd.OutOffset, ops[6].InAOffset)
	assert.Equal(t, g.P.Offset(ids[1]), ops[6].InBOffset, "odd * cos")
	assert.Equal(t, even.OutOffset, ops[7].InAOffset)
	assert.Equal(t, g.P.Offset(ids[2]), ops[7].InBOffset, "even * sin")
	assert.Equal(t, float32(1), ops[8].ScalarParam1, "the second output adds")
	assert.Equal(t, ops[5].OutOffset+uint64(rows*half), ops[8].OutOffset, "the two halves are adjacent: [even' | odd']")

	out := ops[9]
	assert.Equal(t, [4]int{1, 2, rows, half}, shapeOf(out))
	assert.Equal(t, [4]int{0, 2, 1, 3}, permOf(out), "[2, rows, pair] -> [rows, 2, pair]: the permutation (1,0,2) of the three right-most dimensions")
	assert.Equal(t, g.P.Offset(ids[3]), out.OutOffset)
	assert.Equal(t, ops[5].OutOffset, out.InAOffset)
}

func TestBuilder_attendJoint(t *testing.T) {
	s := fakeFluxSpec()
	const n = 7
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		q, k, v := bg.P.Pinned("q", n*s.Dim()), bg.P.Pinned("k", n*s.Dim()), bg.P.Pinned("v", n*s.Dim())
		cos, sin := bg.P.Pinned("cos", s.Heads*n*s.HeadDim/2), bg.P.Pinned("sin", s.Heads*n*s.HeadDim/2)
		return bg.attendJoint("j", s, q, k, v, cos, sin, n)
	})
	ops := prog.Ops()
	assert.Equal(t, 2*10+1+3*s.Heads, len(ops), "rope for queries and keys, the value transpose, and one chunk of attention per head")
	assert.Equal(t, s.Heads, countOp(ops, gprogram.OP_SOFTMAX_ROWS))
	for _, op := range ops {
		if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
			assert.InDelta(t, 1/math.Sqrt(float64(s.HeadDim)), float64(op.ScalarParam1), 1e-6, "scaled dot-product attention")
			assert.Zero(t, op.Flags&gprogram.SOFTMAX_CAUSAL_BIT, "joint attention is bidirectional")
		}
	}
	vT := ops[20]
	assert.Equal(t, gprogram.OP_TRANSPOSE_PERMUTE, gprogram.VMOpCode(vT.OpCode))
	assert.Equal(t, [4]int{1, n, s.Heads, s.HeadDim}, shapeOf(vT))
	assert.Equal(t, [4]int{0, 2, 3, 1}, permOf(vT), "values are transposed to [head, feature, token] for the value GEMM")
}

func TestBuilder_modChunk(t *testing.T) {
	const dim = 16
	g := NewBuilder()
	mod := g.P.Pinned("mod", 6*dim)
	var chunks []ggraph.TensorID
	for i := 0; i < 6; i++ {
		chunks = append(chunks, g.modChunk("m", mod, dim, i))
	}
	require.NoError(t, g.P.Plan())
	for i, c := range chunks {
		assert.Equal(t, g.P.Offset(mod)+uint64(i*dim), g.P.Offset(c), "chunk %d starts at %d x dim", i, i)
	}
}

func TestBuilder_BuildFluxDoubleBlock(t *testing.T) {
	s := fakeFluxSpec()
	const imgN, txtN = 4, 3
	n := imgN + txtN
	dim := s.Dim()

	t.Run("one block emits both streams around one joint attention", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 0, gprogram.QUANT_Q_4_0).Double[0]
		prog, g, ids := runBuild(t, func(bg *Builder) [5]ggraph.TensorID {
			c := newFluxTestConsts(bg, s, imgN, txtN)
			img, txt, svec := bg.P.Pinned("img", imgN*dim), bg.P.Pinned("txt", txtN*dim), bg.P.Pinned("svec", dim)
			oi, ot := bg.BuildFluxDoubleBlock("db", c, &w, img, txt, svec)
			return [5]ggraph.TensorID{img, txt, svec, oi, ot}
		})
		ops := prog.Ops()
		assert.Equal(t, 4, countOp(ops, gprogram.OP_GROUP_NORM), "two adaptive norms per stream")
		assert.Equal(t, 4, countOp(ops, gprogram.OP_RMS_NORM), "query and key norm per stream")
		assert.Equal(t, 2, countOp(ops, gprogram.OP_GE_GLU), "one tanh GELU per stream")
		assert.Equal(t, 4, countOp(ops, gprogram.OP_BIAS_ADD_NCHW), "two gate broadcasts per stream")
		assert.Equal(t, 2*5+2*s.Heads, countOp(ops, gprogram.OP_DENSE_GEMM), "five matmuls per stream plus score and value matmuls per head")
		assert.Equal(t, 2*3+2*2, countOp(ops, gprogram.OP_SLICE), "q/k/v per stream plus the even/odd split of the rotary embedding")
		assert.Equal(t, s.Heads, countOp(ops, gprogram.OP_SOFTMAX_ROWS), "one joint attention over all tokens")
		assert.NotEqual(t, g.P.Offset(ids[3]), g.P.Offset(ids[0]), "the image stream is a new tensor")
		assert.NotEqual(t, g.P.Offset(ids[4]), g.P.Offset(ids[1]), "the text stream is a new tensor")
		assert.NotEqual(t, g.P.Offset(ids[3]), g.P.Offset(ids[4]))
		assert.Equal(t, g.P.Offset(ids[3]), ops[len(ops)-1].OutOffset, "the image stream is finished last")
		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SOFTMAX_ROWS {
				assert.Equal(t, int32(n), op.DimN, "every query attends to the text and image tokens")
			}
		}
	})

	t.Run("a missing weight fails the build", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 0, gprogram.QUANT_Q_4_0).Double[0]
		w.Img.QKV = Linear{}
		g := NewBuilder()
		c := newFluxTestConsts(g, s, imgN, txtN)
		g.BuildFluxDoubleBlock("db", c, &w, g.P.Pinned("img", imgN*dim), g.P.Pinned("txt", txtN*dim), g.P.Pinned("svec", dim))
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "db.img.qkv.w: weight is missing")
	})

	t.Run("a weight of the wrong quant type is rejected", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 0, gprogram.QUANT_Q_4_0).Double[0]
		w.Txt.MLP0.W.Quant = gprogram.QUANT_Q_8_0
		g := NewBuilder()
		c := newFluxTestConsts(g, s, imgN, txtN)
		g.BuildFluxDoubleBlock("db", c, &w, g.P.Pinned("img", imgN*dim), g.P.Pinned("txt", txtN*dim), g.P.Pinned("svec", dim))
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "db.txt.mlp0")
	})
}

func TestBuilder_BuildFluxSingleBlock(t *testing.T) {
	s := fakeFluxSpec()
	const imgN, txtN = 4, 3
	n := imgN + txtN
	dim := s.Dim()

	t.Run("attention and MLP run in parallel and join in linear2", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 0, 1, gprogram.QUANT_Q_4_0).Single[0]
		prog, g, ids := runBuild(t, func(bg *Builder) [3]ggraph.TensorID {
			c := newFluxTestConsts(bg, s, imgN, txtN)
			x, svec := bg.P.Pinned("x", n*dim), bg.P.Pinned("svec", dim)
			return [3]ggraph.TensorID{x, svec, bg.BuildFluxSingleBlock("sb", c, &w, x, svec)}
		})
		ops := prog.Ops()
		assert.Equal(t, 1, countOp(ops, gprogram.OP_GROUP_NORM))
		assert.Equal(t, 2, countOp(ops, gprogram.OP_RMS_NORM))
		assert.Equal(t, 1, countOp(ops, gprogram.OP_GE_GLU))
		assert.Equal(t, 3+2*s.Heads, countOp(ops, gprogram.OP_DENSE_GEMM), "modulation, linear1, linear2 plus score and value matmuls per head")
		assert.Equal(t, 4+2*2, countOp(ops, gprogram.OP_SLICE), "q, k, v and the mlp input of linear1, plus the rotary split")

		// linear2 reads the row-major [attention | mlp] concatenation
		var lin2 gprogram.VMMicroOp
		for _, op := range ops {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_DENSE_GEMM && op.DimM == int32(dim+s.MLPHidden) {
				lin2 = op
			}
		}
		require.NotZero(t, lin2.DimN, "found the linear2 matmul")
		assert.Equal(t, int32(dim), lin2.DimN)
		assert.Equal(t, int32(n), lin2.DimK)
		cat := ops[lastIndexOfOp(ops, gprogram.OP_TRANSPOSE_PERMUTE)]
		assert.Equal(t, [4]int{1, 1, dim + s.MLPHidden, n}, shapeOf(cat), "feature-major [dim+mlp, tokens] to row-major")
		assert.Equal(t, cat.OutOffset, lin2.InAOffset)
		assert.Equal(t, g.P.Offset(ids[2]), ops[len(ops)-1].OutOffset, "the gated residual is the block output")
		assert.NotEqual(t, g.P.Offset(ids[0]), g.P.Offset(ids[2]))
	})

	t.Run("a missing weight fails the build", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 0, 1, gprogram.QUANT_Q_4_0).Single[0]
		w.QNorm = nil
		g := NewBuilder()
		c := newFluxTestConsts(g, s, imgN, txtN)
		g.BuildFluxSingleBlock("sb", c, &w, g.P.Pinned("x", n*dim), g.P.Pinned("svec", dim))
		require.Error(t, g.Err())
		assert.Contains(t, g.Err().Error(), "sb.qnorm.scale: weight is missing")
	})
}

func TestBuilder_embedMLP(t *testing.T) {
	const k, dim = 16, 32
	l0 := fakeLinear(t, gprogram.QUANT_FP_32, k, dim, true)
	l1 := fakeLinear(t, gprogram.QUANT_FP_32, dim, dim, true)
	prog, _, _ := runBuild(t, func(bg *Builder) ggraph.TensorID {
		return bg.embedMLP("emb", bg.P.Pinned("in", k), l0, l1, k, dim)
	})
	assert.Equal(t, []gprogram.VMOpCode{
		gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS, gprogram.OP_SI_LU, gprogram.OP_DENSE_GEMM, gprogram.OP_ADD_BIAS,
	}, opCodes(prog.Ops()), "Linear, SiLU, Linear")
}

func TestBuilder_BuildFluxTransformer(t *testing.T) {
	s := fakeFluxSpec()
	const gridH, gridW, txtN = 2, 3, 3
	const imgN = gridH * gridW

	t.Run("a step is the conditioning, the blocks, the final layer, the Euler update and the unpack", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 1, gprogram.QUANT_Q_4_0)
		prog, g, h := runBuild(t, func(bg *Builder) *FluxHandles {
			hh, err := bg.BuildFluxTransformer(w, s, gridH, gridW, txtN)
			require.NoError(t, err)
			return hh
		})
		ops := prog.Ops()
		require.NotEmpty(t, ops)
		assert.Equal(t, g.P.Offset(h.TSin), ops[0].InAOffset, "the first op embeds the timestep")
		assert.Equal(t, 3, countOp(ops, gprogram.OP_GE_GLU), "two streams of the double block and the single block each apply a tanh GELU")

		n := len(ops)
		unpackA, unpackB := ops[n-2], ops[n-1]
		latC := s.InChannels / 4
		assert.Equal(t, [4]int{gridH, gridW, latC * 2, 2}, shapeOf(unpackA), "tokens [h, w, c x ph, pw]")
		assert.Equal(t, [4]int{0, 2, 1, 3}, permOf(unpackA))
		assert.Equal(t, g.P.Offset(h.Latents), unpackA.InAOffset)
		assert.Equal(t, [4]int{gridH, latC, 2, gridW * 2}, shapeOf(unpackB), "[h, c, ph, w x pw]")
		assert.Equal(t, [4]int{1, 0, 2, 3}, permOf(unpackB), "to [c, h, ph, w x pw]")
		assert.Equal(t, g.P.Offset(h.Image), unpackB.OutOffset)

		euler := ops[n-3]
		assert.Equal(t, gprogram.OP_ADD_RESIDUAL, gprogram.VMOpCode(euler.OpCode))
		assert.Equal(t, g.P.Offset(h.Latents), euler.InAOffset)
		assert.Equal(t, g.P.Offset(h.Latents), euler.OutOffset, "the latents are updated in place")
		assert.Equal(t, float32(1), euler.ScalarParam1)
		scaled := ops[n-4]
		assert.Equal(t, gprogram.OP_ELEMENTWISE_MUL, gprogram.VMOpCode(scaled.OpCode))
		assert.Equal(t, g.P.Offset(h.DTile), scaled.InBOffset, "velocity times the step size")
		assert.Equal(t, scaled.OutOffset, euler.InBOffset)

		assert.NotEqual(t, g.P.Offset(h.Velocity), g.P.Offset(h.Latents))
		for _, id := range []ggraph.TensorID{h.Latents, h.Txt, h.Pooled, h.TSin, h.DTile, h.Cos, h.Sin, h.Zeros, h.Ones, h.Velocity, h.Image} {
			assert.NotEqual(t, ggraph.INVALID_TENSOR, id)
		}
	})

	t.Run("the pinned tensors have the sizes the caller stages", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 0, gprogram.QUANT_Q_4_0)
		g := NewBuilder()
		h, err := g.BuildFluxTransformer(w, s, gridH, gridW, txtN)
		require.NoError(t, err)
		require.NoError(t, g.P.Plan())
		n := imgN + txtN
		assert.NotEqual(t, h.Cos, h.Sin)
		assert.Greater(t, g.P.TotalFloats(), FluxOnesFloats(s, imgN, txtN)+FluxZerosFloats(s, imgN, txtN)+2*s.Heads*n*s.HeadDim/2, "the pool holds the pinned constants and the activations")
	})

	t.Run("invalid inputs are rejected before anything is emitted", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 1, gprogram.QUANT_Q_4_0)
		bad := s
		bad.NormEps = 0
		_, err := NewBuilder().BuildFluxTransformer(w, bad, gridH, gridW, txtN)
		assert.ErrorContains(t, err, "epsilon")
		_, err = NewBuilder().BuildFluxTransformer(w, s, 0, gridW, txtN)
		assert.ErrorContains(t, err, "image tokens")
		_, err = NewBuilder().BuildFluxTransformer(w, s, gridH, gridW, 0)
		assert.ErrorContains(t, err, "text tokens")
		odd := s
		odd.InChannels = 10
		_, err = NewBuilder().BuildFluxTransformer(w, odd, gridH, gridW, txtN)
		assert.ErrorContains(t, err, "4 x the latent channels")
		_, err = NewBuilder().BuildFluxTransformer(&FluxWeights{}, s, gridH, gridW, txtN)
		assert.ErrorContains(t, err, "no transformer blocks")
		_, err = NewBuilder().BuildFluxTransformer(nil, s, gridH, gridW, txtN)
		assert.ErrorContains(t, err, "no transformer blocks")
	})

	t.Run("a missing weight is reported by name", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 1, gprogram.QUANT_Q_4_0)
		w.Single[0].Linear1 = Linear{}
		g := NewBuilder()
		_, err := g.BuildFluxTransformer(w, s, gridH, gridW, txtN)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "flux.single0.linear1.w: weight is missing")
	})

	t.Run("the conditioning MLPs add up into the modulation vector", func(t *testing.T) {
		w := fakeFluxWeights(t, s, 1, 0, gprogram.QUANT_Q_4_0)
		prog, _, _ := runBuild(t, func(bg *Builder) *FluxHandles {
			hh, err := bg.BuildFluxTransformer(w, s, gridH, gridW, txtN)
			require.NoError(t, err)
			return hh
		})
		ops := prog.Ops()
		silu := 0
		for _, op := range ops[:12] {
			if gprogram.VMOpCode(op.OpCode) == gprogram.OP_SI_LU {
				silu++
			}
		}
		assert.Equal(t, 3, silu, "the time MLP, the vector MLP and the shared SiLU of the modulation input")
	})
}
