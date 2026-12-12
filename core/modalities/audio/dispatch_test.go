package audio

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/model"
)

func Test_getMathEngine(t *testing.T) {
	t.Run("nil without a weight provider or driver", func(t *testing.T) {
		assert.Nil(t, getMathEngine(core.GPUContext{}))
	})

	t.Run("resolved from a model loader", func(t *testing.T) {
		ctx := newNemotronTestCtx(t)
		assert.NotNil(t, getMathEngine(ctx))
	})
}

func TestCalculateAttentionScale(t *testing.T) {
	t.Run("zero head dim gives 1", func(t *testing.T) {
		assert.Equal(t, float32(1.0), CalculateAttentionScale(0))
	})

	t.Run("inverse square root of the head dim", func(t *testing.T) {
		assert.Equal(t, float32(0.125), CalculateAttentionScale(64))
		assert.InDelta(t, 1/math.Sqrt(128), float64(CalculateAttentionScale(128)), 1e-6)
	})
}

func TestRealignDepthwiseWeights1D(t *testing.T) {
	t.Run("matching length returns an equal copy", func(t *testing.T) {
		weights := []float32{1, 2, 3, 4}
		got := RealignDepthwiseWeights1D(weights, 2, 2)
		assert.Equal(t, weights, got)
		got[0] = 99
		assert.Equal(t, float32(1), weights[0], "result must not alias the input")
	})

	t.Run("mismatching length is returned untouched", func(t *testing.T) {
		weights := []float32{1, 2, 3}
		assert.Equal(t, weights, RealignDepthwiseWeights1D(weights, 2, 2))
	})

	t.Run("nil input", func(t *testing.T) {
		assert.Empty(t, RealignDepthwiseWeights1D(nil, 2, 2))
	})
}

func TestComputeRelPositionalEmbeddings(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	t.Run("nil projection returns the raw sinusoid table", func(t *testing.T) {
		const seqLen, dim = 3, 4
		out, err := ComputeRelPositionalEmbeddings(ctx, nil, seqLen, dim)
		require.NoError(t, err)
		got := readTensor(t, drv, out, (2*seqLen-1)*dim)
		for p := 0; p < 2*seqLen-1; p++ {
			posID := float64(seqLen - 1 - p)
			for i := 0; i < dim/2; i++ {
				freq := posID / math.Pow(10000, float64(2*i)/dim)
				assert.InDelta(t, math.Sin(freq), float64(got[p*dim+2*i]), 1e-5)
				assert.InDelta(t, math.Cos(freq), float64(got[p*dim+2*i+1]), 1e-5)
			}
		}
	})

	t.Run("centre row is position zero", func(t *testing.T) {
		out, err := ComputeRelPositionalEmbeddings(ctx, nil, 4, 4)
		require.NoError(t, err)
		got := readTensor(t, drv, out, 7*4)
		assert.Equal(t, []float32{0, 1, 0, 1}, got[3*4:4*4])
	})

	t.Run("identity projection leaves the table unchanged", func(t *testing.T) {
		const seqLen, dim = 2, 4
		ident := make([]float32, dim*dim)
		for i := 0; i < dim; i++ {
			ident[i*dim+i] = 1
		}
		raw, err := ComputeRelPositionalEmbeddings(ctx, nil, seqLen, dim)
		require.NoError(t, err)
		want := readTensor(t, drv, raw, (2*seqLen-1)*dim)
		proj, err := ComputeRelPositionalEmbeddings(ctx, uploadFloats(t, drv, ident), seqLen, dim)
		require.NoError(t, err)
		assertAllClose(t, want, readTensor(t, drv, proj, (2*seqLen-1)*dim), 1e-5)
	})
}

func TestFastConformerBlock(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver

	allWeights := func(size int) model.FastConformerWeights {
		buf := uploadRand(t, drv, size, 9)
		return model.FastConformerWeights{
			FFN1NormGamma: buf, FFN1NormBeta: buf, FFN1W1: buf, FFN1B1: buf, FFN1W2: buf, FFN1B2: buf,
			AttnNormGamma: buf, AttnNormBeta: buf, Wq: buf, Wk: buf, Wv: buf, Wo: buf,
			Bq: buf, Bk: buf, Bv: buf, Bo: buf,
			ConvNormGamma: buf, ConvNormBeta: buf, ConvPoint1W: buf, ConvPoint1B: buf,
			ConvDepthW: buf, ConvDepthB: buf, ConvPoint2W: buf, ConvPoint2B: buf,
			FFN2NormGamma: buf, FFN2NormBeta: buf, FFN2W1: buf, FFN2B1: buf, FFN2W2: buf, FFN2B2: buf,
			FinalNormGamma: buf, FinalNormBeta: buf,
		}
	}

	t.Run("one block with every weight set yields output", func(t *testing.T) {
		const dim, numHeads, seqLen, kernel = 8, 2, 4, 3
		dIn := uploadRand(t, drv, seqLen*dim, 3)
		out, err := FastConformerBlock(ctx, dIn, allWeights(4096), dim, numHeads, seqLen, kernel, 0, 1e-5)
		require.NoError(t, err)
		require.NotNil(t, out)
	})

	t.Run("matches the NeMo ConformerLayer reference with every head kept to its own frame", func(t *testing.T) {
		const dim, numHeads, seqLen, kernel = 8, 2, 5, 3
		ref := newRefConformerLayer(dim, numHeads, kernel)
		x := refRand(seqLen*dim, 31, 1)
		out, err := FastConformerBlock(ctx, uploadFloats(t, drv, x), ref.upload(t, drv), dim, numHeads, seqLen, kernel, 0, 1e-5)
		require.NoError(t, err)
		assertAllClose(t, ref.forward(x, seqLen), readTensor(t, drv, out, seqLen*dim), 1e-4)
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, err := FastConformerBlock(core.GPUContext{}, nil, model.FastConformerWeights{}, 8, 2, 4, 3, 0, 1e-5)
		assert.Error(t, err)
	})

	t.Run("block on top of the subsampling stem", func(t *testing.T) {
		const nMels, numFrames, channels, encoderDim = 8, 16, 4, 64
		dMel := uploadRand(t, drv, numFrames*nMels, 1)
		w := uploadRand(t, drv, 512, 2)
		dSub, outFrames, err := FastConformerSubsampling(ctx, dMel, w, w, w, w, w, w, w, w, w, w, w, w, nMels, numFrames, channels, encoderDim)
		require.NoError(t, err)
		require.Greater(t, outFrames, 0)

		out, err := FastConformerBlock(ctx, dSub, allWeights(65536), 64, 2, outFrames, 9, 0, 1e-5)
		require.NoError(t, err)
		assert.NotNil(t, out)
	})
}

func TestFastConformerSubsampling(t *testing.T) {
	ctx := newNemotronTestCtx(t)
	drv := ctx.Driver
	const nMels, numFrames, channels, encoderDim = 8, 16, 4, 64

	t.Run("full stem halves the frame count three times", func(t *testing.T) {
		dMel := uploadRand(t, drv, numFrames*nMels, 1)
		w := uploadRand(t, drv, 512, 2)
		out, outFrames, err := FastConformerSubsampling(ctx, dMel, w, w, w, w, w, w, w, w, w, w, w, w, nMels, numFrames, channels, encoderDim)
		require.NoError(t, err)
		assert.Equal(t, 2, outFrames)
		require.NotNil(t, out)
	})

	t.Run("without the projection the flattened stem is returned", func(t *testing.T) {
		dMel := uploadRand(t, drv, numFrames*nMels, 1)
		w := uploadRand(t, drv, 512, 2)
		out, outFrames, err := FastConformerSubsampling(ctx, dMel, w, w, w, w, w, w, w, w, w, w, nil, nil, nMels, numFrames, channels, encoderDim)
		require.NoError(t, err)
		assert.Equal(t, 2, outFrames)
		assert.NotNil(t, out)
	})

	t.Run("each missing stage weight is reported by name", func(t *testing.T) {
		dMel := uploadRand(t, drv, numFrames*nMels, 1)
		w := uploadRand(t, drv, 512, 2)
		tests := []struct {
			name, want           string
			w1, w2, pw2, w3, pw3 bool
		}{
			{"missing conv.0", "conv.0.weight", false, true, true, true, true},
			{"missing conv.2", "conv.2.weight", true, false, true, true, true},
			{"missing conv.3", "conv.3.weight", true, true, false, true, true},
			{"missing conv.5", "conv.5.weight", true, true, true, false, true},
			{"missing conv.6", "conv.6.weight", true, true, true, true, false},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				w1, w2, pw2, w3, pw3 := w, w, w, w, w
				if !tc.w1 {
					w1 = nil
				}
				if !tc.w2 {
					w2 = nil
				}
				if !tc.pw2 {
					pw2 = nil
				}
				if !tc.w3 {
					w3 = nil
				}
				if !tc.pw3 {
					pw3 = nil
				}
				_, _, err := FastConformerSubsampling(ctx, dMel, w1, w, w2, w, pw2, w, w3, w, pw3, w, nil, nil, nMels, numFrames, channels, encoderDim)
				require.Error(t, err)
				assert.ErrorContains(t, err, tc.want)
			})
		}
	})

	t.Run("fails without a math engine", func(t *testing.T) {
		_, _, err := FastConformerSubsampling(core.GPUContext{}, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nMels, numFrames, channels, encoderDim)
		assert.ErrorContains(t, err, "MathEngine")
	})
}

// refRand returns n deterministic values in [-scale, scale).
func refRand(n int, seed int64, scale float64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		out[i] = float32((rng.Float64()*2 - 1) * scale)
	}
	return out
}

// refConformerLayer is a host reference of one NeMo ConformerLayer of a FastConformer-CTC encoder (parakeet): macaron FFNs with
// half residuals, RelPositionMultiHeadAttention (Transformer-XL bias u/v, rel_shift), the GLU / depthwise / BatchNorm / Swish
// conv module and the output LayerNorm, written from NeMo's conformer_modules.py and multi_head_attention.py.
type refConformerLayer struct {
	dim, heads, kernel int
	w                  map[string][]float32
}

func newRefConformerLayer(dim, heads, kernel int) *refConformerLayer {
	shapes := []struct {
		name string
		n    int
	}{
		{"ff1.ln.g", dim}, {"ff1.ln.b", dim}, {"ff1.w1", 4 * dim * dim}, {"ff1.b1", 4 * dim}, {"ff1.w2", 4 * dim * dim}, {"ff1.b2", dim},
		{"att.ln.g", dim}, {"att.ln.b", dim}, {"q", dim * dim}, {"bq", dim}, {"k", dim * dim}, {"bk", dim}, {"v", dim * dim}, {"bv", dim},
		{"o", dim * dim}, {"bo", dim}, {"u", dim}, {"vb", dim}, {"pos", dim * dim},
		{"conv.ln.g", dim}, {"conv.ln.b", dim}, {"pw1", 2 * dim * dim}, {"pw1b", 2 * dim}, {"dw", dim * kernel}, {"dwb", dim},
		{"bn.g", dim}, {"bn.b", dim}, {"bn.m", dim}, {"bn.v", dim}, {"pw2", dim * dim}, {"pw2b", dim},
		{"ff2.ln.g", dim}, {"ff2.ln.b", dim}, {"ff2.w1", 4 * dim * dim}, {"ff2.b1", 4 * dim}, {"ff2.w2", 4 * dim * dim}, {"ff2.b2", dim},
		{"out.ln.g", dim}, {"out.ln.b", dim},
	}
	l := &refConformerLayer{dim: dim, heads: heads, kernel: kernel, w: map[string][]float32{}}
	for i, s := range shapes {
		l.w[s.name] = refRand(s.n, int64(100+i), 0.5)
	}
	for i := range l.w["bn.v"] {
		l.w["bn.v"][i] = 0.5 + l.w["bn.v"][i]*l.w["bn.v"][i]
	}
	return l
}

// upload puts the weights on the device in the layout the CTC runner loads them in.
func (l *refConformerLayer) upload(t *testing.T, drv backend.GPUDriver) model.FastConformerWeights {
	u := func(name string) backend.DevicePtr { return uploadFloats(t, drv, l.w[name]) }
	return model.FastConformerWeights{
		FFN1NormGamma: u("ff1.ln.g"), FFN1NormBeta: u("ff1.ln.b"), FFN1W1: u("ff1.w1"), FFN1B1: u("ff1.b1"), FFN1W2: u("ff1.w2"), FFN1B2: u("ff1.b2"),
		AttnNormGamma: u("att.ln.g"), AttnNormBeta: u("att.ln.b"), Wq: u("q"), Bq: u("bq"), Wk: u("k"), Bk: u("bk"), Wv: u("v"), Bv: u("bv"),
		Wo: u("o"), Bo: u("bo"), PosBiasU: u("u"), PosBiasV: u("vb"), PosWeight: u("pos"),
		ConvNormGamma: u("conv.ln.g"), ConvNormBeta: u("conv.ln.b"), ConvPoint1W: u("pw1"), ConvPoint1B: u("pw1b"),
		ConvDepthW: u("dw"), ConvDepthB: u("dwb"), ConvBNGamma: u("bn.g"), ConvBNBeta: u("bn.b"), ConvBNMean: u("bn.m"), ConvBNVar: u("bn.v"),
		ConvPoint2W: u("pw2"), ConvPoint2B: u("pw2b"),
		FFN2NormGamma: u("ff2.ln.g"), FFN2NormBeta: u("ff2.ln.b"), FFN2W1: u("ff2.w1"), FFN2B1: u("ff2.b1"), FFN2W2: u("ff2.w2"), FFN2B2: u("ff2.b2"),
		FinalNormGamma: u("out.ln.g"), FinalNormBeta: u("out.ln.b"),
	}
}

// linear is x [rows, in] times the transpose of w [out, in] plus b.
func refLinear(x []float64, rows, in int, w, b []float32, out int) []float64 {
	y := make([]float64, rows*out)
	for r := 0; r < rows; r++ {
		for o := 0; o < out; o++ {
			acc := 0.0
			if b != nil {
				acc = float64(b[o])
			}
			for i := 0; i < in; i++ {
				acc += x[r*in+i] * float64(w[o*in+i])
			}
			y[r*out+o] = acc
		}
	}
	return y
}

func refLayerNorm(x []float64, rows, dim int, g, b []float32) []float64 {
	y := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		row := x[r*dim : (r+1)*dim]
		mean, v := 0.0, 0.0
		for _, a := range row {
			mean += a
		}
		mean /= float64(dim)
		for _, a := range row {
			v += (a - mean) * (a - mean)
		}
		inv := 1 / math.Sqrt(v/float64(dim)+1e-5)
		for i, a := range row {
			y[r*dim+i] = (a-mean)*inv*float64(g[i]) + float64(b[i])
		}
	}
	return y
}

func refSwish(x []float64) []float64 {
	y := make([]float64, len(x))
	for i, a := range x {
		y[i] = a / (1 + math.Exp(-a))
	}
	return y
}

func (l *refConformerLayer) ffn(x []float64, seqLen int, p string) []float64 {
	d := l.dim
	h := refSwish(refLinear(refLayerNorm(x, seqLen, d, l.w[p+".ln.g"], l.w[p+".ln.b"]), seqLen, d, l.w[p+".w1"], l.w[p+".b1"], 4*d))
	return refLinear(h, seqLen, 4*d, l.w[p+".w2"], l.w[p+".b2"], d)
}

// attention is RelPositionMultiHeadAttention: the projections are split into heads along the feature axis of every frame.
func (l *refConformerLayer) attention(x []float64, seqLen int) []float64 {
	d, hN := l.dim, l.heads
	dk := d / hN
	numPos := 2*seqLen - 1
	n := refLayerNorm(x, seqLen, d, l.w["att.ln.g"], l.w["att.ln.b"])
	q := refLinear(n, seqLen, d, l.w["q"], l.w["bq"], d)
	k := refLinear(n, seqLen, d, l.w["k"], l.w["bk"], d)
	v := refLinear(n, seqLen, d, l.w["v"], l.w["bv"], d)
	pe := make([]float64, numPos*d)
	for p := 0; p < numPos; p++ {
		pos := float64(seqLen - 1 - p)
		for i := 0; i < d/2; i++ {
			f := pos / math.Pow(10000, float64(2*i)/float64(d))
			pe[p*d+2*i], pe[p*d+2*i+1] = math.Sin(f), math.Cos(f)
		}
	}
	pp := refLinear(pe, numPos, d, l.w["pos"], nil, d)
	ctx := make([]float64, seqLen*d)
	for h := 0; h < hN; h++ {
		for i := 0; i < seqLen; i++ {
			scores := make([]float64, seqLen)
			maxS := math.Inf(-1)
			for j := 0; j < seqLen; j++ {
				// rel_shift: score (i, j) takes the position row of relative distance i-j
				p := seqLen - 1 - i + j
				ac, bd := 0.0, 0.0
				for c := 0; c < dk; c++ {
					qc := q[i*d+h*dk+c]
					ac += (qc + float64(l.w["u"][h*dk+c])) * k[j*d+h*dk+c]
					bd += (qc + float64(l.w["vb"][h*dk+c])) * pp[p*d+h*dk+c]
				}
				scores[j] = (ac + bd) / math.Sqrt(float64(dk))
				maxS = math.Max(maxS, scores[j])
			}
			sum := 0.0
			for j := range scores {
				scores[j] = math.Exp(scores[j] - maxS)
				sum += scores[j]
			}
			for c := 0; c < dk; c++ {
				acc := 0.0
				for j := range scores {
					acc += scores[j] / sum * v[j*d+h*dk+c]
				}
				ctx[i*d+h*dk+c] = acc
			}
		}
	}
	return refLinear(ctx, seqLen, d, l.w["o"], l.w["bo"], d)
}

// conv is the conv module: pointwise to 2*dim, GLU, depthwise over time with symmetric padding, BatchNorm, Swish, pointwise.
func (l *refConformerLayer) conv(x []float64, seqLen int) []float64 {
	d, k := l.dim, l.kernel
	pw := refLinear(refLayerNorm(x, seqLen, d, l.w["conv.ln.g"], l.w["conv.ln.b"]), seqLen, d, l.w["pw1"], l.w["pw1b"], 2*d)
	glu := make([]float64, seqLen*d)
	for t := 0; t < seqLen; t++ {
		for c := 0; c < d; c++ {
			glu[t*d+c] = pw[t*2*d+c] / (1 + math.Exp(-pw[t*2*d+d+c]))
		}
	}
	act := make([]float64, seqLen*d)
	pad := (k - 1) / 2
	for t := 0; t < seqLen; t++ {
		for c := 0; c < d; c++ {
			acc := float64(l.w["dwb"][c])
			for j := 0; j < k; j++ {
				if s := t + j - pad; s >= 0 && s < seqLen {
					acc += float64(l.w["dw"][c*k+j]) * glu[s*d+c]
				}
			}
			bn := (acc-float64(l.w["bn.m"][c]))/math.Sqrt(float64(l.w["bn.v"][c])+1e-5)*float64(l.w["bn.g"][c]) + float64(l.w["bn.b"][c])
			act[t*d+c] = bn / (1 + math.Exp(-bn))
		}
	}
	return refLinear(act, seqLen, d, l.w["pw2"], l.w["pw2b"], d)
}

// forward runs the layer over x [seqLen, dim].
func (l *refConformerLayer) forward(x32 []float32, seqLen int) []float32 {
	x := make([]float64, len(x32))
	for i, a := range x32 {
		x[i] = float64(a)
	}
	add := func(a, b []float64, s float64) []float64 {
		y := make([]float64, len(a))
		for i := range a {
			y[i] = a[i] + s*b[i]
		}
		return y
	}
	r := add(x, l.ffn(x, seqLen, "ff1"), 0.5)
	r = add(r, l.attention(r, seqLen), 1)
	r = add(r, l.conv(r, seqLen), 1)
	r = add(r, l.ffn(r, seqLen, "ff2"), 0.5)
	y := refLayerNorm(r, seqLen, l.dim, l.w["out.ln.g"], l.w["out.ln.b"])
	out := make([]float32, len(y))
	for i, a := range y {
		out[i] = float32(a)
	}
	return out
}
