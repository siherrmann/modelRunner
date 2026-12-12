package vlm

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// Miniature SigLIP geometry used for numeric checks.
const (
	sgDim   = 8
	sgHeads = 2
	sgHD    = 4
	sgInter = 16
	sgPatch = 2
)

// tinySigLIPTensors returns a full one-layer SigLIP checkpoint for the miniature geometry,
// sized for a 4x4 image (a 2x2 patch grid).
func tinySigLIPTensors() map[string][]float32 {
	return map[string][]float32{
		"v.patch_embd.weight":     detVals(sgDim*3*sgPatch*sgPatch, 1),
		"v.patch_embd.bias":       detVals(sgDim, 2),
		"v.position_embd.weight":  detVals(4*sgDim, 3),
		"v.post_ln.weight":        constF32(sgDim, 1),
		"v.post_ln.bias":          detVals(sgDim, 4),
		"v.blk.0.ln1.weight":      constF32(sgDim, 1),
		"v.blk.0.ln1.bias":        detVals(sgDim, 5),
		"v.blk.0.attn_q.weight":   detVals(sgDim*sgDim, 6),
		"v.blk.0.attn_q.bias":     detVals(sgDim, 7),
		"v.blk.0.attn_k.weight":   detVals(sgDim*sgDim, 8),
		"v.blk.0.attn_k.bias":     detVals(sgDim, 9),
		"v.blk.0.attn_v.weight":   detVals(sgDim*sgDim, 10),
		"v.blk.0.attn_v.bias":     detVals(sgDim, 11),
		"v.blk.0.attn_out.weight": detVals(sgDim*sgDim, 12),
		"v.blk.0.attn_out.bias":   detVals(sgDim, 13),
		"v.blk.0.ln2.weight":      constF32(sgDim, 1),
		"v.blk.0.ln2.bias":        detVals(sgDim, 14),
		"v.blk.0.ffn_down.weight": detVals(sgInter*sgDim, 15),
		"v.blk.0.ffn_down.bias":   detVals(sgInter, 16),
		"v.blk.0.ffn_up.weight":   detVals(sgDim*sgInter, 17),
		"v.blk.0.ffn_up.bias":     detVals(sgDim, 18),
	}
}

// newTinySigLIP builds a miniature one-layer encoder with the given tensors.
func newTinySigLIP(t *testing.T, env *cpuEnv, tensors map[string][]float32) *SigLIPVisionEncoder {
	t.Helper()
	enc, err := NewSigLIPVisionEncoderWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, nil)
	require.NoError(t, err)
	enc.VisionDim, enc.NumHeads, enc.HeadDim, enc.Intermediate, enc.PatchSize, enc.NumLayers = sgDim, sgHeads, sgHD, sgInter, sgPatch, 1
	enc.loadWeights(&mockTensorProvider{tensors: tensors})
	return enc
}

// refSigLIPForward is a float64 host reference of the one-layer miniature encoder
// for a 4x4 RGB image in CHW layout.
func refSigLIPForward(tn map[string][]float32, img []float32) []float64 {
	const (
		imgW, patches = 4, 4
	)
	ln := func(x []float64, w, b []float32) []float64 {
		out := make([]float64, len(x))
		for r := 0; r < len(x)/sgDim; r++ {
			row := x[r*sgDim : (r+1)*sgDim]
			var mean, v float64
			for _, e := range row {
				mean += e
			}
			mean /= sgDim
			for _, e := range row {
				v += (e - mean) * (e - mean)
			}
			v /= sgDim
			inv := 1 / math.Sqrt(v+1e-6)
			for c, e := range row {
				out[r*sgDim+c] = (e-mean)*inv*float64(w[c]) + float64(b[c])
			}
		}
		return out
	}
	linear := func(x []float64, rows, in, outDim int, w, b []float32) []float64 {
		out := make([]float64, rows*outDim)
		for r := 0; r < rows; r++ {
			for o := 0; o < outDim; o++ {
				s := float64(b[o])
				for k := 0; k < in; k++ {
					s += x[r*in+k] * float64(w[o*in+k])
				}
				out[r*outDim+o] = s
			}
		}
		return out
	}

	// patch embedding: stride-2 conv, output [patches, dim]
	pw, pb := tn["v.patch_embd.weight"], tn["v.patch_embd.bias"]
	feat := make([]float64, patches*sgDim)
	for py := 0; py < 2; py++ {
		for px := 0; px < 2; px++ {
			for o := 0; o < sgDim; o++ {
				s := float64(pb[o])
				for c := 0; c < 3; c++ {
					for ky := 0; ky < sgPatch; ky++ {
						for kx := 0; kx < sgPatch; kx++ {
							s += float64(img[c*imgW*imgW+(py*sgPatch+ky)*imgW+px*sgPatch+kx]) * float64(pw[((o*3+c)*sgPatch+ky)*sgPatch+kx])
						}
					}
				}
				feat[(py*2+px)*sgDim+o] = s
			}
		}
	}
	for i := range feat {
		feat[i] += float64(tn["v.position_embd.weight"][i])
	}

	n1 := ln(feat, tn["v.blk.0.ln1.weight"], tn["v.blk.0.ln1.bias"])
	q := linear(n1, patches, sgDim, sgDim, tn["v.blk.0.attn_q.weight"], tn["v.blk.0.attn_q.bias"])
	k := linear(n1, patches, sgDim, sgDim, tn["v.blk.0.attn_k.weight"], tn["v.blk.0.attn_k.bias"])
	v := linear(n1, patches, sgDim, sgDim, tn["v.blk.0.attn_v.weight"], tn["v.blk.0.attn_v.bias"])
	attn := make([]float64, patches*sgDim)
	scale := 1 / math.Sqrt(sgHD)
	for h := 0; h < sgHeads; h++ {
		for i := 0; i < patches; i++ {
			scores := make([]float64, patches)
			var mx float64 = math.Inf(-1)
			for j := 0; j < patches; j++ {
				var s float64
				for e := 0; e < sgHD; e++ {
					s += q[i*sgDim+h*sgHD+e] * k[j*sgDim+h*sgHD+e]
				}
				scores[j] = s * scale
				mx = math.Max(mx, scores[j])
			}
			var sum float64
			for j := range scores {
				scores[j] = math.Exp(scores[j] - mx)
				sum += scores[j]
			}
			for e := 0; e < sgHD; e++ {
				var o float64
				for j := 0; j < patches; j++ {
					o += scores[j] / sum * v[j*sgDim+h*sgHD+e]
				}
				attn[i*sgDim+h*sgHD+e] = o
			}
		}
	}
	proj := linear(attn, patches, sgDim, sgDim, tn["v.blk.0.attn_out.weight"], tn["v.blk.0.attn_out.bias"])
	for i := range feat {
		feat[i] += proj[i]
	}
	n2 := ln(feat, tn["v.blk.0.ln2.weight"], tn["v.blk.0.ln2.bias"])
	fc1 := linear(n2, patches, sgDim, sgInter, tn["v.blk.0.ffn_down.weight"], tn["v.blk.0.ffn_down.bias"])
	for i, x := range fc1 {
		fc1[i] = 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
	}
	fc2 := linear(fc1, patches, sgInter, sgDim, tn["v.blk.0.ffn_up.weight"], tn["v.blk.0.ffn_up.bias"])
	for i := range feat {
		feat[i] += fc2[i]
	}
	return ln(feat, tn["v.post_ln.weight"], tn["v.post_ln.bias"])
}

func TestNewSigLIPVisionEncoderWithProvider(t *testing.T) {
	env := newCPUEnv(t)

	t.Run("defaults match SigLIP base", func(t *testing.T) {
		enc, err := NewSigLIPVisionEncoderWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, nil)
		require.NoError(t, err)
		require.NotNil(t, enc)
		assert.Equal(t, 768, enc.VisionDim)
		assert.Equal(t, 512, enc.ImageSize)
		assert.Equal(t, 16, enc.PatchSize)
		assert.Equal(t, 12, enc.NumLayers)
		assert.Equal(t, 12, enc.NumHeads)
		assert.Equal(t, 64, enc.HeadDim)
		assert.Equal(t, 3072, enc.Intermediate)
		assert.Nil(t, enc.Weights.PatchW)
		assert.Empty(t, enc.Weights.Blocks)
	})
	t.Run("loads weights and allocates one block slot per layer", func(t *testing.T) {
		provider := &mockTensorProvider{tensors: map[string][]float32{
			"v.patch_embd.weight":    make([]float32, 768*3*16*16),
			"v.patch_embd.bias":      make([]float32, 768),
			"v.position_embd.weight": make([]float32, 1024*768),
			"v.post_ln.weight":       make([]float32, 768),
			"v.post_ln.bias":         make([]float32, 768),
			"v.blk.0.attn_q.weight":  make([]float32, 768*768),
		}}
		enc, err := NewSigLIPVisionEncoderWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		assert.NotNil(t, enc.Weights.PatchW)
		assert.NotNil(t, enc.Weights.PatchB)
		assert.NotNil(t, enc.Weights.PosEmbW)
		assert.NotNil(t, enc.Weights.PostLNW)
		require.Len(t, enc.Weights.Blocks, 12)
		assert.NotNil(t, enc.Weights.Blocks[0].QW)
		assert.Nil(t, enc.Weights.Blocks[0].KW, "tensors absent from the provider stay nil")
		assert.Nil(t, enc.Weights.Blocks[11].QW)
	})
	t.Run("nil driver skips weight loading", func(t *testing.T) {
		provider := &mockTensorProvider{tensors: map[string][]float32{"v.patch_embd.weight": {1}}}
		enc, err := NewSigLIPVisionEncoderWithProvider(nil, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		assert.Nil(t, enc.Weights.PatchW)
	})
}

func TestNewSigLIPVisionEncoder(t *testing.T) {
	env := newCPUEnv(t)
	var reader *gguf.Reader
	enc, err := NewSigLIPVisionEncoder(env.G.Driver, env.G.Engine, env.Stream, env.Pool, reader)
	require.NoError(t, err)
	require.NotNil(t, enc)
	assert.Equal(t, env.G.Driver, enc.Driver)
	assert.Equal(t, env.G.Engine, enc.Engine)
	assert.Equal(t, env.Stream, enc.Stream)
	assert.Same(t, env.Pool, enc.BufferPool)
}

func TestSigLIPVisionEncoder_gpuCtx(t *testing.T) {
	env := newCPUEnv(t)
	enc, err := NewSigLIPVisionEncoderWithProvider(env.G.Driver, env.G.Engine, env.Stream, env.Pool, nil)
	require.NoError(t, err)
	ctx := enc.gpuCtx()
	assert.Equal(t, env.G.Driver, ctx.Driver)
	assert.Equal(t, env.Stream, ctx.Stream)
	assert.Same(t, env.Pool, ctx.BufferPool)
	assert.Nil(t, ctx.Weights)
}

func TestSigLIPVisionEncoder_loadWeights(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	t.Run("maps every GGUF tensor name onto its field", func(t *testing.T) {
		tn := tinySigLIPTensors()
		enc := newTinySigLIP(t, env, tn)
		w := enc.Weights
		require.Len(t, w.Blocks, 1)
		b := w.Blocks[0]
		assert.Equal(t, tn["v.patch_embd.weight"], downloadF32(t, d, w.PatchW, sgDim*3*sgPatch*sgPatch))
		assert.Equal(t, tn["v.patch_embd.bias"], downloadF32(t, d, w.PatchB, sgDim))
		assert.Equal(t, tn["v.position_embd.weight"], downloadF32(t, d, w.PosEmbW, 4*sgDim))
		assert.Equal(t, tn["v.post_ln.bias"], downloadF32(t, d, w.PostLNB, sgDim))
		assert.Equal(t, tn["v.blk.0.ln1.bias"], downloadF32(t, d, b.LN1B, sgDim))
		assert.Equal(t, tn["v.blk.0.attn_q.weight"], downloadF32(t, d, b.QW, sgDim*sgDim))
		assert.Equal(t, tn["v.blk.0.attn_k.bias"], downloadF32(t, d, b.KB, sgDim))
		assert.Equal(t, tn["v.blk.0.attn_v.weight"], downloadF32(t, d, b.VW, sgDim*sgDim))
		assert.Equal(t, tn["v.blk.0.attn_out.bias"], downloadF32(t, d, b.OutB, sgDim))
		assert.Equal(t, tn["v.blk.0.ln2.weight"], downloadF32(t, d, b.LN2W, sgDim))
		assert.Equal(t, tn["v.blk.0.ffn_down.weight"], downloadF32(t, d, b.FC1W, sgInter*sgDim), "FC1 is stored as ffn_down")
		assert.Equal(t, tn["v.blk.0.ffn_up.bias"], downloadF32(t, d, b.FC2B, sgDim), "FC2 is stored as ffn_up")
	})
	t.Run("empty provider leaves every pointer nil", func(t *testing.T) {
		enc := newTinySigLIP(t, env, map[string][]float32{})
		assert.Nil(t, enc.Weights.PatchW)
		require.Len(t, enc.Weights.Blocks, 1)
		assert.Nil(t, enc.Weights.Blocks[0].QW)
	})
}

func TestSigLIPVisionEncoder_Forward(t *testing.T) {
	env := newCPUEnv(t)
	d := env.G.Driver

	t.Run("matches a float64 host reference", func(t *testing.T) {
		tn := tinySigLIPTensors()
		enc := newTinySigLIP(t, env, tn)
		img := detVals(3*4*4, 31)
		dOut, err := enc.Forward(env.Ctx, uploadF32(t, d, img), 4, 4)
		require.NoError(t, err)
		require.NotNil(t, dOut)
		defer env.Ctx.FreeBuf(dOut)

		got := downloadF32(t, d, dOut, 4*sgDim)
		requireFinite(t, got)
		want := refSigLIPForward(tn, img)
		for i := range want {
			assert.InDelta(t, want[i], got[i], 2e-3, "element %d", i)
		}
	})
	t.Run("different images give different features", func(t *testing.T) {
		enc := newTinySigLIP(t, env, tinySigLIPTensors())
		a, err := enc.Forward(env.Ctx, uploadF32(t, d, detVals(48, 1)), 4, 4)
		require.NoError(t, err)
		b, err := enc.Forward(env.Ctx, uploadF32(t, d, detVals(48, 2)), 4, 4)
		require.NoError(t, err)
		assert.NotEqual(t, downloadF32(t, d, a, 4*sgDim), downloadF32(t, d, b, 4*sgDim))
		env.Ctx.FreeBuf(a)
		env.Ctx.FreeBuf(b)
	})
	t.Run("invalid arguments", func(t *testing.T) {
		enc := &SigLIPVisionEncoder{}
		_, err := enc.Forward(core.GPUContext{}, nil, 32, 32)
		require.Error(t, err)
		assert.ErrorContains(t, err, "invalid arguments")

		good := newTinySigLIP(t, env, tinySigLIPTensors())
		_, err = good.Forward(core.GPUContext{}, uploadF32(t, d, make([]float32, 48)), 4, 4)
		assert.Error(t, err, "context without driver")
		_, err = good.Forward(env.Ctx, nil, 4, 4)
		assert.Error(t, err, "nil image")
	})
	t.Run("engine only context", func(t *testing.T) {
		enc := newTinySigLIP(t, env, tinySigLIPTensors())
		ctx := core.GPUContext{Driver: d, Stream: env.Stream, BufferPool: env.Pool}
		out, err := enc.Forward(ctx, uploadF32(t, d, detVals(48, 5)), 4, 4)
		require.NoError(t, err)
		got := downloadF32(t, d, out, 4*sgDim)
		var nonZero bool
		for _, v := range got {
			if v != 0 {
				nonZero = true
			}
		}
		assert.True(t, nonZero, "an engine-only context must still dispatch the kernels")
		ctx.FreeBuf(out)
	})
	t.Run("full size encoder with zero weights runs", func(t *testing.T) {
		provider := syntheticSigLIPProvider()
		provider.tensors["v.position_embd.weight"] = make([]float32, 4*768)
		enc, err := NewSigLIPVisionEncoderWithProvider(d, env.G.Engine, env.Stream, env.Pool, provider)
		require.NoError(t, err)
		enc.NumLayers = 1
		out, err := enc.Forward(env.Ctx, uploadF32(t, d, make([]float32, 3*32*32)), 32, 32)
		require.NoError(t, err)
		require.NotNil(t, out)
		env.Ctx.FreeBuf(out)
	})
}
