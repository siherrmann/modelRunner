package tts

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
)

// --- host reference ------------------------------------------------------

// hostTransformer is a float64 re-implementation of one streaming
// transformer step, used as the oracle the device implementation is
// checked against: pre-norm LayerNorm, interleaved RoPE, causal
// (optionally windowed) attention against a position-major cache, tanh GELU,
// and optional per-channel LayerScale on the two residual branches.
type hostTransformer struct {
	d, heads, hd, ff int
	context          int
	maxPeriod        float64
	eps              float64
	w                *Weights
	prefix           string
	layers           int
	scaled           bool
	k, v             [][][]float64 // [layer][position][d]
}

func newHostTransformer(w *Weights, prefix string, layers, d, heads, ff, context int, maxPeriod, eps float64, scaled bool) *hostTransformer {
	return &hostTransformer{
		d: d, heads: heads, hd: d / heads, ff: ff, context: context,
		maxPeriod: maxPeriod, eps: eps, w: w, prefix: prefix, layers: layers, scaled: scaled,
		k: make([][][]float64, layers), v: make([][][]float64, layers),
	}
}

func toF64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

// seed loads a voice prefix into the host caches.
func (h *hostTransformer) seed(k, v [][]float32, prefixLen int) {
	for l := 0; l < h.layers; l++ {
		h.k[l], h.v[l] = nil, nil
		for p := 0; p < prefixLen; p++ {
			h.k[l] = append(h.k[l], toF64(k[l][p*h.d:(p+1)*h.d]))
			h.v[l] = append(h.v[l], toF64(v[l][p*h.d:(p+1)*h.d]))
		}
	}
}

func (h *hostTransformer) tensor(t *testing.T, layer int, name string) []float64 {
	t.Helper()
	vals, err := h.w.HostTensor(fmt.Sprintf("%s%d.%s", h.prefix, layer, name))
	require.NoError(t, err)
	return toF64(vals)
}

func hostLayerNorm(x, w, b []float64, eps float64) []float64 {
	var mean, variance float64
	for _, v := range x {
		mean += v
	}
	mean /= float64(len(x))
	for _, v := range x {
		variance += (v - mean) * (v - mean)
	}
	variance /= float64(len(x))
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = (v-mean)/math.Sqrt(variance+eps)*w[i] + b[i]
	}
	return out
}

// hostMatVec computes w[rows, cols] @ x.
func hostMatVec(w []float64, rows, cols int, x []float64) []float64 {
	out := make([]float64, rows)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			out[r] += w[r*cols+c] * x[c]
		}
	}
	return out
}

func hostGELUTanh(x float64) float64 {
	return 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
}

func (h *hostTransformer) rotate(x []float64, pos int) []float64 {
	out := append([]float64(nil), x...)
	for head := 0; head < h.heads; head++ {
		for j := 0; j < h.hd/2; j++ {
			angle := float64(pos) / math.Pow(h.maxPeriod, float64(2*j)/float64(h.hd))
			c, s := math.Cos(angle), math.Sin(angle)
			a, b := x[head*h.hd+2*j], x[head*h.hd+2*j+1]
			out[head*h.hd+2*j] = a*c - b*s
			out[head*h.hd+2*j+1] = a*s + b*c
		}
	}
	return out
}

// step runs one token through every layer at absolute position pos.
func (h *hostTransformer) step(t *testing.T, x []float64, pos int) []float64 {
	t.Helper()
	d := h.d
	x = append([]float64(nil), x...)
	for l := 0; l < h.layers; l++ {
		n1 := hostLayerNorm(x, h.tensor(t, l, "norm1.weight"), h.tensor(t, l, "norm1.bias"), h.eps)
		inProj := h.tensor(t, l, "self_attn.in_proj.weight")
		q := hostMatVec(inProj[:d*d], d, d, n1)
		k := hostMatVec(inProj[d*d:2*d*d], d, d, n1)
		v := hostMatVec(inProj[2*d*d:], d, d, n1)
		q, k = h.rotate(q, pos), h.rotate(k, pos)
		require.Len(t, h.k[l], pos, "host cache must hold exactly the earlier positions")
		h.k[l] = append(h.k[l], k)
		h.v[l] = append(h.v[l], v)

		start := 0
		if h.context > 0 && pos-h.context+1 > 0 {
			start = pos - h.context + 1
		}
		attn := make([]float64, d)
		for head := 0; head < h.heads; head++ {
			scores := make([]float64, 0, pos-start+1)
			maxS := math.Inf(-1)
			for p := start; p <= pos; p++ {
				var dot float64
				for i := 0; i < h.hd; i++ {
					dot += q[head*h.hd+i] * h.k[l][p][head*h.hd+i]
				}
				dot /= math.Sqrt(float64(h.hd))
				scores = append(scores, dot)
				maxS = math.Max(maxS, dot)
			}
			var sum float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - maxS)
				sum += scores[i]
			}
			for i, s := range scores {
				for e := 0; e < h.hd; e++ {
					attn[head*h.hd+e] += s / sum * h.v[l][start+i][head*h.hd+e]
				}
			}
		}
		proj := hostMatVec(h.tensor(t, l, "self_attn.out_proj.weight"), d, d, attn)
		if h.scaled {
			sc := h.tensor(t, l, "layer_scale_1.scale")
			for i := range proj {
				proj[i] *= sc[i]
			}
		}
		for i := range x {
			x[i] += proj[i]
		}

		n2 := hostLayerNorm(x, h.tensor(t, l, "norm2.weight"), h.tensor(t, l, "norm2.bias"), h.eps)
		hid := hostMatVec(h.tensor(t, l, "linear1.weight"), h.ff, d, n2)
		for i := range hid {
			hid[i] = hostGELUTanh(hid[i])
		}
		out := hostMatVec(h.tensor(t, l, "linear2.weight"), d, h.ff, hid)
		if h.scaled {
			sc := h.tensor(t, l, "layer_scale_2.scale")
			for i := range out {
				out[i] *= sc[i]
			}
		}
		for i := range x {
			x[i] += out[i]
		}
	}
	return x
}

// --- fixtures ------------------------------------------------------------

func tinyLayers(w *Weights, prefix string, n int, scaled bool) []transformerLayer {
	layers := make([]transformerLayer, n)
	for l := range layers {
		p := fmt.Sprintf("%s%d.", prefix, l)
		layers[l] = transformerLayer{
			norm1W: w.Get(p + "norm1.weight"), norm1B: w.Get(p + "norm1.bias"),
			norm2W: w.Get(p + "norm2.weight"), norm2B: w.Get(p + "norm2.bias"),
			inProjW: w.Get(p + "self_attn.in_proj.weight"), outProjW: w.Get(p + "self_attn.out_proj.weight"),
			linear1W: w.Get(p + "linear1.weight"), linear2W: w.Get(p + "linear2.weight"),
		}
		if scaled {
			layers[l].layerScale1 = w.Get(p + "layer_scale_1.scale")
			layers[l].layerScale2 = w.Get(p + "layer_scale_2.scale")
		}
	}
	return layers
}

const (
	flowPrefix = "flow_lm.transformer.layers."
	mimiPrefix = "mimi.decoder_transformer.transformer.layers."
)

// newTinyFlowTransformer builds the flow-LM-shaped transformer of the tiny
// architecture on the CPU context.
func newTinyFlowTransformer(t *testing.T, ctx core.GPUContext, w *Weights, context, capacity, maxBatch int) *streamingTransformer {
	t.Helper()
	cfg := tinyConfig()
	tr, err := newStreamingTransformer(ctx, cfg, tinyLayers(w, flowPrefix, cfg.NumLayers, false),
		cfg.DModel, cfg.NumHeads, cfg.FFDim, context, capacity, maxBatch, cfg.MaxPeriod, 1e-5)
	require.NoError(t, err)
	t.Cleanup(tr.Close)
	return tr
}

func randomVec(rng *rand.Rand, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(rng.NormFloat64())
	}
	return out
}

func loadTinyVoice(t *testing.T, cfg Config, prefix int) *Voice {
	t.Helper()
	dir := t.TempDir()
	writeTinyVoice(t, dir+"/v.safetensors", cfg, prefix)
	v, err := LoadVoice(dir, "v", cfg)
	require.NoError(t, err)
	return v
}

// --- tests ---------------------------------------------------------------

func TestLinear(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(3))

	for _, dims := range []struct{ in, out int }{{3, 5}, {8, 2}, {8, 40}, {4, 1}, {7, 7}, {12, 33}} {
		t.Run(fmt.Sprintf("in=%d out=%d", dims.in, dims.out), func(t *testing.T) {
			x := randomVec(rng, dims.in)
			w := randomVec(rng, dims.in*dims.out)
			dIn, dW := uploadFloats(t, ctx, x), uploadFloats(t, ctx, w)
			dOut := uploadFloats(t, ctx, make([]float32, dims.out))

			require.NoError(t, linear(ctx, dIn, dW, dOut, dims.in, dims.out))
			got := readDeviceFloats(t, ctx, dOut, dims.out)

			want := hostMatVec(toF64(w), dims.out, dims.in, toF64(x))
			for i := range want {
				assert.InDelta(t, want[i], float64(got[i]), 1e-4, "output %d", i)
			}
		})
	}

	t.Run("no math engine", func(t *testing.T) {
		err := linear(core.GPUContext{}, nil, nil, nil, 4, 4)
		assert.ErrorContains(t, err, "no MathEngine available")
	})
}

func TestCopyBytes(t *testing.T) {
	ctx := newCPUContext(t)

	t.Run("copies exactly n floats", func(t *testing.T) {
		src := uploadFloats(t, ctx, []float32{1, 2, 3, 4, 5})
		dst := uploadFloats(t, ctx, []float32{9, 9, 9, 9, 9})
		require.NoError(t, copyBytes(ctx, src, dst, 3))
		assert.Equal(t, []float32{1, 2, 3, 9, 9}, readDeviceFloats(t, ctx, dst, 5))
	})

	t.Run("full copy leaves the source intact", func(t *testing.T) {
		src := uploadFloats(t, ctx, []float32{-1, 0.5})
		dst := uploadFloats(t, ctx, []float32{0, 0})
		require.NoError(t, copyBytes(ctx, src, dst, 2))
		assert.Equal(t, []float32{-1, 0.5}, readDeviceFloats(t, ctx, dst, 2))
		assert.Equal(t, []float32{-1, 0.5}, readDeviceFloats(t, ctx, src, 2))
	})

	t.Run("zero elements is a no-op", func(t *testing.T) {
		src := uploadFloats(t, ctx, []float32{1})
		dst := uploadFloats(t, ctx, []float32{7})
		require.NoError(t, copyBytes(ctx, src, dst, 0))
		assert.Equal(t, []float32{7}, readDeviceFloats(t, ctx, dst, 1))
	})
}

func Test_newStreamingTransformer(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	layers := tinyLayers(w, flowPrefix, cfg.NumLayers, false)

	t.Run("builds caches and scratch", func(t *testing.T) {
		tr, err := newStreamingTransformer(ctx, cfg, layers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, 10, 3, cfg.MaxPeriod, 1e-5)
		require.NoError(t, err)
		defer tr.Close()
		assert.Equal(t, cfg.DModel/cfg.NumHeads, tr.headDim)
		assert.Len(t, tr.caches, cfg.NumLayers)
		assert.Equal(t, 10, tr.capacity)
		assert.Equal(t, 3, tr.maxBatch)
		assert.Zero(t, tr.Pos())
		assert.EqualValues(t, 10*cfg.DModel*4, tr.caches[0].dK.Size())
		assert.EqualValues(t, 3*cfg.FFDim*4, tr.scratch.dFF.Size(), "scratch is sized for the widest batch")
	})

	t.Run("maxBatch below one is raised to one", func(t *testing.T) {
		for _, mb := range []int{0, -4} {
			tr, err := newStreamingTransformer(ctx, cfg, layers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, 4, mb, cfg.MaxPeriod, 1e-5)
			require.NoError(t, err)
			assert.Equal(t, 1, tr.maxBatch)
			tr.Close()
		}
	})

	t.Run("dModel must divide by heads", func(t *testing.T) {
		tr, err := newStreamingTransformer(ctx, cfg, layers, 9, 2, cfg.FFDim, 0, 4, 1, cfg.MaxPeriod, 1e-5)
		assert.ErrorContains(t, err, "not divisible")
		assert.Nil(t, tr)
	})

	t.Run("layer scales are folded into the projections", func(t *testing.T) {
		scaled := tinyLayers(w, mimiPrefix, cfg.MimiLayers, true)
		origOut := readDeviceFloats(t, ctx, scaled[0].outProjW, cfg.DModel*cfg.DModel)
		scale1 := readDeviceFloats(t, ctx, scaled[0].layerScale1, cfg.DModel)
		origLin2 := readDeviceFloats(t, ctx, scaled[0].linear2W, cfg.DModel*cfg.FFDim)
		scale2 := readDeviceFloats(t, ctx, scaled[0].layerScale2, cfg.DModel)

		tr, err := newStreamingTransformer(ctx, cfg, scaled, cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF, 0, 4, 1, 10000, 1e-5)
		require.NoError(t, err)
		defer tr.Close()

		assert.Nil(t, tr.layers[0].layerScale1)
		assert.Nil(t, tr.layers[0].layerScale2)
		gotOut := readDeviceFloats(t, ctx, tr.layers[0].outProjW, cfg.DModel*cfg.DModel)
		for r := 0; r < cfg.DModel; r++ {
			for c := 0; c < cfg.DModel; c++ {
				assert.InDelta(t, origOut[r*cfg.DModel+c]*scale1[r], gotOut[r*cfg.DModel+c], 1e-6)
			}
		}
		gotLin2 := readDeviceFloats(t, ctx, tr.layers[0].linear2W, cfg.DModel*cfg.FFDim)
		for r := 0; r < cfg.DModel; r++ {
			for c := 0; c < cfg.FFDim; c++ {
				assert.InDelta(t, origLin2[r*cfg.FFDim+c]*scale2[r], gotLin2[r*cfg.FFDim+c], 1e-6)
			}
		}
		assert.Len(t, tr.owned, 2*cfg.MimiLayers)
	})

	t.Run("allocation failure on the first key cache", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		bad := core.GPUContext{Driver: drv}
		tr, err := newStreamingTransformer(bad, cfg, layers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, 4, 1, cfg.MaxPeriod, 1e-5)
		assert.ErrorContains(t, err, "allocating layer 0 key cache")
		assert.ErrorContains(t, err, "out of memory")
		assert.Nil(t, tr)
	})

	t.Run("allocation failure on a value cache releases the key cache", func(t *testing.T) {
		real := ctx.Driver
		drv := mocks.NewMockGPUDriver(t)
		first, err := real.Alloc(64)
		require.NoError(t, err)
		drv.EXPECT().Alloc(mock.Anything).Return(first, nil).Once()
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		drv.EXPECT().Free(first).Return(nil).Once()
		bad := core.GPUContext{Driver: drv}
		tr, err := newStreamingTransformer(bad, cfg, layers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, 4, 1, cfg.MaxPeriod, 1e-5)
		assert.ErrorContains(t, err, "allocating layer 0 value cache")
		assert.Nil(t, tr)
	})
}

func TestStreamingTransformer_foldLayerScales(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("a layer without scales is untouched", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		before := tr.layers[0].outProjW
		require.NoError(t, tr.foldLayerScales())
		assert.Equal(t, before, tr.layers[0].outProjW)
		assert.Empty(t, tr.owned)
	})

	t.Run("only the first scale present", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		ones := make([]float32, cfg.DModel)
		for i := range ones {
			ones[i] = 2
		}
		tr.layers[0].layerScale1 = uploadFloats(t, ctx, ones)
		origLin2 := tr.layers[0].linear2W
		origOut := readDeviceFloats(t, ctx, tr.layers[0].outProjW, cfg.DModel*cfg.DModel)

		require.NoError(t, tr.foldLayerScales())
		assert.Nil(t, tr.layers[0].layerScale1)
		assert.Equal(t, origLin2, tr.layers[0].linear2W, "linear2 has no scale and must stay as is")
		got := readDeviceFloats(t, ctx, tr.layers[0].outProjW, cfg.DModel*cfg.DModel)
		for i := range got {
			assert.InDelta(t, 2*origOut[i], got[i], 1e-6)
		}
		assert.Len(t, tr.owned, 1)
	})

	t.Run("folding twice does not double-scale", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		tr.layers[1].layerScale2 = uploadFloats(t, ctx, randomVec(rand.New(rand.NewSource(1)), cfg.DModel))
		require.NoError(t, tr.foldLayerScales())
		first := readDeviceFloats(t, ctx, tr.layers[1].linear2W, cfg.DModel*cfg.FFDim)
		require.NoError(t, tr.foldLayerScales())
		assert.Equal(t, first, readDeviceFloats(t, ctx, tr.layers[1].linear2W, cfg.DModel*cfg.FFDim))
	})

	t.Run("no math engine", func(t *testing.T) {
		tr := &streamingTransformer{ctx: core.GPUContext{}}
		assert.ErrorContains(t, tr.foldLayerScales(), "no MathEngine available")
	})
}

func TestStreamingTransformer_project(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 4)
	rng := rand.New(rand.NewSource(5))
	weights, err := w.HostTensor(flowPrefix + "0.linear1.weight")
	require.NoError(t, err)

	for _, rows := range []int{1, 3} {
		t.Run(fmt.Sprintf("rows=%d", rows), func(t *testing.T) {
			x := randomVec(rng, rows*cfg.DModel)
			dIn := uploadFloats(t, ctx, x)
			dOut := uploadFloats(t, ctx, make([]float32, rows*cfg.FFDim))
			require.NoError(t, tr.project(dIn, tr.layers[0].linear1W, dOut, rows, cfg.DModel, cfg.FFDim))
			got := readDeviceFloats(t, ctx, dOut, rows*cfg.FFDim)
			for r := 0; r < rows; r++ {
				want := hostMatVec(toF64(weights), cfg.FFDim, cfg.DModel, toF64(x[r*cfg.DModel:(r+1)*cfg.DModel]))
				for i := range want {
					assert.InDelta(t, want[i], float64(got[r*cfg.FFDim+i]), 1e-4, "row %d col %d", r, i)
				}
			}
		})
	}

	t.Run("no math engine", func(t *testing.T) {
		bad := &streamingTransformer{ctx: core.GPUContext{}}
		assert.Error(t, bad.project(nil, nil, nil, 1, 4, 4))
		assert.ErrorContains(t, bad.project(nil, nil, nil, 2, 4, 4), "no MathEngine available")
	})
}

func TestStreamingTransformer_SeedKV(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)

	t.Run("uploads the prefix and advances the position", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 1)
		require.NoError(t, tr.SeedKV(voice.K, voice.V, voice.PrefixLen))
		assert.Equal(t, 3, tr.Pos())
		n := 3 * cfg.DModel
		for l := 0; l < cfg.NumLayers; l++ {
			assert.Equal(t, voice.K[l], readDeviceFloats(t, ctx, tr.caches[l].dK, n), "layer %d keys", l)
			assert.Equal(t, voice.V[l], readDeviceFloats(t, ctx, tr.caches[l].dV, n), "layer %d values", l)
		}
	})

	t.Run("reseeding resets the position", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 1)
		require.NoError(t, tr.SeedKV(voice.K, voice.V, 3))
		_, err := tr.Step(uploadFloats(t, ctx, randomVec(rand.New(rand.NewSource(1)), cfg.DModel)))
		require.NoError(t, err)
		require.Equal(t, 4, tr.Pos())
		require.NoError(t, tr.SeedKV(voice.K, voice.V, 3))
		assert.Equal(t, 3, tr.Pos())
	})

	t.Run("an empty prefix is allowed", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 1)
		empty := make([][]float32, cfg.NumLayers)
		require.NoError(t, tr.SeedKV(empty, empty, 0))
		assert.Zero(t, tr.Pos())
	})

	t.Run("layer count mismatch", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 1)
		assert.ErrorContains(t, tr.SeedKV(voice.K[:1], voice.V, 3), "voice has 1 layers")
		assert.ErrorContains(t, tr.SeedKV(voice.K, voice.V[:1], 3), "voice has 2 layers")
	})

	t.Run("prefix longer than the cache", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 2, 1)
		assert.ErrorContains(t, tr.SeedKV(voice.K, voice.V, 3), "exceeds cache capacity")
		assert.Zero(t, tr.Pos())
	})

	t.Run("float count disagrees with the prefix length", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 1)
		assert.ErrorContains(t, tr.SeedKV(voice.K, voice.V, 2), "want 16")
		short := [][]float32{voice.K[0][:5], voice.K[1]}
		assert.ErrorContains(t, tr.SeedKV(short, voice.V, 3), "voice layer 0")
	})
}

func TestStreamingTransformer_Pos(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	tr := newTinyFlowTransformer(t, ctx, w, 0, 10, 3)
	rng := rand.New(rand.NewSource(2))

	assert.Zero(t, tr.Pos(), "a fresh transformer starts at position zero")
	_, err := tr.Step(uploadFloats(t, ctx, randomVec(rng, cfg.DModel)))
	require.NoError(t, err)
	assert.Equal(t, 1, tr.Pos())
	_, err = tr.StepBatch(uploadFloats(t, ctx, randomVec(rng, 3*cfg.DModel)), 3)
	require.NoError(t, err)
	assert.Equal(t, 4, tr.Pos())

	voice := loadTinyVoice(t, cfg, 3)
	require.NoError(t, tr.SeedKV(voice.K, voice.V, 3))
	assert.Equal(t, 3, tr.Pos())

	_, err = tr.StepBatch(nil, 0)
	require.Error(t, err)
	assert.Equal(t, 3, tr.Pos(), "a rejected step must not advance the position")
}

func TestStreamingTransformer_Step(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)
	rng := rand.New(rand.NewSource(11))

	t.Run("matches the host reference over several tokens", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 10, 1)
		require.NoError(t, tr.SeedKV(voice.K, voice.V, 3))
		ref := newHostTransformer(w, flowPrefix, cfg.NumLayers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, float64(cfg.MaxPeriod), 1e-5, false)
		ref.seed(voice.K, voice.V, 3)

		for pos := 3; pos < 7; pos++ {
			x := randomVec(rng, cfg.DModel)
			dOut, err := tr.Step(uploadFloats(t, ctx, x))
			require.NoError(t, err)
			got := readDeviceFloats(t, ctx, dOut, cfg.DModel)
			want := ref.step(t, toF64(x), pos)
			for i := range want {
				assert.InDelta(t, want[i], float64(got[i]), 2e-4, "pos %d channel %d", pos, i)
			}
		}
	})

	t.Run("returns the scratch hidden state", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		dOut, err := tr.Step(uploadFloats(t, ctx, randomVec(rng, cfg.DModel)))
		require.NoError(t, err)
		assert.Equal(t, tr.scratch.dX, dOut)
	})

	t.Run("history changes the output for the same token", func(t *testing.T) {
		x := uploadFloats(t, ctx, randomVec(rng, cfg.DModel))
		fresh := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		o1, err := fresh.Step(x)
		require.NoError(t, err)
		alone := readDeviceFloats(t, ctx, o1, cfg.DModel)

		after := newTinyFlowTransformer(t, ctx, w, 0, 4, 1)
		_, err = after.Step(uploadFloats(t, ctx, randomVec(rng, cfg.DModel)))
		require.NoError(t, err)
		o2, err := after.Step(x)
		require.NoError(t, err)
		withHistory := readDeviceFloats(t, ctx, o2, cfg.DModel)
		d, _ := maxAbsDiff(alone, withHistory)
		assert.Greater(t, d, 1e-4, "the cache and RoPE position must matter")
	})

	t.Run("a full cache is an error", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 1, 1)
		x := uploadFloats(t, ctx, randomVec(rng, cfg.DModel))
		_, err := tr.Step(x)
		require.NoError(t, err)
		_, err = tr.Step(x)
		assert.ErrorContains(t, err, "would overflow")
	})

	t.Run("layer 0 stages match the python reference", refTransformerLayer0Stages)
}

func TestStreamingTransformer_StepBatch(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)
	rng := rand.New(rand.NewSource(13))

	t.Run("a batch equals the same tokens stepped one by one", func(t *testing.T) {
		const rows = 3
		x := randomVec(rng, rows*cfg.DModel)

		batch := newTinyFlowTransformer(t, ctx, w, 0, 10, rows)
		require.NoError(t, batch.SeedKV(voice.K, voice.V, 3))
		dOut, err := batch.StepBatch(uploadFloats(t, ctx, x), rows)
		require.NoError(t, err)
		got := readDeviceFloats(t, ctx, dOut, rows*cfg.DModel)
		assert.Equal(t, 3+rows, batch.Pos())

		single := newTinyFlowTransformer(t, ctx, w, 0, 10, 1)
		require.NoError(t, single.SeedKV(voice.K, voice.V, 3))
		for r := 0; r < rows; r++ {
			o, err := single.Step(uploadFloats(t, ctx, x[r*cfg.DModel:(r+1)*cfg.DModel]))
			require.NoError(t, err)
			want := readDeviceFloats(t, ctx, o, cfg.DModel)
			d, at := maxAbsDiff(got[r*cfg.DModel:(r+1)*cfg.DModel], want)
			assert.LessOrEqual(t, d, 1e-4, "row %d channel %d", r, at)
		}
	})

	t.Run("sliding window ignores positions outside it", func(t *testing.T) {
		const tokens = 5
		xs := make([][]float32, tokens)
		for i := range xs {
			xs[i] = randomVec(rng, cfg.DModel)
		}
		run := func(window int) [][]float32 {
			tr := newTinyFlowTransformer(t, ctx, w, window, 8, 1)
			var outs [][]float32
			for _, x := range xs {
				o, err := tr.Step(uploadFloats(t, ctx, x))
				require.NoError(t, err)
				outs = append(outs, readDeviceFloats(t, ctx, o, cfg.DModel))
			}
			return outs
		}
		unbounded, windowed := run(0), run(2)
		for pos := 0; pos < 2; pos++ {
			d, _ := maxAbsDiff(unbounded[pos], windowed[pos])
			assert.LessOrEqual(t, d, 1e-5, "pos %d still fits inside the window", pos)
		}
		d, _ := maxAbsDiff(unbounded[tokens-1], windowed[tokens-1])
		assert.Greater(t, d, 1e-4, "the last token must not see the whole history")
	})

	t.Run("layer scales behave like the host reference", func(t *testing.T) {
		tr, err := newStreamingTransformer(ctx, cfg, tinyLayers(w, mimiPrefix, cfg.MimiLayers, true),
			cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF, 0, 6, 2, 10000, 1e-5)
		require.NoError(t, err)
		defer tr.Close()
		ref := newHostTransformer(w, mimiPrefix, cfg.MimiLayers, cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF, 0, 10000, 1e-5, true)

		x := randomVec(rng, 2*cfg.MimiDModel)
		dOut, err := tr.StepBatch(uploadFloats(t, ctx, x), 2)
		require.NoError(t, err)
		got := readDeviceFloats(t, ctx, dOut, 2*cfg.MimiDModel)
		for r := 0; r < 2; r++ {
			want := ref.step(t, toF64(x[r*cfg.MimiDModel:(r+1)*cfg.MimiDModel]), r)
			for i := range want {
				assert.InDelta(t, want[i], float64(got[r*cfg.MimiDModel+i]), 2e-4, "row %d channel %d", r, i)
			}
		}
	})

	t.Run("observeLayer sees every layer with the row count", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 2)
		type call struct{ layer, rows int }
		var calls []call
		tr.observeLayer = func(layer, rows int, dX backend.DevicePtr) {
			calls = append(calls, call{layer, rows})
			assert.NotNil(t, dX)
		}
		_, err := tr.StepBatch(uploadFloats(t, ctx, randomVec(rng, 2*cfg.DModel)), 2)
		require.NoError(t, err)
		assert.Equal(t, []call{{0, 2}, {1, 2}}, calls)
	})

	t.Run("output stays finite", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 2)
		dOut, err := tr.StepBatch(uploadFloats(t, ctx, randomVec(rng, 2*cfg.DModel)), 2)
		require.NoError(t, err)
		assert.True(t, allFinite(readDeviceFloats(t, ctx, dOut, 2*cfg.DModel)))
	})

	t.Run("rejects bad row counts", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 8, 2)
		_, err := tr.StepBatch(nil, 0)
		assert.ErrorContains(t, err, "at least one row")
		_, err = tr.StepBatch(nil, -1)
		assert.ErrorContains(t, err, "at least one row")
		_, err = tr.StepBatch(nil, 3)
		assert.ErrorContains(t, err, "exceeds the scratch width of 2")
	})

	t.Run("rejects a batch that would overflow the cache", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 2)
		require.NoError(t, tr.SeedKV(voice.K, voice.V, 3))
		_, err := tr.StepBatch(uploadFloats(t, ctx, randomVec(rng, 2*cfg.DModel)), 2)
		assert.ErrorContains(t, err, "would overflow at 5 positions (capacity 4)")
		assert.Equal(t, 3, tr.Pos())
	})

	t.Run("flow LM per-layer outputs match the python reference", refTransformerPerLayer)
}

// orderDriver records when the host waits for the device and when it writes to it.
type orderDriver struct {
	backend.GPUDriver
	calls []string
}

func (d *orderDriver) SynchronizeDevice() error {
	d.calls = append(d.calls, "wait")
	return d.GPUDriver.SynchronizeDevice()
}

func (d *orderDriver) MemcpyH2DAsync(dst backend.DevicePtr, src []byte, stream backend.Stream) error {
	d.calls = append(d.calls, "write")
	return d.GPUDriver.MemcpyH2DAsync(dst, src, stream)
}

// CaptureStream keeps the CPU driver's compiled execution path visible through the wrapper.
func (d *orderDriver) CaptureStream(stream backend.Stream, record func() error) (backend.CapturedGraph, error) {
	return d.GPUDriver.(backend.StreamGraphCapturer).CaptureStream(stream, record)
}

func TestStreamingTransformer_advance(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("waits for the launched steps before it rewrites the position", func(t *testing.T) {
		drv := &orderDriver{GPUDriver: ctx.Driver}
		octx := ctx
		octx.Driver = drv
		tr := newTinyFlowTransformer(t, octx, w, 0, 4, 1)
		p, err := tr.progs.Get(stepKey{rows: 1})
		require.NoError(t, err)

		drv.calls = nil
		require.NoError(t, tr.advance(p, 1))
		require.NoError(t, tr.advance(p, 1))
		assert.Equal(t, []string{"wait", "write", "wait", "write"}, drv.calls)
	})

	t.Run("moves the position on by the rows", func(t *testing.T) {
		tr := newTinyFlowTransformer(t, ctx, w, 0, 4, 2)
		p, err := tr.progs.Get(stepKey{rows: 2})
		require.NoError(t, err)
		require.NoError(t, tr.advance(p, 2))
		assert.Equal(t, 2, tr.Pos())
	})
}

func TestStreamingTransformer_Close(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("releases caches, scratch and folded weights", func(t *testing.T) {
		tr, err := newStreamingTransformer(ctx, cfg, tinyLayers(w, mimiPrefix, cfg.MimiLayers, true),
			cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF, 0, 4, 1, 10000, 1e-5)
		require.NoError(t, err)
		tr.Close()
		assert.Nil(t, tr.caches)
		assert.Nil(t, tr.owned)
		assert.Equal(t, transformerScratch{}, tr.scratch)
	})

	t.Run("is idempotent", func(t *testing.T) {
		tr, err := newStreamingTransformer(ctx, cfg, tinyLayers(w, flowPrefix, cfg.NumLayers, false),
			cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, 4, 1, cfg.MaxPeriod, 1e-5)
		require.NoError(t, err)
		tr.Close()
		assert.NotPanics(t, tr.Close)
	})

	t.Run("nil receiver", func(t *testing.T) {
		var tr *streamingTransformer
		assert.NotPanics(t, tr.Close)
	})
}

type flowLML0Ref struct {
	EmbedTok0  []float32 `json:"embed_tok0"`
	Norm1Tok0  []float32 `json:"norm1_tok0"`
	InProjTok0 []float32 `json:"inproj_tok0"`
	AttnTok0   []float32 `json:"attn_tok0"`
	Norm2Tok0  []float32 `json:"norm2_tok0"`
	Layer0Tok0 []float32 `json:"layer0_tok0"`
}

// refTransformerLayer0Stages compares layer 0 stage by stage against a Python dump.
func refTransformerLayer0Stages(t *testing.T) {
	requireE2E(t)
	const testFlowLML0Path = "../../../.cache/pocket-tts/flowlm_l0.json"
	raw, err := os.ReadFile(testFlowLML0Path)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", testFlowLML0Path, err)
	}
	var ref flowLML0Ref
	require.NoError(t, json.Unmarshal(raw, &ref))
	if _, err := os.Stat(TEST_MODEL_PATH); err != nil {
		t.Skipf("skipping: no staged checkpoint at %s", TEST_MODEL_PATH)
	}

	ctx, cleanup := newTTSTestContext(t)
	defer cleanup()

	cfg := EnglishConfig()
	w, err := LoadWeights(ctx.Driver, TEST_MODEL_PATH, cfg)
	require.NoError(t, err)
	defer w.Close()
	voice, err := LoadVoice(TEST_VOICE_DIR, DEFAULT_VOICE, cfg)
	require.NoError(t, err)

	lm, err := newFlowLM(ctx, cfg, w, 1, 200, 0)
	require.NoError(t, err)
	defer lm.Close()
	require.NoError(t, lm.SeedVoice(voice))

	drv := ctx.DriverContext()
	eng := ops.MathEngine(ctx)
	require.NotNil(t, eng)

	check := func(name string, got, want []float32, tol float64) {
		t.Helper()
		d, at := maxAbsDiff(got, want)
		assert.LessOrEqualf(t, d, tol, "%s: max|diff| %g at %d (got %g want %g)", name, d, at, got[at], want[at])
	}

	require.NoError(t, gengine.EagerEmbeddingLookup(drv, eng, lm.dEmbedTable, lm.dTok, 713, cfg.DModel, backend.QUANT_FP_32, 1.0))
	check("embedding", readDeviceFloats(t, ctx, lm.dTok, cfg.DModel), ref.EmbedTok0, 1e-6)

	layer := lm.tr.layers[0]
	s := lm.tr.scratch
	require.NoError(t, ctx.Driver.MemcpyD2D(s.dX, 0, lm.dTok, 0, int64(cfg.DModel)*4))

	require.NoError(t, gengine.EagerLayerNorm(drv, eng, layer.norm1W, layer.norm1B, s.dX, s.dNorm, 1, cfg.DModel, 1e-5))
	check("norm1", readDeviceFloats(t, ctx, s.dNorm, cfg.DModel), ref.Norm1Tok0, 1e-5)

	dQKV, err := ctx.AllocBuf(int64(3*cfg.DModel) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dQKV)
	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, layer.inProjW, dQKV, 1, 3*cfg.DModel, cfg.DModel, false, true))
	check("in_proj", readDeviceFloats(t, ctx, dQKV, 3*cfg.DModel), ref.InProjTok0, 2e-4)

	rowBytes := int64(cfg.DModel*cfg.DModel) * 4
	fused := readDeviceFloats(t, ctx, dQKV, 3*cfg.DModel)
	for i, part := range []struct {
		name string
		w    backend.DevicePtr
	}{
		{"q", layer.inProjW.Offset(0, rowBytes)},
		{"k", layer.inProjW.Offset(rowBytes, rowBytes)},
		{"v", layer.inProjW.Offset(2*rowBytes, rowBytes)},
	} {
		dPart, err := ctx.AllocBuf(int64(cfg.DModel) * 4)
		require.NoError(t, err)
		require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, part.w, dPart, 1, cfg.DModel, cfg.DModel, false, true))
		check(fmt.Sprintf("in_proj slice %s", part.name),
			readDeviceFloats(t, ctx, dPart, cfg.DModel),
			fused[i*cfg.DModel:(i+1)*cfg.DModel], 1e-5)
		ctx.FreeBuf(dPart)
	}

	if probe, err := os.ReadFile("../../../.cache/pocket-tts/voice_probe.json"); err == nil {
		var vp struct {
			KFirst6 []float32 `json:"k_first6"`
			VFirst6 []float32 `json:"v_first6"`
		}
		require.NoError(t, json.Unmarshal(probe, &vp))
		check("voice layer0 K[pos0,head0]", voice.K[0][:6], vp.KFirst6, 1e-6)
		check("voice layer0 V[pos0,head0]", voice.V[0][:6], vp.VFirst6, 1e-6)
	}

	require.NoError(t, ctx.Driver.MemcpyD2D(s.dX, 0, lm.dTok, 0, int64(cfg.DModel)*4))
	require.NoError(t, gengine.EagerLayerNorm(drv, eng, layer.norm1W, layer.norm1B, s.dX, s.dNorm, 1, cfg.DModel, 1e-5))

	pos := voice.PrefixLen
	posBytes := int64(pos*cfg.NumHeads*cfg.HeadDim()) * 4
	slotBytes := int64(cfg.NumHeads*cfg.HeadDim()) * 4
	dKSlot := lm.tr.caches[0].dK.Offset(posBytes, slotBytes)
	dVSlot := lm.tr.caches[0].dV.Offset(posBytes, slotBytes)

	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, layer.inProjW.Offset(0, rowBytes), s.dQ, 1, cfg.DModel, cfg.DModel, false, true))
	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, layer.inProjW.Offset(rowBytes, rowBytes), dKSlot, 1, cfg.DModel, cfg.DModel, false, true))
	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, layer.inProjW.Offset(2*rowBytes, rowBytes), dVSlot, 1, cfg.DModel, cfg.DModel, false, true))
	require.NoError(t, gengine.EagerRoPEInterleavedBatched(drv, eng, s.dQ, dKSlot, 1, cfg.NumHeads, cfg.NumHeads, cfg.HeadDim(), pos, cfg.MaxPeriod))
	require.NoError(t, eng.CachedSelfAttention(drv, s.dQ, lm.tr.caches[0].dK, lm.tr.caches[0].dV, s.dAttn,
		cfg.NumHeads, cfg.HeadDim(), lm.tr.capacity, pos+1, 0, ops.AttentionScale(cfg.HeadDim())))
	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dAttn, layer.outProjW, s.dProj, 1, cfg.DModel, cfg.DModel, false, true))
	check("self_attn output", readDeviceFloats(t, ctx, s.dProj, cfg.DModel), ref.AttnTok0, 2e-4)

	require.NoError(t, gengine.EagerResidualAdd(drv, eng, s.dX, s.dProj, cfg.DModel))
	require.NoError(t, gengine.EagerLayerNorm(drv, eng, layer.norm2W, layer.norm2B, s.dX, s.dNorm, 1, cfg.DModel, 1e-5))
	check("norm2", readDeviceFloats(t, ctx, s.dNorm, cfg.DModel), ref.Norm2Tok0, 1e-5)

	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dNorm, layer.linear1W, s.dFF, 1, cfg.FFDim, cfg.DModel, false, true))
	require.NoError(t, gengine.EagerGELUTanh(drv, eng, s.dFF, s.dFFAct, cfg.FFDim))
	require.NoError(t, gengine.EagerMatMul(drv, eng, s.dFFAct, layer.linear2W, s.dProj, 1, cfg.DModel, cfg.FFDim, false, true))
	require.NoError(t, gengine.EagerResidualAdd(drv, eng, s.dX, s.dProj, cfg.DModel))
	check("layer 0 output", readDeviceFloats(t, ctx, s.dX, cfg.DModel), ref.Layer0Tok0, 2e-4)

	require.NoError(t, ctx.Driver.MemcpyD2D(s.dX, 0, lm.dTok, 0, int64(cfg.DModel)*4))
	dOut, err := lm.tr.Step(lm.dTok)
	require.NoError(t, err)
	_ = dOut
	got := readDeviceFloats(t, ctx, s.dX, cfg.DModel)
	var maxGot float64
	for _, v := range got {
		if av := float64(v); av > maxGot {
			maxGot = av
		} else if -av > maxGot {
			maxGot = -av
		}
	}
	t.Logf("six-layer output |max| = %g (layer 0 alone is %g in the reference)", maxGot, absMax(ref.Layer0Tok0))
}

// refTransformerPerLayer compares every layer of the flow LM against a Python dump.
func refTransformerPerLayer(t *testing.T) {
	requireE2E(t)
	ref := loadLayersRef(t)
	if _, err := os.Stat(TEST_MODEL_PATH); err != nil {
		t.Skipf("skipping: no staged checkpoint at %s", TEST_MODEL_PATH)
	}
	tokens := []int32{713, 262, 265, 1115, 261, 317, 823, 263}

	ctx, cleanup := newTTSTestContext(t)
	defer cleanup()

	cfg := EnglishConfig()
	w, err := LoadWeights(ctx.Driver, TEST_MODEL_PATH, cfg)
	require.NoError(t, err)
	defer w.Close()
	voice, err := LoadVoice(TEST_VOICE_DIR, DEFAULT_VOICE, cfg)
	require.NoError(t, err)

	lm, err := newFlowLM(ctx, cfg, w, 1, 200, 0)
	require.NoError(t, err)
	defer lm.Close()
	require.NoError(t, lm.SeedVoice(voice))

	drv := ctx.DriverContext()
	eng := ops.MathEngine(ctx)
	require.NoError(t, gengine.EagerEmbeddingLookup(drv, eng, lm.dEmbedTable, lm.dTok, int(tokens[0]), cfg.DModel, backend.QUANT_FP_32, 1.0))
	gotEmb := readDeviceFloats(t, ctx, lm.dTok, cfg.DModel)
	d, at := maxAbsDiff(gotEmb, ref.EmbedTok0)
	require.LessOrEqualf(t, d, 1e-5, "embedding of token %d: max|diff| %g at %d (got %g want %g)",
		tokens[0], d, at, gotEmb[at], ref.EmbedTok0[at])

	perLayer := make([][]float32, cfg.NumLayers)
	lm.tr.observeLayer = func(l, rows int, dX backend.DevicePtr) {
		rowBytes := int64(cfg.DModel) * 4
		last := dX.Offset(int64(rows-1)*rowBytes, rowBytes)
		perLayer[l] = readDeviceFloats(t, ctx, last, cfg.DModel)
	}
	require.NoError(t, lm.Prompt(tokens))
	lm.tr.observeLayer = nil

	for i := 0; i < cfg.NumLayers; i++ {
		want := ref.layer(i)
		if want == nil || perLayer[i] == nil {
			continue
		}
		d, at := maxAbsDiff(perLayer[i], want)
		assert.LessOrEqualf(t, d, 2e-3, "layer %d output: max|diff| %g at %d (got %g want %g)",
			i, d, at, perLayer[i][at], want[at])
		t.Logf("layer %d: max|diff| = %g  (|got|max=%g |want|max=%g)", i, d, absMax(perLayer[i]), absMax(want))
	}
}
