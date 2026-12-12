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

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
)

// --- host reference ------------------------------------------------------

// hostFlowHead is a float64 re-implementation of the flow head
// (SimpleMLPAdaLN) used as the oracle for the device implementation.
type hostFlowHead struct {
	t     *testing.T
	cfg   Config
	w     *Weights
	steps int
}

func (h *hostFlowHead) get(name string) []float64 {
	h.t.Helper()
	v, err := h.w.HostTensor("flow_lm.flow_net." + name)
	require.NoError(h.t, err)
	return toF64(v)
}

func hostSiLU(x float64) float64 { return x / (1 + math.Exp(-x)) }

func hostAdd(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func hostLinear(w, b []float64, rows, cols int, x []float64) []float64 {
	out := hostMatVec(w, rows, cols, x)
	if b != nil {
		out = hostAdd(out, b)
	}
	return out
}

func hostMap(x []float64, f func(float64) float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = f(v)
	}
	return out
}

// timeSum is the averaged timestep conditioning of decode step `step`.
func (h *hostFlowHead) timeSum(step int) []float64 {
	F, half := h.cfg.FlowDim, h.cfg.FreqEmbDim/2
	times := []float64{
		float64(float32(step) / float32(h.steps)),
		float64(float32(step+1) / float32(h.steps)),
	}
	sum := make([]float64, F)
	for c := 0; c < h.cfg.TimeConds; c++ {
		freqs := h.get(fmt.Sprintf("time_embed.%d.freqs", c))
		emb := make([]float64, h.cfg.FreqEmbDim)
		for i := 0; i < half; i++ {
			emb[i] = math.Cos(times[c] * freqs[i])
			emb[half+i] = math.Sin(times[c] * freqs[i])
		}
		p := fmt.Sprintf("time_embed.%d.mlp.", c)
		hid := hostLinear(h.get(p+"0.weight"), h.get(p+"0.bias"), F, h.cfg.FreqEmbDim, emb)
		hid = hostMap(hid, hostSiLU)
		hid = hostLinear(h.get(p+"2.weight"), h.get(p+"2.bias"), F, F, hid)
		alpha := h.get(p + "3.alpha")
		var mean float64
		for _, v := range hid {
			mean += v
		}
		mean /= float64(F)
		var ss float64
		for _, v := range hid {
			ss += (v - mean) * (v - mean)
		}
		inv := 1 / math.Sqrt(ss/float64(F-1)+1e-5)
		for i := range sum {
			sum[i] += hid[i] * alpha[i] * inv / float64(h.cfg.TimeConds)
		}
	}
	return sum
}

func (h *hostFlowHead) decode(cond, noise []float64) []float64 {
	F, L, D := h.cfg.FlowDim, h.cfg.LatentDim, h.cfg.DModel
	cur := append([]float64(nil), noise...)
	ones, zeros := make([]float64, F), make([]float64, F)
	for i := range ones {
		ones[i] = 1
	}
	modulate := func(x, scale, shift []float64) []float64 {
		out := make([]float64, len(x))
		for i := range x {
			out[i] = x[i]*(1+scale[i]) + shift[i]
		}
		return out
	}
	for step := 0; step < h.steps; step++ {
		y := hostLinear(h.get("cond_embed.weight"), h.get("cond_embed.bias"), F, D, cond)
		y = hostAdd(y, h.timeSum(step))
		sy := hostMap(y, hostSiLU)
		x := hostLinear(h.get("input_proj.weight"), h.get("input_proj.bias"), F, L, cur)
		for b := 0; b < h.cfg.FlowDepth; b++ {
			p := fmt.Sprintf("res_blocks.%d.", b)
			mod := hostLinear(h.get(p+"adaLN_modulation.1.weight"), h.get(p+"adaLN_modulation.1.bias"), 3*F, F, sy)
			shift, scale, gate := mod[:F], mod[F:2*F], mod[2*F:]
			hn := hostLayerNorm(x, h.get(p+"in_ln.weight"), h.get(p+"in_ln.bias"), 1e-6)
			mid := hostLinear(h.get(p+"mlp.0.weight"), h.get(p+"mlp.0.bias"), F, F, modulate(hn, scale, shift))
			mid = hostMap(mid, hostSiLU)
			mid = hostLinear(h.get(p+"mlp.2.weight"), h.get(p+"mlp.2.bias"), F, F, mid)
			for i := range x {
				x[i] += mid[i] * gate[i]
			}
		}
		mod := hostLinear(h.get("final_layer.adaLN_modulation.1.weight"), h.get("final_layer.adaLN_modulation.1.bias"), 2*F, F, sy)
		hn := hostLayerNorm(x, ones, zeros, 1e-6)
		out := hostLinear(h.get("final_layer.linear.weight"), h.get("final_layer.linear.bias"), L, F, modulate(hn, mod[F:], mod[:F]))
		for i := range cur {
			cur[i] += out[i] / float64(h.steps)
		}
	}
	return cur
}

// --- fixtures ------------------------------------------------------------

// weightsMinus copies w without the named tensors (shapes and host copies
// follow), bypassing LoadWeights' validation so the constructors' own
// missing-tensor checks can be reached.
func weightsMinus(w *Weights, names ...string) *Weights {
	out := &Weights{
		drv:     w.drv,
		tensors: map[string]backend.DevicePtr{},
		shapes:  map[string][]int64{},
		host:    map[string][]float32{},
	}
	for k, v := range w.tensors {
		out.tensors[k] = v
	}
	for k, v := range w.shapes {
		out.shapes[k] = v
	}
	for k, v := range w.host {
		out.host[k] = v
	}
	for _, n := range names {
		delete(out.tensors, n)
		delete(out.shapes, n)
		delete(out.host, n)
	}
	return out
}

func newTinyFlowHead(t *testing.T, ctx core.GPUContext, w *Weights, steps int) *flowHead {
	t.Helper()
	head, err := newFlowHead(ctx, tinyConfig(), w, steps)
	require.NoError(t, err)
	t.Cleanup(head.Close)
	return head
}

func engineOf(t *testing.T, ctx core.GPUContext) backend.MathEngine {
	t.Helper()
	eng := ops.MathEngine(ctx)
	require.NotNil(t, eng)
	return eng
}

// --- tests ---------------------------------------------------------------

func Test_newFlowHead(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("one time sum per decode step", func(t *testing.T) {
		for _, steps := range []int{1, 2, 4} {
			head := newTinyFlowHead(t, ctx, w, steps)
			assert.Len(t, head.timeSum, steps)
			assert.Len(t, head.blocks, cfg.FlowDepth)
			assert.NotNil(t, head.final.linearW)
			assert.NotNil(t, head.condEmbedB)
		}
	})

	t.Run("a single time condition", func(t *testing.T) {
		one := cfg
		one.TimeConds = 1
		head, err := newFlowHead(ctx, one, w, 2)
		require.NoError(t, err)
		defer head.Close()
		assert.Len(t, head.timeSum, 2)
	})

	t.Run("decode steps below one are rejected", func(t *testing.T) {
		for _, steps := range []int{0, -3} {
			head, err := newFlowHead(ctx, cfg, w, steps)
			assert.ErrorContains(t, err, "at least one step")
			assert.Nil(t, head)
		}
	})

	missing := []struct {
		name, tensor, wantErr string
	}{
		{"cond embed", "flow_lm.flow_net.cond_embed.weight", "missing flow head projections"},
		{"input projection", "flow_lm.flow_net.input_proj.weight", "missing flow head projections"},
		{"block modulation", "flow_lm.flow_net.res_blocks.1.adaLN_modulation.1.weight", "missing flow head block 1"},
		{"block norm", "flow_lm.flow_net.res_blocks.0.in_ln.weight", "missing flow head block 0"},
		{"block mlp0", "flow_lm.flow_net.res_blocks.0.mlp.0.weight", "missing flow head block 0"},
		{"block mlp2", "flow_lm.flow_net.res_blocks.1.mlp.2.weight", "missing flow head block 1"},
		{"final modulation", "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight", "missing the flow head final layer"},
		{"final linear", "flow_lm.flow_net.final_layer.linear.weight", "missing the flow head final layer"},
		{"timestep frequencies", "flow_lm.flow_net.time_embed.1.freqs", "missing flow_lm.flow_net.time_embed.1.freqs"},
	}
	for _, tt := range missing {
		t.Run("missing "+tt.name, func(t *testing.T) {
			head, err := newFlowHead(ctx, cfg, weightsMinus(w, tt.tensor), 1)
			assert.ErrorContains(t, err, tt.wantErr)
			assert.Nil(t, head)
		})
	}

	t.Run("optional biases may be absent", func(t *testing.T) {
		head, err := newFlowHead(ctx, cfg, weightsMinus(w,
			"flow_lm.flow_net.cond_embed.bias", "flow_lm.flow_net.input_proj.bias",
			"flow_lm.flow_net.final_layer.linear.bias"), 1)
		require.NoError(t, err)
		defer head.Close()
		assert.Nil(t, head.condEmbedB)
	})

	t.Run("scratch allocation failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		head, err := newFlowHead(core.GPUContext{Driver: drv}, cfg, w, 1)
		assert.ErrorContains(t, err, "allocating flow head scratch")
		assert.Nil(t, head)
	})

	t.Run("more time conditions than timesteps must be an error, not a panic", func(t *testing.T) {
		three := cfg
		three.TimeConds = 3
		path := writeTinyCheckpoint(t, t.TempDir(), three)
		w3, err := LoadWeights(ctx.Driver, path, three)
		require.NoError(t, err)
		defer w3.Close()

		head, err := newFlowHead(ctx, three, w3, 1)
		assert.ErrorContains(t, err, "not supported")
		assert.Nil(t, head)
	})

	t.Run("zero time conditions are not supported", func(t *testing.T) {
		none := cfg
		none.TimeConds = 0
		head, err := newFlowHead(ctx, none, w, 1)
		assert.ErrorContains(t, err, "0 time conditions is not supported")
		assert.Nil(t, head)
	})
}

func TestFlowHead_allocScratch(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)

	t.Run("sizes and constants", func(t *testing.T) {
		f := &flowHead{ctx: ctx, cfg: cfg}
		require.NoError(t, f.allocScratch())
		d := int64(cfg.FlowDim) * 4
		assert.Equal(t, d, f.scratch.dY.Size())
		assert.Equal(t, 3*d, f.scratch.dMod.Size())
		assert.Equal(t, int64(cfg.LatentDim)*4, f.scratch.dCur.Size())
		assert.Equal(t, int64(cfg.LatentDim)*4, f.scratch.dStep.Size())
		ones := readDeviceFloats(t, ctx, f.dOnes, cfg.FlowDim)
		zeros := readDeviceFloats(t, ctx, f.dZeros, cfg.FlowDim)
		for i := range ones {
			assert.Equal(t, float32(1), ones[i])
			assert.Equal(t, float32(0), zeros[i])
		}
		f.Close()
	})

	t.Run("allocation failure part-way", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).RunAndReturn(ctx.Driver.Alloc).Times(3)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		f := &flowHead{ctx: core.GPUContext{Driver: drv}, cfg: cfg}
		err := f.allocScratch()
		assert.ErrorContains(t, err, "allocating flow head scratch")
		assert.ErrorContains(t, err, "out of memory")
	})

	t.Run("upload failures", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			failOnce int
			wantErr  string
		}{{"ones", 0, "uploading flow head ones"}, {"zeros", 1, "uploading flow head zeros"}} {
			t.Run(tc.name, func(t *testing.T) {
				drv := mocks.NewMockGPUDriver(t)
				drv.EXPECT().Alloc(mock.Anything).RunAndReturn(ctx.Driver.Alloc)
				call := 0
				drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(func(dst backend.DevicePtr, src []byte) error {
					defer func() { call++ }()
					if call == tc.failOnce {
						return errors.New("bus error")
					}
					return ctx.Driver.MemcpyH2D(dst, src)
				})
				f := &flowHead{ctx: core.GPUContext{Driver: drv}, cfg: cfg}
				assert.ErrorContains(t, f.allocScratch(), tc.wantErr)
			})
		}
	})
}

func TestFlowHead_precomputeTimeSums(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	for _, steps := range []int{1, 3} {
		t.Run(fmt.Sprintf("matches the host reference for %d steps", steps), func(t *testing.T) {
			head := newTinyFlowHead(t, ctx, w, steps)
			ref := &hostFlowHead{t: t, cfg: cfg, w: w, steps: steps}
			require.Len(t, head.timeSum, steps)
			for s := 0; s < steps; s++ {
				got := readDeviceFloats(t, ctx, head.timeSum[s], cfg.FlowDim)
				want := ref.timeSum(s)
				for i := range want {
					assert.InDelta(t, want[i], float64(got[i]), 1e-4, "step %d channel %d", s, i)
				}
			}
		})
	}

	t.Run("later steps differ from the first", func(t *testing.T) {
		head := newTinyFlowHead(t, ctx, w, 2)
		a := readDeviceFloats(t, ctx, head.timeSum[0], cfg.FlowDim)
		b := readDeviceFloats(t, ctx, head.timeSum[1], cfg.FlowDim)
		d, _ := maxAbsDiff(a, b)
		assert.Greater(t, d, 1e-4)
	})

	t.Run("a single condition uses only the first timestep", func(t *testing.T) {
		one := cfg
		one.TimeConds = 1
		head, err := newFlowHead(ctx, one, w, 1)
		require.NoError(t, err)
		defer head.Close()
		ref := &hostFlowHead{t: t, cfg: one, w: w, steps: 1}
		got := readDeviceFloats(t, ctx, head.timeSum[0], cfg.FlowDim)
		for i, want := range ref.timeSum(0) {
			assert.InDelta(t, want, float64(got[i]), 1e-4)
		}
	})

	t.Run("wrong frequency table length", func(t *testing.T) {
		bad := weightsMinus(w)
		bad.host["flow_lm.flow_net.time_embed.0.freqs"] = []float32{1}
		f := &flowHead{ctx: ctx, cfg: cfg}
		assert.ErrorContains(t, f.precomputeTimeSums(bad, 1), "has 1 values, want 2")
	})

	t.Run("no math engine", func(t *testing.T) {
		f := &flowHead{ctx: core.GPUContext{}, cfg: cfg}
		assert.ErrorContains(t, f.precomputeTimeSums(w, 1), "no MathEngine available")
	})
}

func TestFlowHead_linear(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	head := newTinyFlowHead(t, ctx, w, 1)
	rng := rand.New(rand.NewSource(4))
	drv := ctx.DriverContext()
	eng := engineOf(t, ctx)

	weight, err := w.HostTensor("flow_lm.flow_net.cond_embed.weight")
	require.NoError(t, err)
	bias, err := w.HostTensor("flow_lm.flow_net.cond_embed.bias")
	require.NoError(t, err)
	x := randomVec(rng, cfg.DModel)

	t.Run("with bias", func(t *testing.T) {
		dOut := uploadFloats(t, ctx, make([]float32, cfg.FlowDim))
		require.NoError(t, head.linear(drv, eng, uploadFloats(t, ctx, x), head.condEmbedW, head.condEmbedB, dOut, cfg.FlowDim, cfg.DModel))
		want := hostLinear(toF64(weight), toF64(bias), cfg.FlowDim, cfg.DModel, toF64(x))
		got := readDeviceFloats(t, ctx, dOut, cfg.FlowDim)
		for i := range want {
			assert.InDelta(t, want[i], float64(got[i]), 1e-4)
		}
	})

	t.Run("without bias", func(t *testing.T) {
		dOut := uploadFloats(t, ctx, make([]float32, cfg.FlowDim))
		require.NoError(t, head.linear(drv, eng, uploadFloats(t, ctx, x), head.condEmbedW, nil, dOut, cfg.FlowDim, cfg.DModel))
		want := hostLinear(toF64(weight), nil, cfg.FlowDim, cfg.DModel, toF64(x))
		got := readDeviceFloats(t, ctx, dOut, cfg.FlowDim)
		for i := range want {
			assert.InDelta(t, want[i], float64(got[i]), 1e-4)
		}
	})

	t.Run("missing weight", func(t *testing.T) {
		assert.ErrorContains(t, head.linear(drv, eng, nil, nil, nil, nil, 4, 4), "has no weight")
	})
}

func TestFlowHead_modulate(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	head := newTinyFlowHead(t, ctx, w, 1)
	drv := ctx.DriverContext()
	eng := engineOf(t, ctx)

	t.Run("computes x*(1+scale)+shift", func(t *testing.T) {
		x := []float32{1, -2, 3, 0.5}
		scale := []float32{0, 1, -0.5, 2}
		shift := []float32{0.1, 0.2, 0.3, 0.4}
		dOut := uploadFloats(t, ctx, make([]float32, 4))
		require.NoError(t, head.modulate(drv, eng, uploadFloats(t, ctx, x), uploadFloats(t, ctx, scale), uploadFloats(t, ctx, shift), dOut, 4))
		got := readDeviceFloats(t, ctx, dOut, 4)
		for i := range x {
			assert.InDelta(t, x[i]*(1+scale[i])+shift[i], got[i], 1e-6)
		}
	})

	t.Run("zero scale and shift is the identity", func(t *testing.T) {
		x := []float32{4, 5, 6}
		dOut := uploadFloats(t, ctx, make([]float32, 3))
		require.NoError(t, head.modulate(drv, eng, uploadFloats(t, ctx, x), uploadFloats(t, ctx, make([]float32, 3)), uploadFloats(t, ctx, make([]float32, 3)), dOut, 3))
		assert.Equal(t, x, readDeviceFloats(t, ctx, dOut, 3))
	})
}

func TestFlowHead_Decode(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	rng := rand.New(rand.NewSource(6))

	for _, steps := range []int{1, 2, 3} {
		t.Run(fmt.Sprintf("matches the host reference with %d steps", steps), func(t *testing.T) {
			head := newTinyFlowHead(t, ctx, w, steps)
			cond := randomVec(rng, cfg.DModel)
			noise := randomVec(rng, cfg.LatentDim)
			dOut, err := head.Decode(uploadFloats(t, ctx, cond), uploadFloats(t, ctx, noise))
			require.NoError(t, err)
			got := readDeviceFloats(t, ctx, dOut, cfg.LatentDim)

			ref := &hostFlowHead{t: t, cfg: cfg, w: w, steps: steps}
			want := ref.decode(toF64(cond), toF64(noise))
			for i := range want {
				assert.InDelta(t, want[i], float64(got[i]), 2e-4, "channel %d", i)
			}
		})
	}

	t.Run("is deterministic and leaves the noise untouched", func(t *testing.T) {
		head := newTinyFlowHead(t, ctx, w, 1)
		cond := uploadFloats(t, ctx, randomVec(rng, cfg.DModel))
		noiseVals := randomVec(rng, cfg.LatentDim)
		noise := uploadFloats(t, ctx, noiseVals)
		o1, err := head.Decode(cond, noise)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, o1, cfg.LatentDim)
		o2, err := head.Decode(cond, noise)
		require.NoError(t, err)
		assert.Equal(t, first, readDeviceFloats(t, ctx, o2, cfg.LatentDim))
		assert.Equal(t, noiseVals, readDeviceFloats(t, ctx, noise, cfg.LatentDim))
	})

	t.Run("the conditioning changes the latent", func(t *testing.T) {
		head := newTinyFlowHead(t, ctx, w, 1)
		noise := uploadFloats(t, ctx, make([]float32, cfg.LatentDim))
		o1, err := head.Decode(uploadFloats(t, ctx, randomVec(rng, cfg.DModel)), noise)
		require.NoError(t, err)
		a := readDeviceFloats(t, ctx, o1, cfg.LatentDim)
		o2, err := head.Decode(uploadFloats(t, ctx, randomVec(rng, cfg.DModel)), noise)
		require.NoError(t, err)
		b := readDeviceFloats(t, ctx, o2, cfg.LatentDim)
		d, _ := maxAbsDiff(a, b)
		assert.Greater(t, d, 1e-4)
		assert.True(t, allFinite(a) && allFinite(b))
	})

	t.Run("no math engine", func(t *testing.T) {
		head := newTinyFlowHead(t, ctx, w, 1)
		head.ctx = core.GPUContext{}
		_, err := head.Decode(nil, nil)
		assert.ErrorContains(t, err, "no MathEngine available")
	})

	t.Run("matches the python reference", refFlowHeadMatchesPython)
}

func TestFlowHead_Close(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("releases everything", func(t *testing.T) {
		head, err := newFlowHead(ctx, cfg, w, 2)
		require.NoError(t, err)
		head.Close()
		assert.Nil(t, head.timeSum)
		assert.Nil(t, head.dOnes)
		assert.Nil(t, head.dZeros)
		assert.Equal(t, flowHeadScratch{}, head.scratch)
	})

	t.Run("is idempotent", func(t *testing.T) {
		head, err := newFlowHead(ctx, cfg, w, 1)
		require.NoError(t, err)
		head.Close()
		assert.NotPanics(t, head.Close)
	})

	t.Run("nil receiver", func(t *testing.T) {
		var head *flowHead
		assert.NotPanics(t, head.Close)
	})
}

type flowLMLayersRef struct {
	EmbedTok0    []float32 `json:"embed_tok0"`
	EmbedTokLast []float32 `json:"embed_tok_last"`
	Layer0       []float32 `json:"prompt_layer0_last"`
	Layer1       []float32 `json:"prompt_layer1_last"`
	Layer2       []float32 `json:"prompt_layer2_last"`
	Layer3       []float32 `json:"prompt_layer3_last"`
	Layer4       []float32 `json:"prompt_layer4_last"`
	Layer5       []float32 `json:"prompt_layer5_last"`

	FlowCondInput []float32 `json:"flow_cond_input"`
	FlowDir       []float32 `json:"flow_dir"`
	TimeEmbedSum  []float32 `json:"time_embed_sum"`
}

func (r flowLMLayersRef) layer(i int) []float32 {
	switch i {
	case 0:
		return r.Layer0
	case 1:
		return r.Layer1
	case 2:
		return r.Layer2
	case 3:
		return r.Layer3
	case 4:
		return r.Layer4
	case 5:
		return r.Layer5
	}
	return nil
}

func loadLayersRef(t *testing.T) flowLMLayersRef {
	const testFlowLMLayersPath = "../../../.cache/pocket-tts/flowlm_layers.json"
	t.Helper()
	raw, err := os.ReadFile(testFlowLMLayersPath)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", testFlowLMLayersPath, err)
	}
	var ref flowLMLayersRef
	require.NoError(t, json.Unmarshal(raw, &ref))
	return ref
}

// refFlowHeadMatchesPython compares the flow head against a Python dump.
func refFlowHeadMatchesPython(t *testing.T) {
	requireE2E(t)
	ref := loadLayersRef(t)
	if _, err := os.Stat(TEST_MODEL_PATH); err != nil {
		t.Skipf("skipping: no staged checkpoint at %s", TEST_MODEL_PATH)
	}
	ctx, cleanup := newTTSTestContext(t)
	defer cleanup()

	cfg := EnglishConfig()
	w, err := LoadWeights(ctx.Driver, TEST_MODEL_PATH, cfg)
	require.NoError(t, err)
	defer w.Close()

	head, err := newFlowHead(ctx, cfg, w, 1)
	require.NoError(t, err)
	defer head.Close()

	gotTime := readDeviceFloats(t, ctx, head.timeSum[0], cfg.FlowDim)
	d, at := maxAbsDiff(gotTime, ref.TimeEmbedSum)
	assert.LessOrEqualf(t, d, 1e-4, "timestep conditioning: max|diff| %g at %d (got %g want %g)",
		d, at, gotTime[at], ref.TimeEmbedSum[at])

	dCond, err := ctx.AllocBuf(int64(cfg.DModel) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dCond)
	require.NoError(t, ctx.Driver.MemcpyH2D(dCond, f32Bytes(ref.FlowCondInput)))

	dNoise, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dNoise)
	require.NoError(t, ctx.Driver.MemcpyH2D(dNoise, f32Bytes(make([]float32, cfg.LatentDim))))

	dOut, err := head.Decode(dCond, dNoise)
	require.NoError(t, err)
	got := readDeviceFloats(t, ctx, dOut, cfg.LatentDim)

	d, at = maxAbsDiff(got, ref.FlowDir)
	assert.LessOrEqualf(t, d, 1e-3, "flow head output: max|diff| %g at %d (got %g want %g)",
		d, at, got[at], ref.FlowDir[at])
}
