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

const (
	TEST_MIMI_REF_PATH = "../../../.cache/pocket-tts/mimi_ref.json"
)

// mimiRef is a streaming decode of synthetic latents, dumped from the
// real implementation. Synthetic rather than flow-LM-produced on purpose:
// it isolates the codec, so a failure here cannot be blamed on anything
// upstream.
type mimiRef struct {
	Latents [][]float32 `json:"latents"`
	EmbMean []float32   `json:"emb_mean"`
	EmbStd  []float32   `json:"emb_std"`
	Frames  [][]float32 `json:"frames"`
}

// --- host reference ------------------------------------------------------

// chanSeq is a channel-major sequence: [channel][time].
type chanSeq [][]float64

func hostELU(x float64) float64 {
	if x > 0 {
		return x
	}
	return math.Exp(x) - 1
}

func (s chanSeq) mapped(f func(float64) float64) chanSeq {
	out := make(chanSeq, len(s))
	for c := range s {
		out[c] = hostMap(s[c], f)
	}
	return out
}

func (s chanSeq) concat(o chanSeq) chanSeq {
	out := make(chanSeq, len(s))
	for c := range s {
		out[c] = append(append([]float64(nil), s[c]...), o[c]...)
	}
	return out
}

func (s chanSeq) slice(from, to int) chanSeq {
	out := make(chanSeq, len(s))
	for c := range s {
		out[c] = append([]float64(nil), s[c][from:to]...)
	}
	return out
}

func (s chanSeq) flat() []float32 {
	var out []float32
	for _, ch := range s {
		for _, v := range ch {
			out = append(out, float32(v))
		}
	}
	return out
}

func chanSeqFromFlat(v []float32, ch, t int) chanSeq {
	out := make(chanSeq, ch)
	for c := range out {
		out[c] = toF64(v[c*t : (c+1)*t])
	}
	return out
}

// hostConv1D is a grouped, dilated, strided 1-D convolution with `pad`
// zeros on the left. Weights are [outCh, inCh/groups, kernel].
func hostConv1D(w, b []float64, x chanSeq, outCh, kernel, stride, dil, groups, pad int) chanSeq {
	inCh, T := len(x), len(x[0])
	ipg, opg := inCh/groups, outCh/groups
	padded := make(chanSeq, inCh)
	for c := range padded {
		padded[c] = append(make([]float64, pad), x[c]...)
	}
	outT := (pad+T-(kernel-1)*dil-1)/stride + 1
	out := make(chanSeq, outCh)
	for o := range out {
		out[o] = make([]float64, outT)
		g := o / opg
		for t := 0; t < outT; t++ {
			acc := 0.0
			if len(b) > 0 {
				acc = b[o]
			}
			for il := 0; il < ipg; il++ {
				for k := 0; k < kernel; k++ {
					acc += w[(o*ipg+il)*kernel+k] * padded[g*ipg+il][t*stride+k*dil]
				}
			}
			out[o][t] = acc
		}
	}
	return out
}

// hostConvTr is a grouped transposed convolution with the bias added at
// every output position. Weights are [inCh, outCh/groups, kernel].
func hostConvTr(w, b []float64, x chanSeq, outCh, kernel, stride, groups int) chanSeq {
	inCh, T := len(x), len(x[0])
	ipg, opg := inCh/groups, outCh/groups
	fullT := (T-1)*stride + kernel
	out := make(chanSeq, outCh)
	for o := range out {
		out[o] = make([]float64, fullT)
		if len(b) > 0 {
			for t := range out[o] {
				out[o][t] = b[o]
			}
		}
	}
	for i := 0; i < inCh; i++ {
		g := i / ipg
		for ol := 0; ol < opg; ol++ {
			o := g*opg + ol
			for t := 0; t < T; t++ {
				for k := 0; k < kernel; k++ {
					out[o][t*stride+k] += x[i][t] * w[(i*opg+ol)*kernel+k]
				}
			}
		}
	}
	return out
}

// hostDecode runs latents (already de-normalized, one []float64 of
// LatentDim per frame) through the whole Mimi decoder as one long
// causal signal. Streaming decoding frame by frame must reproduce it.
func hostDecode(t *testing.T, w *Weights, cfg Config, latents [][]float64) chanSeq {
	t.Helper()
	get := func(name string) []float64 {
		v, err := w.HostTensor(name)
		require.NoError(t, err)
		return toF64(v)
	}
	F := len(latents)
	x := make(chanSeq, cfg.LatentDim)
	for c := range x {
		x[c] = make([]float64, F)
		for f := range latents {
			x[c][f] = latents[f][c]
		}
	}
	x = hostConv1D(get("mimi.quantizer.output_proj.weight"), nil, x, cfg.CodecDim, 1, 1, 1, 1, 0)
	x = hostConvTr(get("mimi.upsample.convtr.convtr.weight"), nil, x, cfg.CodecDim, 2*cfg.UpsampleStride, cfg.UpsampleStride, cfg.CodecDim)
	x = x.slice(0, F*cfg.UpsampleStride)

	ref := newHostTransformer(w, mimiPrefix, cfg.MimiLayers, cfg.MimiDModel, cfg.MimiHeads, cfg.MimiFF, cfg.MimiContext, 10000, 1e-5, true)
	tokens := F * cfg.UpsampleStride
	trOut := make(chanSeq, cfg.MimiDModel)
	for c := range trOut {
		trOut[c] = make([]float64, tokens)
	}
	for pos := 0; pos < tokens; pos++ {
		col := make([]float64, cfg.MimiDModel)
		for c := range col {
			col[c] = x[c][pos]
		}
		out := ref.step(t, col, pos)
		for c := range out {
			trOut[c][pos] = out[c]
		}
	}
	x = trOut

	mult := 1
	for range cfg.CodecRatios {
		mult *= 2
	}
	ch := mult * cfg.CodecFilters
	conv0 := "mimi.decoder.model.0.conv."
	x = hostConv1D(get(conv0+"weight"), get(conv0+"bias"), x, ch, cfg.CodecKernel, 1, 1, 1, cfg.CodecKernel-1)
	idx := 1
	for _, ratio := range cfg.CodecRatios {
		x = x.mapped(hostELU)
		idx++
		p := fmt.Sprintf("mimi.decoder.model.%d.convtr.", idx)
		T := len(x[0])
		x = hostConvTr(get(p+"weight"), get(p+"bias"), x, ch/2, 2*ratio, ratio, 1).slice(0, T*ratio)
		ch /= 2
		idx++
		for j := 0; j < cfg.CodecResLayers; j++ {
			dil := 1
			for d := 0; d < j; d++ {
				dil *= cfg.CodecDilBase
			}
			p1 := fmt.Sprintf("mimi.decoder.model.%d.block.1.conv.", idx)
			p3 := fmt.Sprintf("mimi.decoder.model.%d.block.3.conv.", idx)
			y := x.mapped(hostELU)
			y = hostConv1D(get(p1+"weight"), get(p1+"bias"), y, ch/cfg.CodecCompress, cfg.CodecResKernel, 1, dil, 1, (cfg.CodecResKernel-1)*dil)
			y = y.mapped(hostELU)
			y = hostConv1D(get(p3+"weight"), get(p3+"bias"), y, ch, 1, 1, 1, 1, 0)
			for c := range x {
				for i := range x[c] {
					x[c][i] += y[c][i]
				}
			}
			idx++
		}
	}
	x = x.mapped(hostELU)
	idx++
	last := fmt.Sprintf("mimi.decoder.model.%d.conv.", idx)
	return hostConv1D(get(last+"weight"), get(last+"bias"), x, cfg.CodecChannels, cfg.CodecLastKern, 1, 1, 1, cfg.CodecLastKern-1)
}

// --- fixtures ------------------------------------------------------------

func newTinyMimi(t *testing.T, ctx core.GPUContext, w *Weights, maxLatents int) *mimiDecoder {
	t.Helper()
	m, err := newMimiDecoder(ctx, tinyConfig(), w, maxLatents)
	require.NoError(t, err)
	t.Cleanup(m.Close)
	return m
}

// decodeAll feeds latents (LatentDim floats each) through dec one frame at
// a time and returns every frame's samples.
func decodeAll(t *testing.T, ctx core.GPUContext, dec *mimiDecoder, latents [][]float32) [][]float32 {
	t.Helper()
	var out [][]float32
	for _, l := range latents {
		d, n, err := dec.Decode(uploadFloats(t, ctx, l))
		require.NoError(t, err)
		out = append(out, readDeviceFloats(t, ctx, d, n))
	}
	return out
}

func randomLatents(rng *rand.Rand, frames, dim int) [][]float32 {
	out := make([][]float32, frames)
	for i := range out {
		out[i] = randomVec(rng, dim)
	}
	return out
}

type convCase struct {
	name                                       string
	inCh, outCh, kernel, stride, dil, grp, inT int
	bias                                       bool
}

var streamConvCases = []convCase{
	{"plain k3", 3, 2, 3, 1, 1, 1, 2, true},
	{"dilated", 2, 4, 3, 1, 2, 1, 3, false},
	{"pointwise has no state", 2, 2, 1, 1, 1, 1, 2, true},
	{"strided", 2, 2, 4, 2, 1, 1, 4, true},
	{"grouped", 4, 4, 3, 1, 1, 2, 2, false},
}

var streamConvTrCases = []convCase{
	{"depthwise upsample", 4, 4, 4, 2, 1, 4, 2, false},
	{"channel halving with bias", 4, 2, 4, 2, 1, 1, 3, true},
	{"kernel equals stride has no overlap", 2, 2, 2, 2, 1, 1, 2, true},
	{"long overlap", 2, 2, 6, 2, 1, 1, 2, true},
	{"grouped with bias", 4, 4, 4, 2, 1, 2, 2, true},
}

// convWeights uploads random weights (and optionally a bias) for a case.
func convWeights(t *testing.T, ctx core.GPUContext, rng *rand.Rand, tr bool, c convCase) (dW, dB backend.DevicePtr, w, b []float32) {
	t.Helper()
	var n int
	if tr {
		n = c.inCh * (c.outCh / c.grp) * c.kernel
	} else {
		n = c.outCh * (c.inCh / c.grp) * c.kernel
	}
	w = randomVec(rng, n)
	dW = uploadFloats(t, ctx, w)
	if c.bias {
		b = randomVec(rng, c.outCh)
		dB = uploadFloats(t, ctx, b)
	}
	return
}

func Test_newStreamConv(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(21))

	for _, c := range streamConvCases {
		t.Run(c.name, func(t *testing.T) {
			dW, dB, _, _ := convWeights(t, ctx, rng, false, c)
			sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
			require.NoError(t, err)
			defer sc.close(ctx)

			wantCtx := (c.kernel-1)*c.dil + 1 - c.stride
			if wantCtx < 0 {
				wantCtx = 0
			}
			assert.Equal(t, wantCtx, sc.ctxLen)
			assert.Equal(t, (wantCtx+c.inT-(c.kernel-1)*c.dil-1)/c.stride+1, sc.outT)
			if wantCtx == 0 {
				assert.Nil(t, sc.dPrev, "a convolution with no context keeps no state")
				assert.Nil(t, sc.dCat)
			} else {
				assert.Equal(t, make([]float32, c.inCh*wantCtx), readDeviceFloats(t, ctx, sc.dPrev, c.inCh*wantCtx), "state starts as silence")
				assert.EqualValues(t, c.inCh*(wantCtx+c.inT)*4, sc.dCat.Size())
			}
		})
	}

	t.Run("missing weight", func(t *testing.T) {
		sc, err := newStreamConv(ctx, nil, nil, 1, 1, 1, 1, 1, 1, 1)
		assert.ErrorContains(t, err, "missing weight")
		assert.Nil(t, sc)
	})

	t.Run("an empty input is shorter than the kernel", func(t *testing.T) {
		dW := uploadFloats(t, ctx, make([]float32, 9))
		sc, err := newStreamConv(ctx, dW, nil, 3, 1, 3, 1, 1, 1, 0)
		assert.ErrorContains(t, err, "shorter than a kernel")
		assert.Nil(t, sc)
	})

	t.Run("allocation failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		dW := uploadFloats(t, ctx, make([]float32, 18))
		sc, err := newStreamConv(core.GPUContext{Driver: drv}, dW, nil, 3, 2, 3, 1, 1, 1, 2)
		assert.ErrorContains(t, err, "out of memory")
		assert.Nil(t, sc)
	})
}

func TestStreamConv_applyInto(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(22))

	for _, c := range streamConvCases {
		t.Run("streaming equals the whole signal: "+c.name, func(t *testing.T) {
			dW, dB, w, b := convWeights(t, ctx, rng, false, c)
			sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
			require.NoError(t, err)
			defer sc.close(ctx)
			dOut := uploadFloats(t, ctx, make([]float32, c.outCh*sc.outT))

			const chunks = 3
			var input chanSeq
			for j := 0; j < chunks; j++ {
				chunk := make(chanSeq, c.inCh)
				for ch := range chunk {
					chunk[ch] = toF64(randomVec(rng, c.inT))
				}
				if input == nil {
					input = chunk
				} else {
					input = input.concat(chunk)
				}
			}
			want := hostConv1D(toF64(w), toF64(b), input, c.outCh, c.kernel, c.stride, c.dil, c.grp, sc.ctxLen)
			require.Len(t, want[0], chunks*sc.outT)

			for j := 0; j < chunks; j++ {
				dIn := uploadFloats(t, ctx, input.slice(j*c.inT, (j+1)*c.inT).flat())
				got, n, err := sc.applyInto(ctx, dIn, dOut)
				require.NoError(t, err)
				assert.Equal(t, sc.outT, n)
				assert.Equal(t, dOut, got)
				gotSeq := chanSeqFromFlat(readDeviceFloats(t, ctx, got, c.outCh*n), c.outCh, n)
				for o := 0; o < c.outCh; o++ {
					for i := 0; i < n; i++ {
						assert.InDelta(t, want[o][j*sc.outT+i], gotSeq[o][i], 2e-4, "chunk %d channel %d sample %d", j, o, i)
					}
				}
			}
		})
	}

	t.Run("state carries over between calls", func(t *testing.T) {
		c := streamConvCases[0]
		dW, dB, _, _ := convWeights(t, ctx, rng, false, c)
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		defer sc.close(ctx)
		dIn := uploadFloats(t, ctx, randomVec(rng, c.inCh*c.inT))
		dOut := uploadFloats(t, ctx, make([]float32, c.outCh*sc.outT))
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT)
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		assert.NotEqual(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT))
	})

	t.Run("a pointwise convolution is stateless", func(t *testing.T) {
		c := streamConvCases[2]
		dW, dB, _, _ := convWeights(t, ctx, rng, false, c)
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		dIn := uploadFloats(t, ctx, randomVec(rng, c.inCh*c.inT))
		dOut := uploadFloats(t, ctx, make([]float32, c.outCh*sc.outT))
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT)
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		assert.Equal(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT))
	})

	t.Run("no math engine", func(t *testing.T) {
		sc := &streamConv{}
		_, _, err := sc.applyInto(core.GPUContext{}, nil, nil)
		assert.ErrorContains(t, err, "no MathEngine available")
	})
}

func TestStreamConv_reset(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(23))

	t.Run("silences the carried context", func(t *testing.T) {
		c := streamConvCases[0]
		dW, dB, _, _ := convWeights(t, ctx, rng, false, c)
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		defer sc.close(ctx)
		dIn := uploadFloats(t, ctx, randomVec(rng, c.inCh*c.inT))
		dOut := uploadFloats(t, ctx, make([]float32, c.outCh*sc.outT))

		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT)
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		require.NotEqual(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT))

		require.NoError(t, sc.reset(ctx))
		assert.Equal(t, make([]float32, c.inCh*sc.ctxLen), readDeviceFloats(t, ctx, sc.dPrev, c.inCh*sc.ctxLen))
		_, _, err = sc.applyInto(ctx, dIn, dOut)
		require.NoError(t, err)
		assert.Equal(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*sc.outT), "after Reset the stream starts over")
	})

	t.Run("stateless convolution has nothing to reset", func(t *testing.T) {
		c := streamConvCases[2]
		dW, dB, _, _ := convWeights(t, ctx, rng, false, c)
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		assert.NoError(t, sc.reset(ctx))
	})
}

func TestStreamConv_close(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(24))
	c := streamConvCases[0]
	dW, dB, _, _ := convWeights(t, ctx, rng, false, c)

	t.Run("drops the state buffers but not the weights", func(t *testing.T) {
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		sc.close(ctx)
		assert.Nil(t, sc.dPrev)
		assert.Nil(t, sc.dCat)
		assert.Equal(t, dW, sc.w, "weights belong to Weights, not to the convolution")
	})

	t.Run("idempotent and safe without state", func(t *testing.T) {
		sc, err := newStreamConv(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.dil, c.grp, c.inT)
		require.NoError(t, err)
		sc.close(ctx)
		assert.NotPanics(t, func() { sc.close(ctx) })
		assert.NotPanics(t, func() { (&streamConv{}).close(ctx) })
	})
}

func Test_newStreamConvTr(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(25))

	for _, c := range streamConvTrCases {
		t.Run(c.name, func(t *testing.T) {
			dW, dB, _, b := convWeights(t, ctx, rng, true, c)
			ct, err := newStreamConvTr(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.grp, c.inT)
			require.NoError(t, err)
			defer ct.close(ctx)

			tail := c.kernel - c.stride
			assert.Equal(t, tail, ct.tailLen)
			assert.Equal(t, (c.inT-1)*c.stride+c.kernel, ct.fullT)
			assert.Equal(t, c.inT*c.stride, ct.outT, "a frame owns exactly inT*stride output samples")
			assert.EqualValues(t, c.outCh*ct.fullT*4, ct.dFull.Size())
			if tail == 0 {
				assert.Nil(t, ct.dPartial)
				assert.Nil(t, ct.dPad)
				assert.Nil(t, ct.dZeros)
				assert.Nil(t, ct.negB)
				return
			}
			assert.Equal(t, make([]float32, c.outCh*tail), readDeviceFloats(t, ctx, ct.dPartial, c.outCh*tail), "overlap starts as silence")
			if b == nil {
				assert.Nil(t, ct.negB)
				return
			}
			neg := readDeviceFloats(t, ctx, ct.negB, c.outCh)
			for i := range b {
				assert.Equal(t, -b[i], neg[i])
			}
		})
	}

	t.Run("missing weight", func(t *testing.T) {
		ct, err := newStreamConvTr(ctx, nil, nil, 1, 1, 2, 2, 1, 1)
		assert.ErrorContains(t, err, "missing weight")
		assert.Nil(t, ct)
	})

	t.Run("allocation failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		dW := uploadFloats(t, ctx, make([]float32, 32))
		ct, err := newStreamConvTr(core.GPUContext{Driver: drv}, dW, nil, 4, 4, 4, 2, 4, 2)
		assert.ErrorContains(t, err, "out of memory")
		assert.Nil(t, ct)
	})
}

func TestStreamConvTr_applyIntoFrom(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(26))

	for _, c := range streamConvTrCases {
		t.Run("streaming equals the whole signal: "+c.name, func(t *testing.T) {
			dW, dB, w, b := convWeights(t, ctx, rng, true, c)
			ct, err := newStreamConvTr(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.grp, c.inT)
			require.NoError(t, err)
			defer ct.close(ctx)
			dOut := uploadFloats(t, ctx, make([]float32, c.outCh*ct.outT))

			const chunks = 3
			var input chanSeq
			for j := 0; j < chunks; j++ {
				chunk := make(chanSeq, c.inCh)
				for ch := range chunk {
					chunk[ch] = toF64(randomVec(rng, c.inT))
				}
				if input == nil {
					input = chunk
				} else {
					input = input.concat(chunk)
				}
			}
			want := hostConvTr(toF64(w), toF64(b), input, c.outCh, c.kernel, c.stride, c.grp)

			for j := 0; j < chunks; j++ {
				dIn := uploadFloats(t, ctx, input.slice(j*c.inT, (j+1)*c.inT).flat())
				got, n, err := ct.applyIntoFrom(ctx, dIn, dOut)
				require.NoError(t, err)
				require.Equal(t, ct.outT, n)
				gotSeq := chanSeqFromFlat(readDeviceFloats(t, ctx, got, c.outCh*n), c.outCh, n)
				for o := 0; o < c.outCh; o++ {
					for i := 0; i < n; i++ {
						assert.InDelta(t, want[o][j*ct.outT+i], gotSeq[o][i], 2e-4, "chunk %d channel %d sample %d", j, o, i)
					}
				}
			}
		})
	}

	t.Run("no math engine", func(t *testing.T) {
		ct := &streamConvTr{}
		_, _, err := ct.applyIntoFrom(core.GPUContext{}, nil, nil)
		assert.ErrorContains(t, err, "no MathEngine available")
	})
}

func TestStreamConvTr_reset(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(27))

	t.Run("silences the carried overlap", func(t *testing.T) {
		c := streamConvTrCases[1]
		dW, dB, _, _ := convWeights(t, ctx, rng, true, c)
		ct, err := newStreamConvTr(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.grp, c.inT)
		require.NoError(t, err)
		defer ct.close(ctx)
		dIn := uploadFloats(t, ctx, randomVec(rng, c.inCh*c.inT))
		dOut := uploadFloats(t, ctx, make([]float32, c.outCh*ct.outT))

		_, _, err = ct.applyIntoFrom(ctx, dIn, dOut)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, dOut, c.outCh*ct.outT)
		_, _, err = ct.applyIntoFrom(ctx, dIn, dOut)
		require.NoError(t, err)
		require.NotEqual(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*ct.outT))

		require.NoError(t, ct.reset(ctx))
		_, _, err = ct.applyIntoFrom(ctx, dIn, dOut)
		require.NoError(t, err)
		assert.Equal(t, first, readDeviceFloats(t, ctx, dOut, c.outCh*ct.outT))
	})

	t.Run("no overlap means nothing to reset", func(t *testing.T) {
		c := streamConvTrCases[2]
		dW, dB, _, _ := convWeights(t, ctx, rng, true, c)
		ct, err := newStreamConvTr(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.grp, c.inT)
		require.NoError(t, err)
		assert.NoError(t, ct.reset(ctx))
	})
}

func TestStreamConvTr_close(t *testing.T) {
	ctx := newCPUContext(t)
	rng := rand.New(rand.NewSource(28))
	c := streamConvTrCases[1]
	dW, dB, _, _ := convWeights(t, ctx, rng, true, c)

	ct, err := newStreamConvTr(ctx, dW, dB, c.inCh, c.outCh, c.kernel, c.stride, c.grp, c.inT)
	require.NoError(t, err)
	ct.close(ctx)
	assert.Nil(t, ct.dFull)
	assert.Nil(t, ct.dPartial)
	assert.Nil(t, ct.dPad)
	assert.Nil(t, ct.dZeros)
	assert.Nil(t, ct.negB)
	assert.NotPanics(t, func() { ct.close(ctx) }, "idempotent")
	assert.NotPanics(t, func() { (&streamConvTr{}).close(ctx) }, "safe on a zero value")
}

func newTinyResBlock(t *testing.T, ctx core.GPUContext, w *Weights, dilation int) *seanetResBlock {
	t.Helper()
	m := &mimiDecoder{ctx: ctx, cfg: tinyConfig()}
	rb, err := m.newResBlock(w, 3, 4, 4, dilation)
	require.NoError(t, err)
	t.Cleanup(func() { rb.close(ctx) })
	return rb
}

func TestMimiDecoder_newResBlock(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	m := &mimiDecoder{ctx: ctx, cfg: cfg}

	t.Run("channel compression and buffer sizes", func(t *testing.T) {
		rb, err := m.newResBlock(w, 3, 4, 4, 1)
		require.NoError(t, err)
		defer rb.close(ctx)
		hidden := 4 / cfg.CodecCompress
		assert.Equal(t, hidden, rb.conv1.outCh)
		assert.Equal(t, 4, rb.conv2.outCh)
		assert.Equal(t, 1, rb.conv2.kernel, "the second convolution is pointwise")
		assert.Equal(t, rb.conv1.outT, rb.conv2.inT)
		assert.EqualValues(t, 4*4*4, rb.dAct1.Size())
		assert.EqualValues(t, hidden*rb.conv1.outT*4, rb.dMid.Size())
		assert.EqualValues(t, hidden*rb.conv1.outT*4, rb.dMidAct.Size())
		assert.EqualValues(t, 4*rb.conv2.outT*4, rb.dAct2.Size())
	})

	t.Run("dilation widens the first convolution context", func(t *testing.T) {
		for dil, wantCtx := range map[int]int{1: 2, 2: 4, 4: 8} {
			rb, err := m.newResBlock(w, 3, 4, 4, dil)
			require.NoError(t, err)
			assert.Equal(t, dil, rb.conv1.dilation)
			assert.Equal(t, wantCtx, rb.conv1.ctxLen)
			assert.Zero(t, rb.conv2.ctxLen)
			rb.close(ctx)
		}
	})

	t.Run("missing weights name the block", func(t *testing.T) {
		rb, err := m.newResBlock(weightsMinus(w, "mimi.decoder.model.3.block.1.conv.weight"), 3, 4, 4, 1)
		assert.ErrorContains(t, err, "seanet res block 3 conv1")
		assert.Nil(t, rb)
		rb, err = m.newResBlock(weightsMinus(w, "mimi.decoder.model.3.block.3.conv.weight"), 3, 4, 4, 1)
		assert.ErrorContains(t, err, "seanet res block 3 conv2")
		assert.Nil(t, rb)
	})

	t.Run("a block index with no weights", func(t *testing.T) {
		rb, err := m.newResBlock(w, 99, 4, 4, 1)
		assert.ErrorContains(t, err, "seanet res block 99")
		assert.Nil(t, rb)
	})
}

func TestMimiDecoder_buildSEANet(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("builds the documented stack", func(t *testing.T) {
		m := &mimiDecoder{ctx: ctx, cfg: cfg, framesPerLatent: cfg.UpsampleStride}
		require.NoError(t, m.buildSEANet(w))
		defer m.Close()

		type op struct {
			kind     string
			ch, time int
		}
		var got []op
		for _, o := range m.seanet {
			kind := "elu"
			switch {
			case o.conv != nil:
				kind = "conv"
			case o.convTr != nil:
				kind = "convtr"
			case o.res != nil:
				kind = "res"
			}
			got = append(got, op{kind, o.outCh, o.outT})
		}
		assert.Equal(t, []op{
			{"conv", 8, 2},
			{"elu", 8, 2}, {"convtr", 4, 4}, {"res", 4, 4},
			{"elu", 4, 4}, {"convtr", 2, 8}, {"res", 2, 8},
			{"elu", 2, 8}, {"conv", 1, 8},
		}, got)
		for _, o := range m.seanet {
			assert.EqualValues(t, o.outCh*o.outT*4, o.dOut.Size())
		}
	})

	t.Run("each missing weight is attributed", func(t *testing.T) {
		for name, want := range map[string]string{
			"mimi.decoder.model.0.conv.weight":         "seanet conv 0",
			"mimi.decoder.model.2.convtr.weight":       "seanet convtr 2",
			"mimi.decoder.model.5.convtr.weight":       "seanet convtr 5",
			"mimi.decoder.model.3.block.1.conv.weight": "seanet res block 3 conv1",
			"mimi.decoder.model.6.block.3.conv.weight": "seanet res block 6 conv2",
			"mimi.decoder.model.8.conv.weight":         "seanet final conv 8",
		} {
			m := &mimiDecoder{ctx: ctx, cfg: cfg, framesPerLatent: cfg.UpsampleStride}
			err := m.buildSEANet(weightsMinus(w, name))
			assert.ErrorContains(t, err, want, name)
			m.Close()
		}
	})

	t.Run("more ratios need more weights", func(t *testing.T) {
		deeper := cfg
		deeper.CodecRatios = []int{2, 2, 2}
		m := &mimiDecoder{ctx: ctx, cfg: deeper, framesPerLatent: cfg.UpsampleStride}
		assert.Error(t, m.buildSEANet(w))
		m.Close()
	})
}

func Test_newMimiDecoder(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("one latent expands to one frame of samples", func(t *testing.T) {
		m := newTinyMimi(t, ctx, w, 4)
		assert.Equal(t, cfg.UpsampleStride, m.framesPerLatent)
		assert.Equal(t, cfg.SamplesPerFrame(), m.samplesPerFrame)
		assert.Equal(t, cfg.SamplesPerFrame(), m.seanet[len(m.seanet)-1].outT)
		assert.Equal(t, 4*cfg.UpsampleStride+cfg.UpsampleStride, m.tr.capacity)
		assert.Equal(t, cfg.UpsampleStride, m.tr.maxBatch)
		assert.Equal(t, cfg.MimiContext, m.tr.context)
		assert.Zero(t, m.tr.Pos())
	})

	missing := map[string]string{
		"mimi.quantizer.output_proj.weight":                                      "mimi quantizer projection",
		"mimi.upsample.convtr.convtr.weight":                                     "mimi upsample",
		"mimi.decoder_transformer.transformer.layers.1.self_attn.in_proj.weight": "missing mimi decoder transformer layer 1",
		"mimi.decoder_transformer.transformer.layers.0.layer_scale_1.scale":      "missing mimi decoder transformer layer 0",
		"mimi.decoder.model.0.conv.weight":                                       "seanet conv 0",
		"mimi.decoder.model.8.conv.weight":                                       "seanet final conv 8",
	}
	for name, want := range missing {
		t.Run("missing "+name, func(t *testing.T) {
			m, err := newMimiDecoder(ctx, cfg, weightsMinus(w, name), 4)
			assert.ErrorContains(t, err, want)
			assert.Nil(t, m)
		})
	}

	t.Run("a config whose sample rate disagrees with the codec", func(t *testing.T) {
		bad := cfg
		bad.SampleRate = 200
		m, err := newMimiDecoder(ctx, bad, w, 4)
		assert.ErrorContains(t, err, "decoder emits 8 samples per latent, config implies 16")
		assert.Nil(t, m)
	})

	t.Run("allocation failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).Return(nil, errors.New("out of memory")).Once()
		m, err := newMimiDecoder(core.GPUContext{Driver: drv}, cfg, w, 4)
		assert.ErrorContains(t, err, "out of memory")
		assert.Nil(t, m)
	})
}

func TestSeanetResBlock_apply(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	rng := rand.New(rand.NewSource(31))
	get := func(name string) []float64 {
		v, err := w.HostTensor(name)
		require.NoError(t, err)
		return toF64(v)
	}

	for _, dil := range []int{1, 2} {
		t.Run(fmt.Sprintf("matches the host block over two chunks (dilation %d)", dil), func(t *testing.T) {
			rb := newTinyResBlock(t, ctx, w, dil)
			const ch, tt = 4, 4
			dOut := uploadFloats(t, ctx, make([]float32, ch*tt))
			var input chanSeq
			for j := 0; j < 2; j++ {
				chunk := chanSeqFromFlat(randomVec(rng, ch*tt), ch, tt)
				if input == nil {
					input = chunk
				} else {
					input = input.concat(chunk)
				}
			}

			y := input.mapped(hostELU)
			y = hostConv1D(get("mimi.decoder.model.3.block.1.conv.weight"), get("mimi.decoder.model.3.block.1.conv.bias"),
				y, ch/cfg.CodecCompress, cfg.CodecResKernel, 1, dil, 1, (cfg.CodecResKernel-1)*dil)
			y = y.mapped(hostELU)
			y = hostConv1D(get("mimi.decoder.model.3.block.3.conv.weight"), get("mimi.decoder.model.3.block.3.conv.bias"),
				y, ch, 1, 1, 1, 1, 0)

			for j := 0; j < 2; j++ {
				dIn := uploadFloats(t, ctx, input.slice(j*tt, (j+1)*tt).flat())
				require.NoError(t, rb.apply(ctx, dIn, dOut, ch*tt))
				got := chanSeqFromFlat(readDeviceFloats(t, ctx, dOut, ch*tt), ch, tt)
				for c := 0; c < ch; c++ {
					for i := 0; i < tt; i++ {
						want := input[c][j*tt+i] + y[c][j*tt+i]
						assert.InDelta(t, want, got[c][i], 3e-4, "chunk %d channel %d sample %d", j, c, i)
					}
				}
			}
		})
	}

	t.Run("the residual connection is an identity when the branch is zero", func(t *testing.T) {
		rb := newTinyResBlock(t, ctx, w, 1)
		zero := uploadFloats(t, ctx, make([]float32, 16))
		dOut := uploadFloats(t, ctx, make([]float32, 16))
		require.NoError(t, rb.apply(ctx, zero, dOut, 16))
		out := readDeviceFloats(t, ctx, dOut, 16)
		assert.True(t, allFinite(out))
	})

	t.Run("no math engine", func(t *testing.T) {
		rb := &seanetResBlock{}
		assert.ErrorContains(t, rb.apply(core.GPUContext{}, nil, nil, 0), "no MathEngine available")
	})
}

func TestSeanetResBlock_close(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	m := &mimiDecoder{ctx: ctx, cfg: cfg}

	rb, err := m.newResBlock(w, 3, 4, 4, 1)
	require.NoError(t, err)
	rb.close(ctx)
	assert.Nil(t, rb.conv1.dPrev, "the inner convolutions are closed too")
	assert.Nil(t, rb.conv2.dPrev)
}

func TestMimiDecoder_Decode(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	rng := rand.New(rand.NewSource(41))

	t.Run("streaming frame by frame equals decoding the whole signal", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 8)
		const frames = 6
		latents := randomLatents(rng, frames, cfg.LatentDim)
		got := decodeAll(t, ctx, dec, latents)

		var hostLatents [][]float64
		for _, l := range latents {
			hostLatents = append(hostLatents, toF64(l))
		}
		want := hostDecode(t, w, cfg, hostLatents)
		require.Len(t, want, 1)
		require.Len(t, want[0], frames*cfg.SamplesPerFrame())
		for f := 0; f < frames; f++ {
			require.Len(t, got[f], cfg.SamplesPerFrame())
			for i, g := range got[f] {
				assert.InDelta(t, want[0][f*cfg.SamplesPerFrame()+i], float64(g), 1e-3, "frame %d sample %d", f, i)
			}
		}
	})

	t.Run("returns the final buffer and the samples per frame", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 4)
		d, n, err := dec.Decode(uploadFloats(t, ctx, randomVec(rng, cfg.LatentDim)))
		require.NoError(t, err)
		assert.Equal(t, cfg.SamplesPerFrame(), n)
		assert.Equal(t, dec.seanet[len(dec.seanet)-1].dOut, d)
		assert.True(t, allFinite(readDeviceFloats(t, ctx, d, n)))
	})

	t.Run("the decoder is not a pure function of one latent", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 4)
		latent := uploadFloats(t, ctx, randomVec(rng, cfg.LatentDim))
		d1, n, err := dec.Decode(latent)
		require.NoError(t, err)
		first := readDeviceFloats(t, ctx, d1, n)
		d2, _, err := dec.Decode(latent)
		require.NoError(t, err)
		assert.NotEqual(t, first, readDeviceFloats(t, ctx, d2, n), "streaming state must carry over")
	})

	t.Run("silent input is not amplified into garbage", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 4)
		d, n, err := dec.Decode(uploadFloats(t, ctx, make([]float32, cfg.LatentDim)))
		require.NoError(t, err)
		out := readDeviceFloats(t, ctx, d, n)
		assert.True(t, allFinite(out))
		assert.Less(t, absMax(out), 10.0)
	})

	t.Run("running past the transformer cache is an error", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 1)
		latent := uploadFloats(t, ctx, randomVec(rng, cfg.LatentDim))
		for i := 0; i < 2; i++ {
			_, _, err := dec.Decode(latent)
			require.NoError(t, err, "frame %d", i)
		}
		d, n, err := dec.Decode(latent)
		assert.ErrorContains(t, err, "mimi transformer")
		assert.ErrorContains(t, err, "would overflow")
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

	t.Run("no math engine", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 2)
		dec.ctx = core.GPUContext{}
		d, n, err := dec.Decode(nil)
		assert.ErrorContains(t, err, "no MathEngine available")
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

	t.Run("matches the python reference", refMimiMatchesPython)
}

func TestMimiDecoder_Reset(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	rng := rand.New(rand.NewSource(42))

	t.Run("a second utterance after Reset repeats the first", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 6)
		latents := randomLatents(rng, 5, cfg.LatentDim)
		first := decodeAll(t, ctx, dec, latents)
		assert.Equal(t, 5*cfg.UpsampleStride, dec.tr.Pos())
		require.NoError(t, dec.Reset())
		assert.Zero(t, dec.tr.Pos(), "the transformer cache restarts at position zero")
		second := decodeAll(t, ctx, dec, latents)
		assert.Equal(t, first, second)
	})

	t.Run("without Reset the second utterance differs", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 6)
		latents := randomLatents(rng, 2, cfg.LatentDim)
		first := decodeAll(t, ctx, dec, latents)
		second := decodeAll(t, ctx, dec, latents)
		assert.NotEqual(t, first, second)
	})

	t.Run("resetting a fresh decoder is harmless", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 2)
		require.NoError(t, dec.Reset())
		assert.Zero(t, dec.tr.Pos())
	})

	t.Run("synchronization failure is reported", func(t *testing.T) {
		dec := newTinyMimi(t, ctx, w, 2)
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().SynchronizeDevice().Return(errors.New("device lost"))
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(ctx.Driver.MemcpyH2D).Maybe()
		dec.ctx.Driver = drv
		assert.ErrorContains(t, dec.Reset(), "device lost")
	})

	t.Run("the codec resets to the python reference start state", refMimiResetClearsState)
}

func TestMimiDecoder_Close(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("releases every buffer", func(t *testing.T) {
		m, err := newMimiDecoder(ctx, cfg, w, 2)
		require.NoError(t, err)
		m.Close()
		assert.Nil(t, m.seanet)
		assert.Nil(t, m.tr.caches)
		assert.Nil(t, m.quantProj.dPrev)
	})

	t.Run("is idempotent", func(t *testing.T) {
		m, err := newMimiDecoder(ctx, cfg, w, 2)
		require.NoError(t, err)
		m.Close()
		assert.NotPanics(t, m.Close)
	})

	t.Run("nil receiver and partly built decoders", func(t *testing.T) {
		var m *mimiDecoder
		assert.NotPanics(t, m.Close)
		assert.NotPanics(t, (&mimiDecoder{ctx: ctx}).Close)
	})
}

func Test_zeroBuffer(t *testing.T) {
	ctx := newCPUContext(t)

	t.Run("zeroes only the first n floats", func(t *testing.T) {
		p := uploadFloats(t, ctx, []float32{1, 2, 3, 4, 5})
		require.NoError(t, zeroBuffer(ctx, p, 3))
		assert.Equal(t, []float32{0, 0, 0, 4, 5}, readDeviceFloats(t, ctx, p, 5))
	})

	t.Run("nothing to do", func(t *testing.T) {
		p := uploadFloats(t, ctx, []float32{1, 2})
		assert.NoError(t, zeroBuffer(ctx, nil, 4))
		assert.NoError(t, zeroBuffer(ctx, p, 0))
		assert.NoError(t, zeroBuffer(ctx, p, -2))
		assert.Equal(t, []float32{1, 2}, readDeviceFloats(t, ctx, p, 2))
	})

	t.Run("synchronization failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().SynchronizeDevice().Return(errors.New("device lost")).Once()
		p := uploadFloats(t, ctx, []float32{1})
		assert.ErrorContains(t, zeroBuffer(core.GPUContext{Driver: drv}, p, 1), "device lost")
	})

	t.Run("upload failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().SynchronizeDevice().Return(nil).Once()
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(errors.New("bus error")).Once()
		p := uploadFloats(t, ctx, []float32{1})
		assert.ErrorContains(t, zeroBuffer(core.GPUContext{Driver: drv}, p, 1), "bus error")
	})
}

// refMimiMatchesPython compares the codec against a Python dump.
func refMimiMatchesPython(t *testing.T) {
	requireE2E(t)
	raw, err := os.ReadFile(TEST_MIMI_REF_PATH)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", TEST_MIMI_REF_PATH, err)
	}
	var ref mimiRef
	require.NoError(t, json.Unmarshal(raw, &ref))
	require.NotEmpty(t, ref.Frames)

	if _, err := os.Stat(TEST_MODEL_PATH); err != nil {
		t.Skipf("skipping: no staged checkpoint at %s", TEST_MODEL_PATH)
	}

	ctx, cleanup := newTTSTestContext(t)
	defer cleanup()

	cfg := EnglishConfig()
	w, err := LoadWeights(ctx.Driver, TEST_MODEL_PATH, cfg)
	require.NoError(t, err)
	defer w.Close()

	dec, err := newMimiDecoder(ctx, cfg, w, len(ref.Frames)+4)
	require.NoError(t, err)
	defer dec.Close()

	drv := ctx.DriverContext()
	eng := ops.MathEngine(ctx)
	require.NotNil(t, eng)

	dEmbMean, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dEmbMean)
	dEmbStd, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dEmbStd)
	dLatent, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dLatent)
	dDenorm, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dDenorm)

	require.NoError(t, ctx.Driver.MemcpyH2D(dEmbMean, f32Bytes(ref.EmbMean)))
	require.NoError(t, ctx.Driver.MemcpyH2D(dEmbStd, f32Bytes(ref.EmbStd)))

	for i, want := range ref.Frames {
		require.NoError(t, ctx.Driver.SynchronizeDevice())
		require.NoError(t, ctx.Driver.MemcpyH2D(dLatent, f32Bytes(ref.Latents[i])))

		require.NoError(t, gengine.EagerElementwiseMul(drv, eng, dLatent, dEmbStd, dDenorm, cfg.LatentDim))
		require.NoError(t, gengine.EagerElementwiseAdd(drv, eng, dDenorm, dEmbMean, dDenorm, cfg.LatentDim))

		dAudio, n, err := dec.Decode(dDenorm)
		require.NoError(t, err, "frame %d", i)
		require.Equal(t, cfg.SamplesPerFrame(), n)
		require.Len(t, want, n, "reference frame %d", i)

		got := readDeviceFloats(t, ctx, dAudio, n)
		d, at := maxAbsDiff(got, want)
		assert.LessOrEqualf(t, d, 2e-3, "frame %d audio: max|diff| %g at sample %d (got %g want %g)",
			i, d, at, got[at], want[at])
	}
}

// refMimiResetClearsState checks that Reset restores the start state.
func refMimiResetClearsState(t *testing.T) {
	requireE2E(t)
	raw, err := os.ReadFile(TEST_MIMI_REF_PATH)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", TEST_MIMI_REF_PATH, err)
	}
	var ref mimiRef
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

	dec, err := newMimiDecoder(ctx, cfg, w, len(ref.Frames)+4)
	require.NoError(t, err)
	defer dec.Close()

	dLatent, err := ctx.AllocBuf(int64(cfg.LatentDim) * 4)
	require.NoError(t, err)
	defer ctx.FreeBuf(dLatent)

	run := func() [][]float32 {
		var out [][]float32
		for i := range ref.Frames {
			require.NoError(t, ctx.Driver.SynchronizeDevice())
			require.NoError(t, ctx.Driver.MemcpyH2D(dLatent, f32Bytes(ref.Latents[i])))
			dAudio, n, err := dec.Decode(dLatent)
			require.NoError(t, err)
			out = append(out, readDeviceFloats(t, ctx, dAudio, n))
		}
		return out
	}

	first := run()
	require.NoError(t, dec.Reset())
	second := run()

	for i := range first {
		d, at := maxAbsDiff(first[i], second[i])
		assert.Zerof(t, d, "frame %d differs after Reset at sample %d: streaming state was not cleared", i, at)
	}
}
