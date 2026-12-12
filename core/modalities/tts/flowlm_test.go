package tts

import (
	"encoding/json"
	"errors"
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
)

const tinyLMCapacity = 40

// flowLMRef is the reference dump produced by running the real
// pocket-tts Python package at temperature 0 (which makes the flow's
// starting noise exactly zero, so both implementations take the same
// deterministic path and no seed has to agree).
type flowLMRef struct {
	Text      string    `json:"text"`
	Prepared  string    `json:"prepared"`
	Tokens    []int32   `json:"tokens"`
	PrefixLen int       `json:"prefix_len"`
	PromptHid []float32 `json:"prompt_hidden"`
	Frames    []struct {
		Hidden   []float32 `json:"hidden"`
		EOSLogit float32   `json:"eos_logit"`
		IsEOS    bool      `json:"is_eos"`
		Latent   []float32 `json:"latent"`
	} `json:"frames"`
}

func newTinyFlowLM(t *testing.T, ctx core.GPUContext, w *Weights, cfg Config, steps int, seed int64) *flowLM {
	t.Helper()
	lm, err := newFlowLM(ctx, cfg, w, steps, tinyLMCapacity, seed)
	require.NoError(t, err)
	t.Cleanup(lm.Close)
	return lm
}

// hostFlowLM mirrors flowLM on the host: it prompts and generates frames
// in float64 using the transformer and flow head oracles.
type hostFlowLM struct {
	t     *testing.T
	cfg   Config
	w     *Weights
	tr    *hostTransformer
	head  *hostFlowHead
	pos   int
	input []float64
}

func newHostFlowLM(t *testing.T, w *Weights, cfg Config, v *Voice, steps int) *hostFlowLM {
	t.Helper()
	h := &hostFlowLM{t: t, cfg: cfg, w: w, pos: v.PrefixLen}
	h.tr = newHostTransformer(w, flowPrefix, cfg.NumLayers, cfg.DModel, cfg.NumHeads, cfg.FFDim, 0, float64(cfg.MaxPeriod), 1e-5, false)
	h.tr.seed(v.K, v.V, v.PrefixLen)
	h.head = &hostFlowHead{t: t, cfg: cfg, w: w, steps: steps}
	return h
}

func (h *hostFlowLM) tensor(name string) []float64 {
	h.t.Helper()
	v, err := h.w.HostTensor(name)
	require.NoError(h.t, err)
	return toF64(v)
}

func (h *hostFlowLM) prompt(tokens []int32) {
	table := h.tensor("flow_lm.conditioner.embed.weight")
	for _, tok := range tokens {
		row := table[int(tok)*h.cfg.DModel : (int(tok)+1)*h.cfg.DModel]
		h.tr.step(h.t, row, h.pos)
		h.pos++
	}
}

// frame returns hidden, eos logit and latent for one temperature-0 frame.
func (h *hostFlowLM) frame(withEOSBias bool) (hidden []float64, logit float64, latent []float64) {
	if h.input == nil {
		h.input = h.tensor("flow_lm.bos_emb")
	}
	x := hostMatVec(h.tensor("flow_lm.input_linear.weight"), h.cfg.DModel, h.cfg.LatentDim, h.input)
	out := h.tr.step(h.t, x, h.pos)
	h.pos++
	hidden = hostLayerNorm(out, h.tensor("flow_lm.out_norm.weight"), h.tensor("flow_lm.out_norm.bias"), 1e-5)
	logit = hostMatVec(h.tensor("flow_lm.out_eos.weight"), 1, h.cfg.DModel, hidden)[0]
	if withEOSBias {
		logit += h.tensor("flow_lm.out_eos.bias")[0]
	}
	latent = h.head.decode(hidden, make([]float64, h.cfg.LatentDim))
	h.input = latent
	return
}

func Test_newFlowLM(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("builds the transformer, head and scratch", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 2, 1)
		assert.NotNil(t, lm.tr)
		assert.NotNil(t, lm.head)
		assert.Len(t, lm.head.timeSum, 2)
		assert.Equal(t, cfg.MaxTokensPerChunk, lm.tr.maxBatch, "prefill is batched to one text chunk")
		assert.Equal(t, tinyLMCapacity, lm.tr.capacity)
		assert.Zero(t, lm.tr.context, "the flow LM attends over its whole history")
		assert.EqualValues(t, cfg.MaxTokensPerChunk*cfg.DModel*4, lm.dPrompt.Size())
		assert.False(t, lm.started)
	})

	t.Run("missing transformer weights", func(t *testing.T) {
		for _, name := range []string{
			"flow_lm.transformer.layers.0.self_attn.in_proj.weight",
			"flow_lm.transformer.layers.1.linear1.weight",
		} {
			lm, err := newFlowLM(ctx, cfg, weightsMinus(w, name), 1, tinyLMCapacity, 0)
			assert.ErrorContains(t, err, "missing flow LM layer", name)
			assert.Nil(t, lm)
		}
	})

	t.Run("missing top-level tensors", func(t *testing.T) {
		for _, name := range []string{
			"flow_lm.conditioner.embed.weight", "flow_lm.input_linear.weight", "flow_lm.out_norm.weight",
			"flow_lm.out_eos.weight", "flow_lm.bos_emb",
		} {
			lm, err := newFlowLM(ctx, cfg, weightsMinus(w, name), 1, tinyLMCapacity, 0)
			assert.ErrorContains(t, err, "missing flow LM top-level tensors", name)
			assert.Nil(t, lm)
		}
	})

	t.Run("a broken flow head fails construction", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, weightsMinus(w, "flow_lm.flow_net.cond_embed.weight"), 1, tinyLMCapacity, 0)
		assert.ErrorContains(t, err, "flow head projections")
		assert.Nil(t, lm)
	})

	t.Run("decode steps below one", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 0, tinyLMCapacity, 0)
		assert.ErrorContains(t, err, "at least one step")
		assert.Nil(t, lm)
	})

	t.Run("heads must divide the model width", func(t *testing.T) {
		bad := cfg
		bad.NumHeads = 3
		lm, err := newFlowLM(ctx, bad, w, 1, tinyLMCapacity, 0)
		assert.ErrorContains(t, err, "not divisible")
		assert.Nil(t, lm)
	})
}

func TestFlowLM_SeedVoice(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)

	t.Run("positions generation just past the prefix", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		require.NoError(t, lm.SeedVoice(voice))
		assert.Equal(t, voice.PrefixLen, lm.tr.Pos())
	})

	t.Run("nil voice", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		assert.ErrorContains(t, lm.SeedVoice(nil), "no voice")
	})

	t.Run("a prefix that does not fit the cache", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 1, 2, 0)
		require.NoError(t, err)
		defer lm.Close()
		assert.ErrorContains(t, lm.SeedVoice(voice), "exceeds cache capacity")
	})

	t.Run("a voice with the wrong layer count", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		short := *voice
		short.K, short.V = voice.K[:1], voice.V[:1]
		assert.ErrorContains(t, lm.SeedVoice(&short), "voice has 1 layers")
	})
}

func TestFlowLM_Reset(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)

	t.Run("rewinds to the voice prefix and restarts from BOS", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		require.NoError(t, lm.SeedVoice(voice))
		require.NoError(t, lm.Prompt([]int32{4, 5}))
		_, _, err := lm.Frame(0)
		require.NoError(t, err)
		require.True(t, lm.started)
		require.Equal(t, 6, lm.tr.Pos())

		require.NoError(t, lm.Reset(voice))
		assert.False(t, lm.started)
		assert.Equal(t, voice.PrefixLen, lm.tr.Pos())
	})

	t.Run("an utterance after Reset repeats the first one", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		run := func() []float32 {
			require.NoError(t, lm.Reset(voice))
			require.NoError(t, lm.Prompt([]int32{4, 5, 6}))
			d, _, err := lm.Frame(0)
			require.NoError(t, err)
			return readDeviceFloats(t, ctx, d, cfg.LatentDim)
		}
		first := run()
		second := run()
		assert.Equal(t, first, second)
	})

	t.Run("nil voice still clears the started flag", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		lm.started = true
		assert.ErrorContains(t, lm.Reset(nil), "no voice")
		assert.False(t, lm.started)
	})
}

func TestFlowLM_Prompt(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)

	seeded := func(t *testing.T) *flowLM {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 0)
		require.NoError(t, lm.SeedVoice(voice))
		return lm
	}

	t.Run("advances the position by the token count", func(t *testing.T) {
		lm := seeded(t)
		require.NoError(t, lm.Prompt([]int32{4, 5, 6, 7}))
		assert.Equal(t, 3+4, lm.tr.Pos())
	})

	t.Run("hidden states match the host reference", func(t *testing.T) {
		lm := seeded(t)
		tokens := []int32{4, 9, 20, 7}
		require.NoError(t, lm.Prompt(tokens))
		got := readDeviceFloats(t, ctx, lm.tr.scratch.dX, len(tokens)*cfg.DModel)

		ref := newHostFlowLM(t, w, cfg, voice, 1)
		table := ref.tensor("flow_lm.conditioner.embed.weight")
		for i, tok := range tokens {
			row := table[int(tok)*cfg.DModel : (int(tok)+1)*cfg.DModel]
			want := ref.tr.step(t, row, ref.pos)
			ref.pos++
			for c := range want {
				assert.InDelta(t, want[c], float64(got[i*cfg.DModel+c]), 3e-4, "token %d channel %d", i, c)
			}
		}
	})

	t.Run("a prompt longer than one batch is chunked", func(t *testing.T) {
		lm := seeded(t)
		tokens := []int32{4, 5, 6, 7, 8, 9, 10, 11}
		require.Greater(t, len(tokens), lm.tr.maxBatch)
		require.NoError(t, lm.Prompt(tokens))
		assert.Equal(t, 3+len(tokens), lm.tr.Pos())

		// Chunked prefill must give the same state as token-by-token.
		single := seeded(t)
		for _, tok := range tokens {
			require.NoError(t, single.Prompt([]int32{tok}))
		}
		a, _, err := lm.Frame(0)
		require.NoError(t, err)
		b, _, err := single.Frame(0)
		require.NoError(t, err)
		d, at := maxAbsDiff(readDeviceFloats(t, ctx, a, cfg.LatentDim), readDeviceFloats(t, ctx, b, cfg.LatentDim))
		assert.LessOrEqual(t, d, 2e-4, "latent channel %d", at)
	})

	t.Run("the padding row of the embedding table is a legal token", func(t *testing.T) {
		lm := seeded(t)
		assert.NoError(t, lm.Prompt([]int32{int32(cfg.VocabSize)}))
	})

	t.Run("empty prompt does nothing", func(t *testing.T) {
		lm := seeded(t)
		require.NoError(t, lm.Prompt(nil))
		require.NoError(t, lm.Prompt([]int32{}))
		assert.Equal(t, 3, lm.tr.Pos())
	})

	t.Run("tokens outside the vocabulary", func(t *testing.T) {
		for _, tok := range []int32{-1, int32(cfg.VocabSize) + 1, 1 << 20} {
			lm := seeded(t)
			err := lm.Prompt([]int32{4, tok})
			assert.ErrorContains(t, err, "outside the vocabulary")
			assert.ErrorContains(t, err, "at index 1")
		}
	})

	t.Run("a prompt that overflows the cache", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 1, 5, 0)
		require.NoError(t, err)
		defer lm.Close()
		require.NoError(t, lm.SeedVoice(voice))
		assert.ErrorContains(t, lm.Prompt([]int32{4, 5, 6}), "would overflow")
	})

	t.Run("no math engine", func(t *testing.T) {
		lm := seeded(t)
		lm.ctx = core.GPUContext{}
		assert.ErrorContains(t, lm.Prompt([]int32{4}), "no MathEngine available")
	})
}

func TestFlowLM_Frame(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)
	voice := loadTinyVoice(t, cfg, 3)
	tokens := []int32{4, 9, 20}

	prompted := func(t *testing.T, cfg Config, w *Weights, steps int, seed int64) *flowLM {
		lm := newTinyFlowLM(t, ctx, w, cfg, steps, seed)
		require.NoError(t, lm.Reset(voice))
		require.NoError(t, lm.Prompt(tokens))
		return lm
	}

	t.Run("matches the host reference over several frames", func(t *testing.T) {
		for _, steps := range []int{1, 2} {
			lm := prompted(t, cfg, w, steps, 0)
			ref := newHostFlowLM(t, w, cfg, voice, steps)
			ref.prompt(tokens)
			for f := 0; f < 3; f++ {
				dLatent, isEOS, err := lm.Frame(0)
				require.NoError(t, err)
				wantHidden, wantLogit, wantLatent := ref.frame(true)

				gotLatent := readDeviceFloats(t, ctx, dLatent, cfg.LatentDim)
				gotHidden := readDeviceFloats(t, ctx, lm.dHidden, cfg.DModel)
				gotLogit, err := lm.readFloat(lm.dEOS)
				require.NoError(t, err)

				for i := range wantHidden {
					assert.InDelta(t, wantHidden[i], float64(gotHidden[i]), 5e-4, "steps=%d frame %d hidden %d", steps, f, i)
				}
				assert.InDelta(t, wantLogit, float64(gotLogit), 1e-3, "steps=%d frame %d eos logit", steps, f)
				for i := range wantLatent {
					assert.InDelta(t, wantLatent[i], float64(gotLatent[i]), 1e-3, "steps=%d frame %d latent %d", steps, f, i)
				}
				assert.Equal(t, wantLogit > float64(cfg.EOSThreshold), isEOS, "frame %d eos decision", f)
			}
		}
	})

	t.Run("returns the carried latent buffer and feeds it back", func(t *testing.T) {
		lm := prompted(t, cfg, w, 1, 0)
		d1, _, err := lm.Frame(0)
		require.NoError(t, err)
		assert.Equal(t, lm.dLatentIn, d1)
		first := readDeviceFloats(t, ctx, d1, cfg.LatentDim)
		d2, _, err := lm.Frame(0)
		require.NoError(t, err)
		second := readDeviceFloats(t, ctx, d2, cfg.LatentDim)
		assert.NotEqual(t, first, second, "each frame is conditioned on the previous latent")
		assert.True(t, allFinite(second))
	})

	t.Run("the first frame starts from BOS", func(t *testing.T) {
		lm := prompted(t, cfg, w, 1, 0)
		require.False(t, lm.started)
		_, _, err := lm.Frame(0)
		require.NoError(t, err)
		assert.True(t, lm.started)
	})

	t.Run("the end-of-speech decision follows the threshold", func(t *testing.T) {
		probe := prompted(t, cfg, w, 1, 0)
		_, _, err := probe.Frame(0)
		require.NoError(t, err)
		logit, err := probe.readFloat(probe.dEOS)
		require.NoError(t, err)

		below, above := cfg, cfg
		below.EOSThreshold = logit - 1
		above.EOSThreshold = logit + 1
		_, eosBelow, err := prompted(t, below, w, 1, 0).Frame(0)
		require.NoError(t, err)
		_, eosAbove, err := prompted(t, above, w, 1, 0).Frame(0)
		require.NoError(t, err)
		assert.True(t, eosBelow, "logit %g is above threshold %g", logit, below.EOSThreshold)
		assert.False(t, eosAbove, "logit %g is below threshold %g", logit, above.EOSThreshold)
	})

	t.Run("works without an EOS bias", func(t *testing.T) {
		lm := prompted(t, cfg, weightsMinus(w, "flow_lm.out_eos.bias"), 1, 0)
		require.Nil(t, lm.dOutEOSB)
		_, _, err := lm.Frame(0)
		require.NoError(t, err)
		got, err := lm.readFloat(lm.dEOS)
		require.NoError(t, err)

		ref := newHostFlowLM(t, w, cfg, voice, 1)
		ref.prompt(tokens)
		_, want, _ := ref.frame(false)
		assert.InDelta(t, want, float64(got), 1e-3)
	})

	t.Run("temperature 0 ignores the seed, temperature above 0 does not", func(t *testing.T) {
		latent := func(temp float32, seed int64) []float32 {
			lm := prompted(t, cfg, w, 1, seed)
			d, _, err := lm.Frame(temp)
			require.NoError(t, err)
			return readDeviceFloats(t, ctx, d, cfg.LatentDim)
		}
		assert.Equal(t, latent(0, 1), latent(0, 2))
		assert.Equal(t, latent(0.7, 5), latent(0.7, 5), "same seed, same noise")
		assert.NotEqual(t, latent(0.7, 5), latent(0.7, 6), "different seeds sample different noise")
		assert.NotEqual(t, latent(0, 1), latent(0.7, 1), "noise must actually reach the flow")
	})

	t.Run("a full cache is an error", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 1, 4, 0)
		require.NoError(t, err)
		defer lm.Close()
		require.NoError(t, lm.SeedVoice(voice))
		_, _, err = lm.Frame(0)
		require.NoError(t, err)
		_, _, err = lm.Frame(0)
		assert.ErrorContains(t, err, "would overflow")
	})

	t.Run("no math engine", func(t *testing.T) {
		lm := prompted(t, cfg, w, 1, 0)
		lm.ctx = core.GPUContext{}
		d, eos, err := lm.Frame(0)
		assert.ErrorContains(t, err, "no MathEngine available")
		assert.Nil(t, d)
		assert.False(t, eos)
	})

	t.Run("matches the python reference", refFlowLMMatchesPython)
}

func TestFlowLM_uploadNoise(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("zero temperature uploads exact zeros", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 3)
		require.NoError(t, lm.uploadNoise(0))
		assert.Equal(t, make([]float32, cfg.LatentDim), readDeviceFloats(t, ctx, lm.dNoise, cfg.LatentDim))
	})

	t.Run("negative temperature is treated as zero", func(t *testing.T) {
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 3)
		require.NoError(t, lm.uploadNoise(-1))
		assert.Equal(t, make([]float32, cfg.LatentDim), readDeviceFloats(t, ctx, lm.dNoise, cfg.LatentDim))
	})

	t.Run("samples have mean 0 and variance equal to the temperature", func(t *testing.T) {
		const temp = 0.5
		lm := newTinyFlowLM(t, ctx, w, cfg, 1, 42)
		var sum, sumSq float64
		n := 0
		for i := 0; i < 2000; i++ {
			require.NoError(t, lm.uploadNoise(temp))
			for _, v := range readDeviceFloats(t, ctx, lm.dNoise, cfg.LatentDim) {
				sum += float64(v)
				sumSq += float64(v) * float64(v)
				n++
			}
		}
		mean := sum / float64(n)
		variance := sumSq/float64(n) - mean*mean
		assert.InDelta(t, 0, mean, 0.05)
		assert.InDelta(t, temp, variance, 0.05)
	})

	t.Run("same seed gives the same stream", func(t *testing.T) {
		a := newTinyFlowLM(t, ctx, w, cfg, 1, 9)
		b := newTinyFlowLM(t, ctx, w, cfg, 1, 9)
		require.NoError(t, a.uploadNoise(1))
		require.NoError(t, b.uploadNoise(1))
		assert.Equal(t, readDeviceFloats(t, ctx, a.dNoise, cfg.LatentDim), readDeviceFloats(t, ctx, b.dNoise, cfg.LatentDim))
	})

	t.Run("driver failures are reported", func(t *testing.T) {
		buf, err := ctx.Driver.Alloc(int64(cfg.LatentDim) * 4)
		require.NoError(t, err)

		copyFail := mocks.NewMockGPUDriver(t)
		copyFail.EXPECT().MemcpyH2DAsync(mock.Anything, mock.Anything, mock.Anything).Return(errors.New("bus error")).Once()
		lm := &flowLM{ctx: core.GPUContext{Driver: copyFail}, cfg: cfg, rng: rand.New(rand.NewSource(1)), dNoise: buf, noise: make([]float32, cfg.LatentDim)}
		assert.ErrorContains(t, lm.uploadNoise(1), "uploading flow noise")
	})
}

func TestFlowLM_readFloat(t *testing.T) {
	ctx := newCPUContext(t)

	t.Run("reads the first float", func(t *testing.T) {
		lm := &flowLM{ctx: ctx}
		got, err := lm.readFloat(uploadFloats(t, ctx, []float32{3.5, 9}))
		require.NoError(t, err)
		assert.Equal(t, float32(3.5), got)
	})

	t.Run("keeps special values", func(t *testing.T) {
		lm := &flowLM{ctx: ctx}
		got, err := lm.readFloat(uploadFloats(t, ctx, []float32{float32(math.NaN())}))
		require.NoError(t, err)
		assert.True(t, math.IsNaN(float64(got)))
		got, err = lm.readFloat(uploadFloats(t, ctx, []float32{-0.25}))
		require.NoError(t, err)
		assert.Equal(t, float32(-0.25), got)
	})

	t.Run("copy failure", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).Return(errors.New("bus error")).Once()
		lm := &flowLM{ctx: core.GPUContext{Driver: drv}}
		got, err := lm.readFloat(nil)
		assert.ErrorContains(t, err, "reading scalar")
		assert.ErrorContains(t, err, "bus error")
		assert.Zero(t, got)
	})

	t.Run("requests exactly four bytes", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).RunAndReturn(func(dst []byte, _ backend.DevicePtr) error {
			assert.Len(t, dst, 4)
			return nil
		}).Once()
		lm := &flowLM{ctx: core.GPUContext{Driver: drv}}
		got, err := lm.readFloat(nil)
		require.NoError(t, err)
		assert.Zero(t, got)
	})
}

func TestFlowLM_Close(t *testing.T) {
	cfg := tinyConfig()
	ctx := newCPUContext(t)
	w := loadTinyWeights(t, ctx, cfg)

	t.Run("releases scratch", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 1, tinyLMCapacity, 0)
		require.NoError(t, err)
		lm.Close()
		assert.Nil(t, lm.dLatentIn)
		assert.Nil(t, lm.dTok)
		assert.Nil(t, lm.dHidden)
		assert.Nil(t, lm.dEOS)
		assert.Nil(t, lm.dNoise)
		assert.Nil(t, lm.dPrompt)
	})

	t.Run("is idempotent", func(t *testing.T) {
		lm, err := newFlowLM(ctx, cfg, w, 1, tinyLMCapacity, 0)
		require.NoError(t, err)
		lm.Close()
		assert.NotPanics(t, lm.Close)
	})

	t.Run("nil receiver", func(t *testing.T) {
		var lm *flowLM
		assert.NotPanics(t, lm.Close)
	})
}

// refFlowLMMatchesPython compares the flow LM against a Python dump.
func refFlowLMMatchesPython(t *testing.T) {
	requireE2E(t)
	const testFlowLMRefPath = "../../../.cache/pocket-tts/flowlm_ref.json"
	raw, err := os.ReadFile(testFlowLMRefPath)
	if err != nil {
		t.Skipf("skipping: no reference dump at %s (%v)", testFlowLMRefPath, err)
	}
	var ref flowLMRef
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

	voice, err := LoadVoice(TEST_VOICE_DIR, DEFAULT_VOICE, cfg)
	require.NoError(t, err)
	require.Equal(t, ref.PrefixLen, voice.PrefixLen, "the dump and the staged voice must be the same speaker")

	capacity := voice.PrefixLen + len(ref.Tokens) + len(ref.Frames) + 8
	lm, err := newFlowLM(ctx, cfg, w, 1, capacity, 0)
	require.NoError(t, err)
	defer lm.Close()

	require.NoError(t, lm.SeedVoice(voice))
	assert.Equal(t, voice.PrefixLen, lm.tr.Pos(), "generation must start just past the voice prefix")

	require.NoError(t, lm.Prompt(ref.Tokens))
	assert.Equal(t, voice.PrefixLen+len(ref.Tokens), lm.tr.Pos())

	const hiddenTol = 2e-3
	const latentTol = 2e-3
	const logitTol = 5e-3

	for i, want := range ref.Frames {
		dLatent, isEOS, err := lm.Frame(0)
		require.NoError(t, err, "frame %d", i)

		gotHidden := readDeviceFloats(t, ctx, lm.dHidden, cfg.DModel)
		d, at := maxAbsDiff(gotHidden, want.Hidden)
		assert.LessOrEqualf(t, d, hiddenTol, "frame %d hidden state: max|diff| %g at %d (got %g want %g)",
			i, d, at, gotHidden[at], want.Hidden[at])

		gotLogit, err := lm.readFloat(lm.dEOS)
		require.NoError(t, err)
		assert.InDeltaf(t, want.EOSLogit, gotLogit, logitTol, "frame %d eos logit", i)
		assert.Equalf(t, want.IsEOS, isEOS, "frame %d eos decision", i)

		gotLatent := readDeviceFloats(t, ctx, dLatent, cfg.LatentDim)
		d, at = maxAbsDiff(gotLatent, want.Latent)
		assert.LessOrEqualf(t, d, latentTol, "frame %d latent: max|diff| %g at %d (got %g want %g)",
			i, d, at, gotLatent[at], want.Latent[at])
	}
}
