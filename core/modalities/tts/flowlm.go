package tts

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// flowLM is the autoregressive half of Pocket TTS: a causal transformer
// that is first prompted with SentencePiece text tokens and then emits
// one codec latent per step, together with an end-of-speech decision.
//
// Its own output latent is fed straight back in as the next step's
// input, un-denormalized. The `* emb_std + emb_mean` denormalization is
// the CODEC's input convention, not the LM's -- applying it here would
// feed the model a distribution it never saw in training, which produces
// speech that degrades over a few hundred milliseconds rather than an
// error.
type flowLM struct {
	ctx  core.GPUContext
	cfg  Config
	tr   *streamingTransformer
	head *flowHead

	dEmbedTable   backend.DevicePtr // [vocab+1, dModel]
	dInputLinearW backend.DevicePtr // [dModel, latentDim]
	dOutNormW     backend.DevicePtr
	dOutNormB     backend.DevicePtr
	dOutEOSW      backend.DevicePtr // [1, dModel]
	dOutEOSB      backend.DevicePtr // [1]
	dBOSEmb       backend.DevicePtr // [latentDim]

	// dLatentIn holds the NEXT step's input latent: the BOS embedding on
	// the first frame, the previous frame's output after that. Kept in
	// its own buffer because the flow head returns scratch that the next
	// call overwrites.
	dLatentIn backend.DevicePtr
	dTok      backend.DevicePtr // [dModel]
	dPrompt   backend.DevicePtr // [maxBatch, dModel] staged prompt embeddings
	dHidden   backend.DevicePtr // [dModel]
	dEOS      backend.DevicePtr // [1]
	dNoise    backend.DevicePtr // [latentDim]

	dIds backend.DevicePtr // [maxBatch] int32 prompt token ids of the next prompt program

	idsHost     []int32
	noise       []float32
	promptProgs *backend.ProgramCache[stepKey]
	frameProgs  *backend.ProgramCache[bool]

	rng     *rand.Rand
	started bool
}

func newFlowLM(ctx core.GPUContext, cfg Config, w *Weights, decodeSteps int, capacity int, seed int64) (*flowLM, error) {
	layers := make([]transformerLayer, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		p := fmt.Sprintf("flow_lm.transformer.layers.%d.", l)
		layers[l] = transformerLayer{
			norm1W:   w.Get(p + "norm1.weight"),
			norm1B:   w.Get(p + "norm1.bias"),
			norm2W:   w.Get(p + "norm2.weight"),
			norm2B:   w.Get(p + "norm2.bias"),
			inProjW:  w.Get(p + "self_attn.in_proj.weight"),
			outProjW: w.Get(p + "self_attn.out_proj.weight"),
			linear1W: w.Get(p + "linear1.weight"),
			linear2W: w.Get(p + "linear2.weight"),
		}
		if layers[l].inProjW == nil || layers[l].linear1W == nil {
			return nil, fmt.Errorf("tts: checkpoint is missing flow LM layer %d", l)
		}
	}

	tr, err := newStreamingTransformer(ctx, cfg, layers, cfg.DModel, cfg.NumHeads, cfg.FFDim,
		0,
		capacity,
		cfg.MaxTokensPerChunk,
		cfg.MaxPeriod, 1e-5)
	if err != nil {
		return nil, err
	}

	head, err := newFlowHead(ctx, cfg, w, decodeSteps)
	if err != nil {
		tr.Close()
		return nil, err
	}

	f := &flowLM{
		ctx:           ctx,
		cfg:           cfg,
		tr:            tr,
		head:          head,
		dEmbedTable:   w.Get("flow_lm.conditioner.embed.weight"),
		dInputLinearW: w.Get("flow_lm.input_linear.weight"),
		dOutNormW:     w.Get("flow_lm.out_norm.weight"),
		dOutNormB:     w.Get("flow_lm.out_norm.bias"),
		dOutEOSW:      w.Get("flow_lm.out_eos.weight"),
		dOutEOSB:      w.Get("flow_lm.out_eos.bias"),
		dBOSEmb:       w.Get("flow_lm.bos_emb"),
		rng:           rand.New(rand.NewSource(seed)), // #nosec G404 -- seeded so that a run can be repeated, not security
		idsHost:       make([]int32, tr.maxBatch),
		noise:         make([]float32, cfg.LatentDim),
		promptProgs:   backend.NewProgramCache[stepKey](nil),
		frameProgs:    backend.NewProgramCache[bool](nil),
	}
	if f.dEmbedTable == nil || f.dInputLinearW == nil || f.dOutNormW == nil || f.dOutEOSW == nil || f.dBOSEmb == nil {
		f.Close()
		return nil, fmt.Errorf("tts: checkpoint is missing flow LM top-level tensors")
	}

	alloc := func(n int) (backend.DevicePtr, error) { return ctx.AllocBuf(int64(n) * 4) }
	for _, spec := range []struct {
		dst *backend.DevicePtr
		n   int
	}{
		{&f.dLatentIn, cfg.LatentDim}, {&f.dTok, cfg.DModel}, {&f.dHidden, cfg.DModel},
		{&f.dEOS, 1}, {&f.dNoise, cfg.LatentDim},
		{&f.dPrompt, cfg.MaxTokensPerChunk * cfg.DModel}, {&f.dIds, tr.maxBatch},
	} {
		if *spec.dst, err = alloc(spec.n); err != nil {
			f.Close()
			return nil, fmt.Errorf("tts: allocating flow LM scratch: %w", err)
		}
	}
	return f, nil
}

// TODO: add comment
func (f *flowLM) SeedVoice(v *Voice) error {
	if v == nil {
		return fmt.Errorf("tts: no voice")
	}
	return f.tr.SeedKV(v.K, v.V, v.PrefixLen)
}

// TODO: add comment
func (f *flowLM) Reset(v *Voice) error {
	f.started = false
	return f.SeedVoice(v)
}

// TODO: add comment
func (f *flowLM) Prompt(tokens []int32) error {
	if ops.MathEngine(f.ctx) == nil {
		return fmt.Errorf("tts: no MathEngine available")
	}
	for len(tokens) > 0 {
		n := len(tokens)
		if n > f.tr.maxBatch {
			n = f.tr.maxBatch
		}
		for i := 0; i < n; i++ {
			tok := tokens[i]
			if tok < 0 || int(tok) > f.cfg.VocabSize {
				return fmt.Errorf("tts: token %d at index %d is outside the vocabulary", tok, i)
			}
			f.idsHost[i] = tok
		}
		if err := f.tr.prepare(n); err != nil {
			return fmt.Errorf("tts: prompting %d tokens: %w", n, err)
		}
		if err := f.ctx.Driver.MemcpyH2DAsync(f.dIds, prog.Int32Bytes(f.idsHost[:n]), f.ctx.Stream); err != nil {
			return fmt.Errorf("tts: uploading prompt tokens: %w", err)
		}
		key := stepKey{rows: n, observe: f.tr.observeLayer != nil}
		p, err := f.promptProgs.GetOr(key, func() (*backend.Program, error) { return f.buildPrompt(key) })
		if err != nil {
			return fmt.Errorf("tts: prompt program: %w", err)
		}
		if err := f.tr.advance(p, n); err != nil {
			return fmt.Errorf("tts: prompting %d tokens: %w", n, err)
		}
		tokens = tokens[n:]
	}
	return nil
}

// buildPrompt records the embedding lookup of n prompt tokens and one transformer step over them.
func (f *flowLM) buildPrompt(k stepKey) (*backend.Program, error) {
	b := prog.New(f.ctx)
	b.Call("BatchEmbeddingLookup", f.dEmbedTable, f.dPrompt, f.dIds, k.rows, f.cfg.DModel, backend.QUANT_FP_32, float32(1.0))
	b.Copy(f.dPrompt, f.tr.scratch.dX, int64(k.rows*f.cfg.DModel)*4)
	f.tr.recordStep(b, k.rows, k.observe)
	return b.Build()
}

// buildFrame records one whole frame: input projection, one transformer step, output norm, end-of-speech head, the flow
// integration from the uploaded noise, and the carry of the new latent into the next step's input.
func (f *flowLM) buildFrame(observe bool) (*backend.Program, error) {
	b := prog.New(f.ctx)
	recLinear(b, f.dLatentIn, f.dInputLinearW, f.dTok, f.cfg.LatentDim, f.cfg.DModel)
	b.Copy(f.dTok, f.tr.scratch.dX, int64(f.cfg.DModel)*4)
	f.tr.recordStep(b, 1, observe)
	b.LayerNorm(f.dOutNormW, f.dOutNormB, f.tr.scratch.dX, f.dHidden, 1, f.cfg.DModel, 1e-5)
	recLinear(b, f.dHidden, f.dOutEOSW, f.dEOS, f.cfg.DModel, 1)
	b.BiasAdd(f.dEOS, f.dOutEOSB, f.dEOS, 1, 1)
	dLatent, err := f.head.recordDecode(b, f.dHidden, f.dNoise)
	if err != nil {
		return nil, err
	}
	b.Copy(dLatent, f.dLatentIn, int64(f.cfg.LatentDim)*4)
	return b.Build()
}

// LaunchFrame starts one frame on the stream and returns at once (the new latent lands in the buffer Latent returns; the
// end-of-speech logit is read with EOS). The host work per frame is the noise draw and two small uploads.
func (f *flowLM) LaunchFrame(temperature float32) error {
	if ops.MathEngine(f.ctx) == nil {
		return fmt.Errorf("tts: no MathEngine available")
	}
	if err := f.tr.prepare(1); err != nil {
		return err
	}
	if !f.started {
		if err := copyBytes(f.ctx, f.dBOSEmb, f.dLatentIn, f.cfg.LatentDim); err != nil {
			return fmt.Errorf("tts: seeding BOS: %w", err)
		}
		f.started = true
	}
	if err := f.uploadNoise(temperature); err != nil {
		return err
	}
	observe := f.tr.observeLayer != nil
	p, err := f.frameProgs.GetOr(observe, func() (*backend.Program, error) { return f.buildFrame(observe) })
	if err != nil {
		return fmt.Errorf("tts: frame program: %w", err)
	}
	return f.tr.advance(p, 1)
}

// Latent is the buffer the last launched frame leaves its latent in (also the next frame's input).
func (f *flowLM) Latent() backend.DevicePtr { return f.dLatentIn }

// EOS waits for the launched frame and reports whether its end-of-speech logit crossed the threshold.
func (f *flowLM) EOS() (bool, error) {
	eosLogit, err := f.readFloat(f.dEOS)
	if err != nil {
		return false, err
	}
	return eosLogit > f.cfg.EOSThreshold, nil
}

// Frame runs one frame to completion.
func (f *flowLM) Frame(temperature float32) (backend.DevicePtr, bool, error) {
	if err := f.LaunchFrame(temperature); err != nil {
		return nil, false, err
	}
	isEOS, err := f.EOS()
	if err != nil {
		return nil, false, err
	}
	return f.dLatentIn, isEOS, nil
}

// TODO: add comment
func (f *flowLM) uploadNoise(temperature float32) error {
	vals := f.noise
	for i := range vals {
		vals[i] = 0
	}
	if temperature > 0 {
		std := math.Sqrt(float64(temperature))
		for i := range vals {
			vals[i] = float32(f.rng.NormFloat64() * std)
		}
	}
	if err := f.ctx.Driver.MemcpyH2DAsync(f.dNoise, f32Bytes(vals), f.ctx.Stream); err != nil {
		return fmt.Errorf("tts: uploading flow noise: %w", err)
	}
	return nil
}

func (f *flowLM) readFloat(p backend.DevicePtr) (float32, error) {
	buf := make([]byte, 4)
	if err := f.ctx.Driver.MemcpyD2H(buf, p); err != nil {
		return 0, fmt.Errorf("tts: reading scalar: %w", err)
	}
	return math.Float32frombits(binary.LittleEndian.Uint32(buf)), nil
}

func (f *flowLM) Close() {
	if f == nil {
		return
	}
	if f.promptProgs != nil {
		f.promptProgs.Release()
	}
	if f.frameProgs != nil {
		f.frameProgs.Release()
	}
	f.head.Close()
	f.tr.Close()
	for _, p := range []backend.DevicePtr{f.dLatentIn, f.dTok, f.dHidden, f.dEOS, f.dNoise, f.dPrompt, f.dIds} {
		f.ctx.FreeBuf(p)
	}
	f.dLatentIn, f.dTok, f.dHidden, f.dEOS, f.dNoise, f.dPrompt, f.dIds = nil, nil, nil, nil, nil, nil, nil
}
