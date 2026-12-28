package llm

import (
	"fmt"
	"math"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// The sampler of the batched decode loop runs ON THE DEVICE (backend.RoundSampler,
// sampler_round_kernel): penalties, temperature, top-k / min-p / top-p, softmax, the
// categorical draw and the exact speculative / tree acceptance with residual
// resampling all execute in a kernel that reads the top-k candidates the two-stage
// top-k left on the device. The host only does bookkeeping here: it fills a small
// per-sequence parameter record (sampling config, history length, draft tree shape,
// RNG key) and reads back a few int32 per sequence (accepted count, emitted tokens).
// The old host implementation (softmax / sort / rand over 256 candidates per row) is
// kept only as a test oracle (batchedSamplerRef_test.go).
//
// Randomness is counter based: every uniform is a hash of (seed, sequence key,
// position, draw index), so a run is reproducible for a given seed and a sequence's
// tokens do not depend on launch order or on which other sequences share the batch.
// The seed is the first non-zero SamplingConfig.Seed of the rows, else drawn from the clock.
//
// Penalties see the last histCap generated tokens of a row (histCap =
// min(longest row budget, samplerHistoryCap)).

// samplerHistoryCap bounds the per-row history window the penalties look at.
const samplerHistoryCap = 8192

// deviceSampler holds the device buffers and host staging of one batched generation.
type deviceSampler struct {
	rs           backend.RoundSampler
	eng          backend.MathEngine
	progs        *backend.ProgramCache[sampleKey] // the compiled sampler round by shape and buffers
	rows         int
	tileMax      int
	k            int
	histCap      int
	seed         uint64
	dMeta, dTree backend.DevicePtr
	dHist, dOut  backend.DevicePtr
	dDummyF      backend.DevicePtr
	dDummyI      backend.DevicePtr
	meta, tree   []int32
	hist, out    []int32
	n, t         int // shape of the launch whose result is pending
}

// samplerSeed is the stream seed of a generation: the first seed a row asks
// for, else one from the clock. One seed serves the whole batch; the sequence
// key keeps the draws of the rows apart.
func samplerSeed(cfgs []text.SamplingConfig) uint64 {
	for _, c := range cfgs {
		if c.Seed != 0 {
			return intconv.Wrap[uint64](c.Seed)
		}
	}
	return uint64(time.Now().UnixNano())
}

// samplerHistCap sizes the history window for rows with these budgets and configs.
func samplerHistCap(cfgs []text.SamplingConfig, rowMax []int) int {
	capN := 0
	for i, c := range cfgs {
		if usesPenalty(c) && i < len(rowMax) {
			capN = max(capN, rowMax[i]+1)
		}
	}
	return min(capN, samplerHistoryCap)
}

func usesPenalty(c text.SamplingConfig) bool {
	return c.RepetitionPenalty > 1.0 || c.FrequencyPenalty != 0 || c.PresencePenalty != 0
}

// newDeviceSampler allocates the sampler buffers for up to rows sequences and tiles of
// tileMax slots, drawing from seed. own registers each buffer for release at the end of the generation.
func newDeviceSampler(driver backend.GPUDriver, eng backend.MathEngine, rows, tileMax, k, histCap int, seed uint64, own func(backend.DevicePtr) backend.DevicePtr) (*deviceSampler, error) {
	rs, ok := eng.(backend.RoundSampler)
	if !ok {
		return nil, fmt.Errorf("this platform's math engine has no device sampler (backend.RoundSampler)")
	}
	if k < 1 || k > backend.SamplerMaxCandidates {
		return nil, fmt.Errorf("device sampler handles 1..%d candidates per row, got %d", backend.SamplerMaxCandidates, k)
	}
	if tileMax < 1 || tileMax > backend.SamplerMaxTile {
		return nil, fmt.Errorf("device sampler handles tiles of at most %d slots, got %d", backend.SamplerMaxTile, tileMax)
	}
	d := &deviceSampler{rs: rs, eng: eng, progs: backend.NewProgramCache[sampleKey](nil), rows: rows, tileMax: tileMax, k: k, histCap: histCap, seed: seed,
		meta: make([]int32, rows*backend.SamplerMetaInts), tree: make([]int32, rows*2*tileMax),
		hist: make([]int32, rows*max(histCap, 1)), out: make([]int32, rows*backend.SamplerOutStride(tileMax))}
	alloc := func(bytes int) (backend.DevicePtr, error) {
		p, err := driver.Alloc(int64(max(bytes, 16)))
		if err != nil || p == nil {
			return nil, fmt.Errorf("alloc device sampler buffer (%d bytes): %v", bytes, err)
		}
		return own(p), nil
	}
	var err error
	if d.dMeta, err = alloc(len(d.meta) * 4); err != nil {
		return nil, err
	}
	if d.dTree, err = alloc(len(d.tree) * 4); err != nil {
		return nil, err
	}
	if d.dHist, err = alloc(len(d.hist) * 4); err != nil {
		return nil, err
	}
	if d.dOut, err = alloc(len(d.out) * 4); err != nil {
		return nil, err
	}
	if d.dDummyF, err = alloc(16); err != nil {
		return nil, err
	}
	if d.dDummyI, err = alloc(16); err != nil {
		return nil, err
	}
	return d, nil
}

// samplerRound is what one launch needs to know about the round's sequences.
type samplerRound struct {
	n, tile    int
	topV, topI backend.DevicePtr
	skip       func(s int) bool // finished or capped rows produce nothing
	cfg        []text.SamplingConfig
	history    [][]int32
	drafts     [][]int32    // chain draft tokens per row
	trees      []*tree.Tree // draft tree per row (nil: chain)
	pos        []int32      // position of the round's first token
	key        []int        // RNG stream key per row (the caller's row, stable across slot swaps)
	cons       *Constrainer // grammar rows (single-token steps only)
}

func f32bits(v float32) int32 { return intconv.Wrap[int32](math.Float32bits(v)) }

// launch fills the parameter records, uploads them and enqueues the sampler kernel on
// the stream behind the top-k.
func (d *deviceSampler) launch(ctx backend.DriverContext, r samplerRound) error {
	driver := ctx.Driver
	T, n := r.tile, r.n
	if T > d.tileMax || n > d.rows {
		return fmt.Errorf("device sampler: round of %d rows x %d slots exceeds the allocation (%d x %d)", n, T, d.rows, d.tileMax)
	}
	maxHist := 0
	anyHist := false
	for s := 0; s < n; s++ {
		m := d.meta[s*backend.SamplerMetaInts : (s+1)*backend.SamplerMetaInts]
		for i := range m {
			m[i] = 0
		}
		tr := d.tree[s*2*T : (s+1)*2*T]
		for i := range tr {
			tr[i] = 0
		}
		if r.skip(s) {
			m[backend.SamplerMetaFlags] = backend.SamplerFlagSkip
			continue
		}
		c := r.cfg[s]
		m[backend.SamplerMetaTopK] = intconv.To[int32](c.TopK)
		m[backend.SamplerMetaPos], m[backend.SamplerMetaKey] = r.pos[s], intconv.To[int32](r.key[s])
		m[backend.SamplerMetaTemp], m[backend.SamplerMetaTopP], m[backend.SamplerMetaMinP] = f32bits(c.Temperature), f32bits(c.TopP), f32bits(c.MinP)
		m[backend.SamplerMetaRep], m[backend.SamplerMetaFreq], m[backend.SamplerMetaPres] = f32bits(c.RepetitionPenalty), f32bits(c.FrequencyPenalty), f32bits(c.PresencePenalty)
		if usesPenalty(c) && d.histCap > 0 {
			h := r.history[s]
			if len(h) > d.histCap {
				h = h[len(h)-d.histCap:]
			}
			copy(d.hist[s*d.histCap:], h)
			m[backend.SamplerMetaHistLen] = intconv.To[int32](len(h))
			maxHist = max(maxHist, s*d.histCap+len(h))
			anyHist = true
		}
		switch {
		case T == 1 && r.cons.DeviceRow(s):
			m[backend.SamplerMetaFlags] = backend.SamplerFlagGrammar
		case r.trees != nil && r.trees[s] != nil:
			t := r.trees[s]
			m[backend.SamplerMetaNodes] = intconv.To[int32](t.Len())
			for i, nd := range t.Nodes {
				tr[i], tr[T+i] = nd.Token, nd.Parent+1
			}
		default:
			dr := r.drafts[s]
			m[backend.SamplerMetaNodes] = intconv.To[int32](len(dr))
			for i, tok := range dr {
				tr[i], tr[T+i] = tok, int32(i)
			}
		}
	}
	if err := driver.MemcpyH2D(d.dMeta, sliceAsBytes(d.meta[:n*backend.SamplerMetaInts])); err != nil {
		return fmt.Errorf("device sampler: upload parameters: %w", err)
	}
	if err := driver.MemcpyH2D(d.dTree, sliceAsBytes(d.tree[:n*2*T])); err != nil {
		return fmt.Errorf("device sampler: upload draft trees: %w", err)
	}
	if anyHist {
		if err := driver.MemcpyH2D(d.dHist, sliceAsBytes(d.hist[:maxHist])); err != nil {
			return fmt.Errorf("device sampler: upload history: %w", err)
		}
	}
	gScores, gIdx, gWidth := d.dDummyF, d.dDummyI, 1
	if T == 1 && r.cons != nil {
		if sc, ix, w := r.cons.DeviceBuffers(); sc != nil && ix != nil {
			gScores, gIdx, gWidth = sc, ix, w
		}
	}
	d.n, d.t = n, T
	args := backend.SampleRoundArgs{
		Rows: n, Tile: T, K: d.k, HistCap: max(d.histCap, 1), GramWidth: gWidth,
		TopV: r.topV, TopI: r.topI, Meta: d.dMeta, Tree: d.dTree, Hist: d.dHist,
		GramScores: gScores, GramIdx: gIdx, Out: d.dOut, Seed: d.seed,
	}
	// The round is a compiled program like the rest of the step: recorded once per (shape, buffers), replayed with one launch. Everything
	// that changes from round to round (parameters, trees, history) lives in the device buffers uploaded above.
	key := sampleKey{rows: n, tile: T, k: d.k, histCap: args.HistCap, gram: gWidth, topV: backend.KeyOf(r.topV), topI: backend.KeyOf(r.topI), gScores: backend.KeyOf(gScores), gIdx: backend.KeyOf(gIdx)}
	prog, err := d.progs.GetOr(key, func() (*backend.Program, error) {
		rec := backend.NewRec(d.eng, ctx)
		// The round's buffers travel inside the args struct, so the recorder cannot see them as slots. Declaring
		// them is what tells the platform the program touches them: without it the compiled form ordered the
		// top-k's writes against nothing and the sampler read the PREVIOUS round's candidates on Metal, so every
		// token came out twice.
		rec.Use(args.TopV, args.TopI, args.Meta, args.Tree, args.Hist, args.GramScores, args.GramIdx, args.Out)
		rec.Call("SampleRound", args)
		return rec.Build(nil)
	})
	if err != nil {
		return fmt.Errorf("device sampler: %w", err)
	}
	return prog.Launch()
}

// sampleKey names a compiled sampler round: its shape and the (offset) buffers it addresses.
type sampleKey struct {
	rows, tile, k, histCap, gram int
	topV, topI, gScores, gIdx    backend.PtrKey
}

// release frees the compiled rounds (the stream must be idle).
func (d *deviceSampler) release() {
	if d != nil && d.progs != nil {
		d.progs.Release()
	}
}

// read copies the launch's result records back (call after the stream is synchronized).
func (d *deviceSampler) read(driver backend.GPUDriver) error {
	stride := backend.SamplerOutStride(d.t)
	return driver.MemcpyD2H(sliceAsBytes(d.out[:d.n*stride]), d.dOut)
}

// result returns sequence s's record: accepted draft nodes, the emitted tokens, the
// accepted node indices in path order and the per-slot choices.
func (d *deviceSampler) result(s int) (accepted int, emitted []int32, path []int32, choice []int32) {
	T := d.t
	o := d.out[s*backend.SamplerOutStride(T) : (s+1)*backend.SamplerOutStride(T)]
	accepted = int(o[0])
	ne := min(int(o[1]), T)
	return accepted, o[2 : 2+ne], o[2+T : 2+T+min(accepted, T)], o[2+2*T : 2+3*T]
}
