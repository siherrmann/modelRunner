package tts

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// streamingTransformer is the decoder stack shared by Pocket TTS's two
// transformers: the flow LM (6 layers, 1024 wide, 16 heads, unbounded
// causal attention) and Mimi's decoder transformer (2 layers, 512 wide,
// 8 heads, a 250-frame sliding window, plus per-layer LayerScale).
//
// One token at a time, always. The reference implementation can run a
// whole text prompt through in one batched forward; this steps through it
// token by token instead, because the attention primitive available here
// takes a single query. That costs roughly 20-25 ms for a 50-token prompt
// and is the first thing to optimize if time-to-first-audio matters more
// than it does today -- a batched prefill needs an attention mask that is
// causal WITH AN OFFSET (the voice prefix is visible to every query, the
// text tokens only to their successors), which no current kernel has.
// Correctness first; the shape of the fix is written down so it does not
// have to be rediscovered.
type streamingTransformer struct {
	cfg    Config
	ctx    core.GPUContext
	layers []transformerLayer

	dModel, numHeads, headDim, ffDim int
	maxPeriod                        float32
	// context is the sliding-window span in positions, or 0 for
	// unbounded causal attention. Mimi's decoder transformer sets 250;
	// the flow LM has no limit.
	context int
	eps     float32

	// caches[l] holds layer l's K and V, POSITION-major
	// [capacity, numHeads, headDim] -- see backend's CachedSelfAttention
	// doc comment for why that layout and not head-major.
	caches   []kvPair
	capacity int
	// maxBatch is the widest StepBatch this transformer's scratch can
	// hold. The flow LM sizes it to a text chunk (prefill in one pass);
	// the codec's transformer sizes it to the frames one latent expands
	// into.
	maxBatch int
	// owned holds buffers this transformer allocated for itself --
	// today, the weight copies with LayerScale folded in. Weights
	// proper belong to *Weights and are not freed here.
	owned []backend.DevicePtr
	// pos is the next absolute position to write. It starts at a voice's
	// prefix length rather than zero.
	pos int

	scratch transformerScratch

	// state is the position block the recorded programs read (backend.StateBlock): one program per row count serves every
	// position, the host only rewrites the block before each replay.
	state *backend.StateBlock
	progs *backend.ProgramCache[stepKey]
	// dObs[l] snapshots layer l's output when observeLayer is set (allocated before the program is recorded).
	dObs []backend.DevicePtr

	// observeLayer, when set, is called with each layer's output as the
	// step runs. It exists so a test can compare the stack layer by
	// layer against a reference dump: comparing only the final hidden
	// state reports six layers at once and says nothing about which one
	// drifted. Nil in production, and the buffer it is handed is live
	// scratch that the next layer overwrites.
	//
	// rows is how many tokens that buffer holds, because a batched pass
	// hands over [rows, dModel] and a caller that reads only the first
	// row is silently comparing the wrong token.
	observeLayer func(layer, rows int, dX backend.DevicePtr)
}

type kvPair struct{ dK, dV backend.DevicePtr }

// recLinear records y = W x for ONE row (the GEMV kernel when the input width allows it, the matmul otherwise).
func recLinear(b *prog.Builder, dIn, dW, dOut backend.DevicePtr, inDim, outDim int) {
	if inDim%4 != 0 {
		b.MatMul(dIn, dW, dOut, 1, outDim, inDim, false, true)
		return
	}
	groups := uint32(32)
	if outDim < 32 {
		groups = intconv.To[uint32](outDim)
	}
	if groups == 0 {
		groups = 1
	}
	b.Dispatch(backend.KERNEL_GEMV_F32, [3]uint32{groups, 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{dIn, dW, dOut}, []any{intconv.To[uint32](inDim), intconv.To[uint32](outDim)})
}

// copyBytes is an asynchronous device-to-device copy on the context stream (data movement, no arithmetic).
func copyBytes(ctx core.GPUContext, src, dst backend.DevicePtr, n int) error {
	return ctx.Driver.MemcpyD2DAsync(dst, 0, src, 0, int64(n)*4, ctx.Stream)
}

// runOnce records, runs and waits for a one-time program (load-time work).
func runOnce(ctx core.GPUContext, record func(b *prog.Builder)) error {
	b := prog.New(ctx)
	record(b)
	return b.RunOnce()
}

// transformerLayer is one layer's weights. Nothing here is owned by this
// struct -- the buffers belong to Weights and outlive any session.
type transformerLayer struct {
	norm1W, norm1B backend.DevicePtr
	norm2W, norm2B backend.DevicePtr
	inProjW        backend.DevicePtr // [3*dModel, dModel], Q rows then K rows then V rows
	outProjW       backend.DevicePtr // [dModel, dModel]
	linear1W       backend.DevicePtr // [ffDim, dModel]
	linear2W       backend.DevicePtr // [dModel, ffDim]
	// layerScale1/2 are per-channel scales applied to each sub-block's
	// OUTPUT before the residual add (nn.Identity in the flow LM, a
	// learned [dModel] vector in Mimi's decoder transformer). nil means
	// no scaling, which is not the same as a vector of ones only in that
	// it skips a dispatch.
	layerScale1, layerScale2 backend.DevicePtr
}

// transformerScratch holds the per-step temporaries, allocated once per
// transformer rather than per step: a 6-layer step would otherwise take
// ~50 pool round-trips per 80 ms of audio, and the buffers are small and
// fixed-size.
type transformerScratch struct {
	dX     backend.DevicePtr // [1, dModel] running hidden state
	dNorm  backend.DevicePtr // [1, dModel]
	dQ     backend.DevicePtr // [1, dModel]
	dK     backend.DevicePtr // [1, dModel] this step's keys, rotated, before they are appended to the cache
	dV     backend.DevicePtr // [1, dModel] this step's values
	dAttn  backend.DevicePtr // [1, dModel]
	dProj  backend.DevicePtr // [1, dModel]
	dFF    backend.DevicePtr // [1, ffDim]
	dFFAct backend.DevicePtr // [1, ffDim]
}

func newStreamingTransformer(ctx core.GPUContext, cfg Config, layers []transformerLayer, dModel, numHeads, ffDim, context, capacity, maxBatch int, maxPeriod, eps float32) (*streamingTransformer, error) {
	if dModel%numHeads != 0 {
		return nil, fmt.Errorf("tts: dModel=%d is not divisible by numHeads=%d", dModel, numHeads)
	}
	if maxBatch < 1 {
		maxBatch = 1
	}
	t := &streamingTransformer{
		cfg:       cfg,
		ctx:       ctx,
		layers:    layers,
		dModel:    dModel,
		numHeads:  numHeads,
		headDim:   dModel / numHeads,
		ffDim:     ffDim,
		maxPeriod: maxPeriod,
		context:   context,
		eps:       eps,
		capacity:  capacity,
		maxBatch:  maxBatch,
		caches:    make([]kvPair, len(layers)),
	}

	perPos := int64(numHeads * t.headDim * 4)
	for l := range t.caches {
		dK, err := ctx.AllocBuf(perPos * int64(capacity))
		if err != nil {
			t.Close()
			return nil, fmt.Errorf("tts: allocating layer %d key cache: %w", l, err)
		}
		dV, err := ctx.AllocBuf(perPos * int64(capacity))
		if err != nil {
			ctx.FreeBuf(dK)
			t.Close()
			return nil, fmt.Errorf("tts: allocating layer %d value cache: %w", l, err)
		}
		t.caches[l] = kvPair{dK: dK, dV: dV}
	}

	alloc := func(n int) (backend.DevicePtr, error) { return ctx.AllocBuf(int64(n*maxBatch) * 4) }
	var err error
	for _, spec := range []struct {
		dst *backend.DevicePtr
		n   int
	}{
		{&t.scratch.dX, dModel}, {&t.scratch.dNorm, dModel}, {&t.scratch.dQ, dModel},
		{&t.scratch.dAttn, dModel}, {&t.scratch.dProj, dModel}, {&t.scratch.dK, dModel}, {&t.scratch.dV, dModel},
		{&t.scratch.dFF, ffDim}, {&t.scratch.dFFAct, ffDim},
	} {
		if *spec.dst, err = alloc(spec.n); err != nil {
			t.Close()
			return nil, err
		}
	}

	if t.state, err = backend.NewStateBlock(ctx.Driver); err != nil {
		t.Close()
		return nil, err
	}
	t.progs = backend.NewProgramCache(func(k stepKey) (*backend.Program, error) { return t.buildStep(k) })

	if err := t.foldLayerScales(); err != nil {
		t.Close()
		return nil, err
	}
	return t, nil
}

func (t *streamingTransformer) foldLayerScales() error {
	b := prog.New(t.ctx)
	if err := b.Err(); err != nil {
		return fmt.Errorf("tts: %w", err)
	}
	scaleInto := func(w, scale backend.DevicePtr, rows, cols int) (backend.DevicePtr, error) {
		dst, err := t.ctx.AllocBuf(int64(rows*cols) * 4)
		if err != nil {
			return nil, err
		}
		t.owned = append(t.owned, dst)
		b.RowScale(w, scale, dst, rows, cols)
		return dst, nil
	}
	for l := range t.layers {
		layer := &t.layers[l]
		if layer.layerScale1 != nil {
			w, err := scaleInto(layer.outProjW, layer.layerScale1, t.dModel, t.dModel)
			if err != nil {
				return err
			}
			layer.outProjW, layer.layerScale1 = w, nil
		}
		if layer.layerScale2 != nil {
			w, err := scaleInto(layer.linear2W, layer.layerScale2, t.dModel, t.ffDim)
			if err != nil {
				return err
			}
			layer.linear2W, layer.layerScale2 = w, nil
		}
	}
	if b.Len() == 0 {
		return nil
	}
	return b.RunOnce()
}

// recProject records one projection y = W x: the GEMV for a single row, the matmul for a batch.
func (t *streamingTransformer) recProject(b *prog.Builder, dIn, dW, dOut backend.DevicePtr, rows, inDim, outDim int) {
	if rows == 1 {
		recLinear(b, dIn, dW, dOut, inDim, outDim)
		return
	}
	b.MatMul(dIn, dW, dOut, rows, outDim, inDim, false, true)
}

// TODO: add comment
func (t *streamingTransformer) SeedKV(k, v [][]float32, prefixLen int) error {
	if len(k) != len(t.layers) || len(v) != len(t.layers) {
		return fmt.Errorf("tts: voice has %d layers, transformer has %d", len(k), len(t.layers))
	}
	if prefixLen > t.capacity {
		return fmt.Errorf("tts: voice prefix (%d positions) exceeds cache capacity (%d)", prefixLen, t.capacity)
	}
	want := prefixLen * t.numHeads * t.headDim
	for l := range t.layers {
		if len(k[l]) != want || len(v[l]) != want {
			return fmt.Errorf("tts: voice layer %d has %d/%d floats, want %d", l, len(k[l]), len(v[l]), want)
		}
		if err := t.ctx.Driver.MemcpyH2D(t.caches[l].dK, f32Bytes(k[l])); err != nil {
			return fmt.Errorf("tts: seeding layer %d keys: %w", l, err)
		}
		if err := t.ctx.Driver.MemcpyH2D(t.caches[l].dV, f32Bytes(v[l])); err != nil {
			return fmt.Errorf("tts: seeding layer %d values: %w", l, err)
		}
	}
	t.pos = prefixLen
	if err := t.ctx.Driver.SynchronizeDevice(); err != nil {
		return fmt.Errorf("tts: synchronizing after voice seed: %w", err)
	}
	return nil
}

// TODO: add comment
func (t *streamingTransformer) Pos() int { return t.pos }

// TODO: add comment
func (t *streamingTransformer) Step(dIn backend.DevicePtr) (backend.DevicePtr, error) {
	return t.StepBatch(dIn, 1)
}

func (t *streamingTransformer) StepBatch(dIn backend.DevicePtr, rows int) (backend.DevicePtr, error) {
	if err := t.prepare(rows); err != nil {
		return nil, err
	}
	p, err := t.progs.Get(stepKey{rows: rows, observe: t.observeLayer != nil})
	if err != nil {
		return nil, fmt.Errorf("tts: transformer step program: %w", err)
	}
	if err := copyBytes(t.ctx, dIn, t.scratch.dX, rows*t.dModel); err != nil {
		return nil, fmt.Errorf("tts: staging input: %w", err)
	}
	if err := t.advance(p, rows); err != nil {
		return nil, err
	}
	return t.scratch.dX, nil
}

// prepare validates a step of rows rows and allocates what the program must not allocate while it is captured.
func (t *streamingTransformer) prepare(rows int) error {
	if rows < 1 {
		return fmt.Errorf("tts: StepBatch needs at least one row")
	}
	if rows > t.maxBatch {
		return fmt.Errorf("tts: StepBatch of %d rows exceeds the scratch width of %d", rows, t.maxBatch)
	}
	if t.pos+rows > t.capacity {
		return fmt.Errorf("tts: KV cache would overflow at %d positions (capacity %d)", t.pos+rows, t.capacity)
	}
	if t.observeLayer != nil && t.dObs == nil {
		for range t.layers {
			p, err := t.ctx.AllocBuf(int64(t.maxBatch*t.dModel) * 4)
			if err != nil {
				return err
			}
			t.dObs = append(t.dObs, p)
		}
	}
	return nil
}

// advance publishes the position, replays a program that contains a recordStep of rows rows, and moves the position on.
//
// It first waits for the replays already launched. The state block is one buffer that every replay reads, and on Metal
// the upload is a host write into shared memory, not a copy in stream order: a replay launched before it but not yet
// run would read the NEXT position. That is what the flow LM did when its first frame followed the text prompt with
// no read in between: the prompt ran at the frame's position, the frame overwrote its first token's keys, and the
// end-of-speech head fired after a few frames.
func (t *streamingTransformer) advance(p *backend.Program, rows int) error {
	if err := t.ctx.Driver.SynchronizeDevice(); err != nil {
		return fmt.Errorf("tts: waiting for the previous step: %w", err)
	}
	t.state.Set(backend.StateTokenPos, intconv.To[int32](t.pos))
	if err := t.state.Upload(t.ctx.Stream); err != nil {
		return fmt.Errorf("tts: uploading position: %w", err)
	}
	if err := p.Launch(); err != nil {
		return fmt.Errorf("tts: transformer step: %w", err)
	}
	if t.observeLayer != nil {
		for l := range t.layers {
			t.observeLayer(l, rows, t.dObs[l])
		}
	}
	t.pos += rows
	return nil
}

// stepKey is the shape of a transformer step program: the row count (positions are read from the state block).
type stepKey struct {
	rows    int
	observe bool
}

func (t *streamingTransformer) buildStep(k stepKey) (*backend.Program, error) {
	b := prog.New(t.ctx)
	t.recordStep(b, k.rows, k.observe)
	return b.Build()
}

// recordStep records one decoder step over rows rows of scratch.dX (already staged) at the position held in the state block.
func (t *streamingTransformer) recordStep(b *prog.Builder, rows int, observe bool) {
	s := t.scratch
	scale := ops.AttentionScale(t.headDim)
	st := t.state.Ptr()
	rowElems := t.numHeads * t.headDim
	rowBytes := int64(t.dModel*t.dModel) * 4
	for l, layer := range t.layers {
		b.LayerNorm(layer.norm1W, layer.norm1B, s.dX, s.dNorm, rows, t.dModel, t.eps)

		wQ := layer.inProjW.Offset(0, rowBytes)
		wK := layer.inProjW.Offset(rowBytes, rowBytes)
		wV := layer.inProjW.Offset(2*rowBytes, rowBytes)
		t.recProject(b, s.dNorm, wQ, s.dQ, rows, t.dModel, t.dModel)
		t.recProject(b, s.dNorm, wK, s.dK, rows, t.dModel, t.dModel)
		t.recProject(b, s.dNorm, wV, s.dV, rows, t.dModel, t.dModel)

		b.Call("RoPEInterleavedBatchedDev", s.dQ, s.dK, st, rows, t.numHeads, t.numHeads, t.headDim, t.maxPeriod)
		b.Call("WriteRowsDev", s.dK, t.caches[l].dK, st, rows, rowElems)
		b.Call("WriteRowsDev", s.dV, t.caches[l].dV, st, rows, rowElems)
		b.Call("CachedSelfAttentionBatchedDev", s.dQ, t.caches[l].dK, t.caches[l].dV, s.dAttn, st,
			t.numHeads, t.headDim, t.capacity, rows, t.context, scale)

		t.recProject(b, s.dAttn, layer.outProjW, s.dProj, rows, t.dModel, t.dModel)
		b.ResidualAdd(s.dX, s.dProj, rows*t.dModel)

		b.LayerNorm(layer.norm2W, layer.norm2B, s.dX, s.dNorm, rows, t.dModel, t.eps)
		t.recProject(b, s.dNorm, layer.linear1W, s.dFF, rows, t.dModel, t.ffDim)
		b.GELUTanh(s.dFF, s.dFFAct, rows*t.ffDim)
		t.recProject(b, s.dFFAct, layer.linear2W, s.dProj, rows, t.ffDim, t.dModel)
		b.ResidualAdd(s.dX, s.dProj, rows*t.dModel)

		if observe {
			b.Copy(s.dX, t.dObs[l], int64(rows*t.dModel)*4)
		}
	}
}

// TODO: add comment
func (t *streamingTransformer) Close() {
	if t == nil {
		return
	}
	if t.progs != nil {
		t.progs.Release()
	}
	t.state.Free()
	t.state = nil
	for _, c := range t.caches {
		t.ctx.FreeBuf(c.dK)
		t.ctx.FreeBuf(c.dV)
	}
	t.caches = nil
	for _, p := range []backend.DevicePtr{
		t.scratch.dX, t.scratch.dNorm, t.scratch.dQ, t.scratch.dK, t.scratch.dV,
		t.scratch.dAttn, t.scratch.dProj, t.scratch.dFF, t.scratch.dFFAct,
	} {
		t.ctx.FreeBuf(p)
	}
	for _, p := range t.dObs {
		t.ctx.FreeBuf(p)
	}
	t.dObs = nil
	for _, p := range t.owned {
		t.ctx.FreeBuf(p)
	}
	t.owned = nil
	t.scratch = transformerScratch{}
}
