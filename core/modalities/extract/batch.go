package extract

// The one extract path (GLiNER / GLiREL). Many texts are packed into one padding-free token axis sorted by length; every dense
// layer is ONE GemmBiasAct over the packed rows, the disentangled attention one DisentangledAttentionPacked per layer, both LSTM
// directions of all sequences one BiLSTMPacked, the span hidden layer one SpanHiddenPacked, the threshold + greedy NMS (SpanNMS)
// and the relation threshold (ThresholdCompact) device operations too. Every operation is a backend.MathEngine operation
// (platform/{cpu,rocm,cuda,metal}); nothing here is platform specific. All math runs on the device; the host only builds index
// arrays and turns the kept results into EntitySpan / Relation values.
//
// COMPILED EXECUTION (plan T6d-C). A batch is two programs, recorded once per SHAPE through prog.Plan and replayed with one
// host call each (HIP graph on ROCm, Metal ICB, CPU replay):
//
//	encoder stage  key (Tb, NTb, MLb):  embedding, every layer, the optional projection; writes the shared token buffer rt.tok
//	head stage     key (Bw, Wp, L|R, ...): prompt/word gathers, LSTM, span or pair representations, scores, SpanNMS / ThresholdCompact
//
// Everything that changes from batch to batch (token ids, the packed layout arrays, gather indices, boundaries) is DATA: it lives in
// one program-owned int32 buffer ("meta") that the host refills with ONE copy before the replay, and the results come back with one
// read. The shape scalars baked into the captured kernels (token count, tile count, longest sequence, sequence and word counts)
// are bucketed so a stream of differently sized batches hits few programs:
//
//   - tokens: Tb = T rounded up (16 buckets per octave); the surplus is a dummy tail of 16-token sequences (their rows are computed
//     and ignored; every packed op is row independent, so the rows of the real sequences are bitwise those of the unpadded batch);
//   - tiles: NTb = tiles rounded up, the surplus tiles repeat tile 0 (a duplicate tile writes the identical values);
//   - longest sequence: MLb from a short list that never crosses the shared-memory limit at which DisentangledAttentionPacked picks
//     another kernel (MaxLen only sizes shared memory);
//   - the head stage uses a STRIDED word axis: sequence k owns the words [k*Wp, k*Wp+len_k); Bw is the bucketed sequence count, padded
//     sequences have length 0. SpanNMS / BiLSTMPacked take (start, len) per sequence, so the padding rows are never read. The per-sequence
//     score GEMM (hipBLAS on the GPUs) is the one op whose result bits depend on its row count, so a GLiREL batch holds sequences of ONE entity
//     count (Ep = e exactly) and a GLiNER batch scores every sequence with the row count of its own word count (BatchOptions.WordSpread: the program lists them; a uniform
//     batch has Wp = n exactly): the GEMM keeps the shape the unbatched code gave it, and the results stay bit-identical to the pre-compiled path.
//
// No allocation happens inside a capture: scratch is the Plan arena, the buffers the programs share (rt.tok) are sized up front and
// growing them drops the cached programs.

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

const (
	maxEncPrograms  = 128 // cached encoder-stage programs per model
	maxHeadPrograms = 256 // cached head-stage programs per model
)

// encKey is the shape of an encoder-stage program.
type encKey struct{ T, NT, ML int }

// headKey is the shape of a head-stage program: kind 0 = GLiNER entities (n = labels), 1 = GLiREL relations (n = relation types,
// e = padded entities per sequence).
type headKey struct {
	kind uint8
	b, w int // padded sequence count, padded words per sequence
	n, e int
	thr  uint32 // math.Float32bits of the threshold (a scalar of the captured kernel)
	ns   string // GLiNER batches whose sequences differ in word count: the word count of every sequence (each is scored with its own row count); "" for a uniform batch
}

// stageAux are the buffers of a compiled stage the host talks to.
type stageAux struct {
	meta    backend.DevicePtr // int32 inputs, one H2D copy per run
	metaLen int               // number of int32 values
	res     backend.DevicePtr // symbolic result buffer(s), resolve with Compiled.Ptr
	res2    backend.DevicePtr
	res3    backend.DevicePtr
	scores  backend.DevicePtr // symbolic raw scores (read back only for probHook)
}

type batchRT struct {
	ctx    backend.DriverContext // Stream: the one stream every program of this runtime is captured on and replayed on
	eng    backend.MathEngine
	drv    backend.GPUDriver
	stream backend.Stream
	wType  backend.QuantType                    // weight type the platform's GemmBiasAct computes with
	half   map[backend.PtrKey]backend.DevicePtr // resident converted copies of fp32 weights (only when wType != fp32), keyed by the fp32 buffer view

	arena   *backend.Arena    // scratch shared by every cached program (they replay one after another on the one stream)
	tok     backend.DevicePtr // [tokRows, tokDim] float32: the encoder stage's output, the head stage's input (shared by every program)
	tokRows int
	tokDim  int

	encProgs  *prog.Cache[encKey]
	headProgs *prog.Cache[headKey]
	stats     *BatchStats
}

func newBatchRT(ctx backend.DriverContext, eng backend.MathEngine) (*batchRT, error) {
	rt := &batchRT{ctx: ctx, eng: eng, drv: ctx.Driver, wType: eng.GemmWeightType(), half: map[backend.PtrKey]backend.DevicePtr{},
		encProgs: prog.NewCache[encKey](maxEncPrograms), headProgs: prog.NewCache[headKey](maxHeadPrograms), stats: &BatchStats{}}
	ar, err := backend.NewArena(rt.drv, 0)
	if err != nil {
		return nil, err
	}
	rt.arena = ar
	if rt.ctx.Stream == nil { // one stream for all programs: replays are ordered with each other
		st, err := rt.drv.CreateStream()
		if err != nil {
			return nil, err
		}
		rt.stream, rt.ctx.Stream = st, st
	}
	return rt, nil
}

// bp is a Plan with the batch runtime's recording helpers.
type bp struct {
	rt *batchRT
	*prog.Plan
}

func (rt *batchRT) newPlan() *bp { return &bp{rt: rt, Plan: prog.NewPlan(rt.eng, rt.ctx)} }

// once records fn, compiles, replays once and waits (load-time work: weight conversion, constant tables).
func (rt *batchRT) once(fn func(b *bp) error) error {
	b := rt.newPlan()
	if err := fn(b); err != nil {
		return err
	}
	return b.RunOnce()
}

func (rt *batchRT) alloc(n int64) (backend.DevicePtr, error) { return rt.drv.Alloc(n) }

func (rt *batchRT) sync() error { return rt.drv.SynchronizeDevice() }

func (rt *batchRT) flush() {
	rt.encProgs.Release()
	rt.headProgs.Release()
}

// ensureTok makes the shared token buffer hold rows x dim floats; growing it drops every cached program (they point at the old one).
func (rt *batchRT) ensureTok(rows, dim int) error {
	if rt.tok != nil && rows <= rt.tokRows && dim == rt.tokDim {
		return nil
	}
	rows = max(rows, minTokRows, 2*rt.tokRows)
	rt.flush()
	if rt.tok != nil {
		_ = rt.drv.Free(rt.tok)
		rt.tok = nil
	}
	p, err := rt.drv.Alloc(int64(rows) * int64(dim) * 4)
	if err != nil {
		return err
	}
	rt.tok, rt.tokRows, rt.tokDim = p, rows, dim
	return nil
}

func (rt *batchRT) close() {
	_ = rt.sync()
	rt.flush()
	rt.arena.Free()
	for _, h := range rt.half {
		_ = rt.drv.Free(h)
	}
	rt.half = map[backend.PtrKey]backend.DevicePtr{}
	if rt.tok != nil {
		_ = rt.drv.Free(rt.tok)
		rt.tok = nil
	}
	if rt.stream != nil {
		_ = rt.drv.DestroyStream(rt.stream)
		rt.stream, rt.ctx.Stream = nil, nil
	}
}

// weight returns the weight w ([n,k] row-major fp32) in the platform's GEMM weight type; the converted copy is made once (a
// ConvertF32ToF16 program replayed once, never inside another program's capture: the recording only looks the copy up).
func (rt *batchRT) weight(w backend.DevicePtr, elems int) (backend.DevicePtr, error) {
	if rt.wType == backend.QUANT_FP_32 {
		return w, nil
	}
	if h, ok := rt.half[backend.KeyOf(w)]; ok {
		return h, nil
	}
	h, err := rt.drv.Alloc(int64(elems) * 2)
	if err != nil {
		return nil, err
	}
	if err := rt.once(func(b *bp) error {
		b.Call("ConvertF32ToF16", w, h, elems)
		return nil
	}); err != nil {
		_ = rt.drv.Free(h)
		return nil, err
	}
	rt.half[backend.KeyOf(w)] = h
	return h, nil
}

// f32 is a scratch buffer of n float32 values.
func (b *bp) f32(n int) backend.DevicePtr { return b.Scratch(int64(n) * 4) }

// gemmAct records c[m,n] = act(a[m,k] . w[n,k]^T + bias[n]); bias may be nil.
func (b *bp) gemmAct(a, w, bias, c backend.DevicePtr, m, k, n int, act backend.ActKind) {
	wp, err := b.rt.weight(w, n*k)
	if err != nil {
		b.Fail(err)
		return
	}
	b.Call("GemmBiasAct", a, wp, bias, c, m, k, n, act, b.rt.wType)
}

// minTokRows is the row capacity the shared token buffer starts with (the default token budget of a batch, bucketed up).
const minTokRows = 4096

// growArena is returned by buildProgram when the recorded program needs more scratch than the shared arena holds.
type growArena struct{ need int64 }

func (e growArena) Error() string {
	return fmt.Sprintf("extract: shared arena too small (%d bytes needed)", e.need)
}

// buildProgram compiles the recording b into the shared arena; growArena when that is too small.
func (rt *batchRT) buildProgram(b *bp) (*prog.Compiled, error) {
	need, nerr := b.ScratchBytes()
	b.SetArena(rt.arena)
	c, err := b.Build()
	if err != nil {
		if nerr == nil && need > rt.arena.Size() {
			return nil, growArena{need}
		}
		return nil, err
	}
	return c, nil
}

// growArena replaces the shared arena by one of at least need bytes; every cached program points into the old one and is dropped.
func (rt *batchRT) growArena(need int64) error {
	if err := rt.sync(); err != nil {
		return err
	}
	rt.flush()
	size := max(need, rt.arena.Size()+rt.arena.Size()/2, 64<<20) // x1.5: every growth drops the cached programs, a big overshoot costs memory
	rt.arena.Free()
	ar, err := backend.NewArena(rt.drv, size)
	if err != nil {
		rt.arena, _ = backend.NewArena(rt.drv, 0)
		return err
	}
	rt.arena = ar
	rt.stats.ArenaBytes = max(rt.stats.ArenaBytes, size)
	return nil
}

// getProgram returns the cached program of key k, recording and compiling it on first use (growing the arena when needed).
func getProgram[K comparable](rt *batchRT, cache *prog.Cache[K], k K, build func() (*prog.Compiled, error)) (*prog.Compiled, error) {
	for {
		c, err := cache.GetOr(k, build)
		var g growArena
		if errors.As(err, &g) {
			if err := rt.growArena(g.need); err != nil {
				return nil, err
			}
			continue
		}
		return c, err
	}
}
