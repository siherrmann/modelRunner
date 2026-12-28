package embed

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	defaultBatchTokens = 4096  // tokens per packed batch
	maxItemTokens      = 32768 // longest single input (the batch buffers grow to fit it); longer ones are an error
)

// BatchStats are the phase timings of the last Run.
type BatchStats struct {
	Items, Unique, Tokens, UniqueTokens, Batches int
	Programs                                     int           // compiled programs (graphs/ICBs) built during this Run (one per new batch shape)
	Tokenize                                     time.Duration // parallel tokenization + de-duplication
	Compile                                      time.Duration // building + capturing programs of new batch shapes (part of Host)
	Host                                         time.Duration // building the structural arrays and enqueueing every replay (host side)
	Wait                                         time.Duration // host blocked on the device after the last launch (GPU tail incl. readback)
	Readback                                     time.Duration
	Total                                        time.Duration
}

// gemma2Batch is the batched, packed (varlen, padding-free) EmbeddingGemma 2 forward: THE way EmbeddingGemma 2
// embeds anything. The platform independent part lives here and in egprogram.go: length-sorted padding-free batches,
// de-duplication of identical token sequences, media towers filling soft-token rows, the layer sequence as an op list
// compiled per batch shape (graph / ICB) and replayed, enqueueing every batch back to back without a host/device
// sync, one read-back at the end. The platform (egPlatform) supplies the math kernels, the GEMM and the compiler.
// Weights are cast once to the platform's compute dtype (fp16 on the GPUs, fp32 on the CPU) and fused (q|k|v,
// gate|up); the residual stream is fp32. Every FLOP runs through the platform's kernels; the host only builds
// structural arrays (ids, positions, sequence boundaries) and hashes ids for the de-duplication.
type gemma2Batch struct {
	e      *gemma2Embedder
	t      *gemma2Text
	drv    backend.GPUDriver
	stream backend.Stream
	eng    backend.MathEngine
	ctx    backend.DriverContext
	eb     int // bytes per compute-dtype (activation) element: eng.ActivationDType().Size()

	slots map[backend.PtrKey]backend.Slot // Ext slots of the recording in progress, by buffer view

	// compute-dtype weights, per layer
	wqkv, wo, wgu, wdown, wpleGate, wpleProj []backend.DevicePtr
	wpleIn                                   backend.DevicePtr            // pleProjection / sqrt(hidden), [L*P, H]
	invFreq                                  map[[2]int]backend.DevicePtr // (headDim, theta bits) -> theta^(-2t/hd) table
	weightAllocs                             []backend.DevicePtr

	capT, capS int // capacity of the per-batch buffers (padded tokens / padded sequences)
	maxQKV     int
	maxAttn    int
	actAllocs  []backend.DevicePtr
	// structural inputs of the current batch: ONE buffer, refilled by one copy per batch (layout: egStructLayout)
	bStruct backend.DevicePtr
	// activations
	dEmb32, dEmb16, dH32, dH16, dN16, dQKV, dAttn, dO32, dGU, dG16, dD32 backend.DevicePtr
	dPli32, dPli16, dPg16, dPp32                                         backend.DevicePtr
	dN32, dPooled, dProj                                                 backend.DevicePtr

	lookC, bodyC *backend.ProgramCache[egShape] // compiled programs by padded batch shape (lookup stage, layer stage)
	rec          *backend.Rec                   // the program being recorded
	compileTime  time.Duration
	compiled     int
}

func newGemma2Batch(e *gemma2Embedder) (*gemma2Batch, error) {
	if e.g.Engine == nil {
		return nil, fmt.Errorf("embed: EmbeddingGemma 2 has no batched implementation for platform %q (no math engine)", e.g.Driver.Name())
	}
	b := &gemma2Batch{e: e, t: e.txt, drv: e.g.Driver, stream: e.stream, eng: e.g.Engine,
		ctx: backend.DriverContext{Driver: e.g.Driver, Stream: e.stream}, eb: e.g.Engine.ActivationDType().Size(),
	}
	b.lookC = backend.NewProgramCache(b.buildLook)
	b.bodyC = backend.NewProgramCache(b.buildBody)
	if err := b.setupWeights(); err != nil {
		b.Close()
		return nil, err
	}
	b.t.dropProjections() // the fused copy is complete (setupWeights waited for it): the f32 originals are dead weight
	return b, nil
}

func (b *gemma2Batch) Close() {
	b.dropPrograms()
	for _, p := range b.weightAllocs {
		if p != nil {
			_ = b.drv.Free(p)
		}
	}
	b.weightAllocs = nil
	b.freeActs()
}

func (b *gemma2Batch) dropPrograms() {
	b.lookC.Release()
	b.bodyC.Release()
}

func (b *gemma2Batch) freeActs() {
	for _, p := range b.actAllocs {
		if p != nil {
			_ = b.drv.Free(p)
		}
	}
	b.actAllocs = nil
}

func (b *gemma2Batch) allocWeight(bytes int64) (backend.DevicePtr, error) {
	p, err := b.drv.Alloc(bytes)
	if err == nil {
		b.weightAllocs = append(b.weightAllocs, p)
	}
	return p, err
}

func (b *gemma2Batch) setupWeights() error {
	t := b.t
	H, P := t.hidden, t.pleDim
	inter := t.cfg.Text.IntermediateSize
	L := len(t.layers)
	eb := int64(b.eb)
	var err error
	mk := func(elems int64) backend.DevicePtr {
		if err != nil {
			return nil
		}
		var p backend.DevicePtr
		p, err = b.allocWeight(elems * eb)
		return p
	}
	b.beginRec()
	b.wqkv, b.wo, b.wgu = make([]backend.DevicePtr, L), make([]backend.DevicePtr, L), make([]backend.DevicePtr, L)
	b.wdown, b.wpleGate, b.wpleProj = make([]backend.DevicePtr, L), make([]backend.DevicePtr, L), make([]backend.DevicePtr, L)
	for i := range t.layers {
		l := &t.layers[i]
		nq, nk := t.nHeads*l.headDim, l.nKVHeads*l.headDim
		b.wqkv[i] = mk(int64(nq+2*nk) * int64(H))
		b.wo[i] = mk(int64(H) * int64(nq))
		b.wgu[i] = mk(int64(2*inter) * int64(H))
		b.wdown[i] = mk(int64(H) * int64(inter))
		b.wpleGate[i] = mk(int64(P) * int64(H))
		b.wpleProj[i] = mk(int64(H) * int64(P))
		if err != nil {
			return err
		}
		for _, c := range []struct {
			src  backend.DevicePtr
			dst  backend.DevicePtr
			off  int64
			elem int64
		}{
			{l.wq, b.wqkv[i], 0, int64(nq) * int64(H)},
			{l.wk, b.wqkv[i], int64(nq) * int64(H), int64(nk) * int64(H)},
			{l.wv, b.wqkv[i], int64(nq+nk) * int64(H), int64(nk) * int64(H)},
			{l.wo, b.wo[i], 0, int64(H) * int64(nq)},
			{l.gate, b.wgu[i], 0, int64(inter) * int64(H)},
			{l.up, b.wgu[i], int64(inter) * int64(H), int64(inter) * int64(H)},
			{l.down, b.wdown[i], 0, int64(H) * int64(inter)},
			{l.pleGate, b.wpleGate[i], 0, int64(P) * int64(H)},
			{l.pleProj, b.wpleProj[i], 0, int64(H) * int64(P)},
		} {
			b.cast(c.src, c.dst.Offset(c.off*eb, c.elem*eb), c.elem, 1)
		}
		key := [2]int{l.headDim, int(math.Float32bits(l.ropeTheta))}
		if b.invFreq == nil {
			b.invFreq = map[[2]int]backend.DevicePtr{}
		}
		if b.invFreq[key] == nil {
			p, aerr := b.allocWeight(int64(l.headDim/2) * 4)
			if aerr != nil {
				return aerr
			}
			b.rec.Call("RoPEInvFreq", b.slot(p), l.headDim, l.ropeTheta)
			b.invFreq[key] = p
		}
		b.maxQKV = max(b.maxQKV, nq+2*nk)
		b.maxAttn = max(b.maxAttn, nq)
	}
	// per-layer-input projection with the 1/sqrt(hidden) scale folded into the cast
	b.wpleIn = mk(int64(L) * int64(P) * int64(H))
	if err != nil {
		return err
	}
	b.cast(t.pleProjection, b.wpleIn, int64(L)*int64(P)*int64(H), float32(1/math.Sqrt(float64(H))))
	return b.runOnce()
}

// egLayout is the byte layout of the structural buffer for a padded shape: ids, pos (T each), seqStart, seqLen
// (S each), then the four tile arrays (tiles() each), all int32.
type egLayout struct {
	ids, pos, seqStart, seqLen, tok0, cnt, ss, sl int64
	total                                         int64 // bytes
}

func egStructLayout(sh egShape) egLayout {
	T, S, R := int64(sh.T)*4, int64(sh.S)*4, int64(sh.tiles())*4
	var l egLayout
	l.ids = 0
	l.pos = l.ids + T
	l.seqStart = l.pos + T
	l.seqLen = l.seqStart + S
	l.tok0 = l.seqLen + S
	l.cnt = l.tok0 + R
	l.ss = l.cnt + R
	l.sl = l.ss + R
	l.total = l.sl + R
	return l
}

func (b *gemma2Batch) structPtr(off int64, elems int) backend.DevicePtr {
	return b.bStruct.Offset(off, int64(elems)*4)
}

// ensureCap makes the per-batch buffers hold shapes up to T padded tokens in S padded sequences (grows, never
// shrinks). Growing invalidates the compiled programs (their buffer addresses are baked in). The device is drained
// first: a previous Run's work has completed by its read-back, but a failed Run may leave launches in flight.
func (b *gemma2Batch) ensureCap(T, S int) error {
	if T <= b.capT && S <= b.capS {
		return nil
	}
	T, S = max(T, b.capT), max(S, b.capS)
	if err := b.drv.SynchronizeDevice(); err != nil {
		return err
	}
	b.dropPrograms()
	b.freeActs()
	b.capT, b.capS = 0, 0
	t := b.t
	H, P, inter := t.hidden, t.pleDim, t.cfg.Text.IntermediateSize
	Tt, St, eb := int64(T), int64(S), int64(b.eb)
	for _, a := range []struct {
		dst   *backend.DevicePtr
		bytes int64
	}{
		{&b.bStruct, egStructLayout(egShape{T, S}).total},
		{&b.dEmb32, Tt * int64(H) * 4}, {&b.dEmb16, Tt * int64(H) * eb}, {&b.dH32, Tt * int64(H) * 4}, {&b.dH16, Tt * int64(H) * eb},
		{&b.dN16, Tt * int64(H) * eb}, {&b.dQKV, Tt * int64(b.maxQKV) * eb}, {&b.dAttn, Tt * int64(b.maxAttn) * eb},
		{&b.dO32, Tt * int64(H) * 4}, {&b.dGU, Tt * int64(2*inter) * eb}, {&b.dG16, Tt * int64(inter) * eb}, {&b.dD32, Tt * int64(H) * 4},
		{&b.dPli32, Tt * int64(P) * 4}, {&b.dPli16, Tt * int64(P) * eb}, {&b.dPg16, Tt * int64(P) * eb}, {&b.dPp32, Tt * int64(H) * 4},
		{&b.dN32, Tt * int64(H) * 4}, {&b.dPooled, St * int64(H) * 4}, {&b.dProj, St * int64(t.embDim) * 4},
	} {
		p, err := b.drv.Alloc(a.bytes)
		if err != nil {
			b.freeActs()
			return fmt.Errorf("embed: batch buffers for %d tokens: %w", T, err)
		}
		b.actAllocs = append(b.actAllocs, p)
		*a.dst = p
	}
	b.capT, b.capS = T, S
	return nil
}

// packUnit is one distinct input after tokenization: a token sequence, its media (nil for text-only), and every
// original item position that shares it.
type packUnit struct {
	ids   []int32
	spans []mediaSpan
	item  *EmbedItem
	orig  []int
}

func hasMedia(it *EmbedItem) bool { return len(it.Images) > 0 || len(it.Audio) > 0 }

// embedItems embeds items (text, code, images, audio, mixed); the result order matches items. maxTokens is the
// packed batch size in tokens (0 = default 4096; an input longer than that gets a batch of its own).
func (b *gemma2Batch) embedItems(ctx context.Context, items []EmbedItem, maxTokens int) ([][]float32, BatchStats, error) {
	var st BatchStats
	t0 := time.Now()
	e := b.e
	st.Items = len(items)
	if maxTokens <= 0 {
		maxTokens = defaultBatchTokens
	}
	b.compileTime, b.compiled = 0, 0

	// 1. tokenize. Text-only items in parallel (the tokenizer only reads shared tables); items with media serially,
	// because building their ids lazily loads the media towers.
	ids := make([][]int32, len(items))
	spans := make([][]mediaSpan, len(items))
	errs := make([]error, len(items))
	var wg sync.WaitGroup
	next := make(chan int, 256)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				ids[i], spans[i], errs[i] = e.buildIDs(items[i])
			}
		}()
	}
	for i := range items {
		if !hasMedia(&items[i]) {
			next <- i
		}
	}
	close(next)
	for i := range items {
		if hasMedia(&items[i]) {
			ids[i], spans[i], errs[i] = e.buildIDs(items[i])
		}
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return nil, st, fmt.Errorf("embed: input %d: %w", i, err)
		}
		if len(ids[i]) > maxItemTokens {
			return nil, st, fmt.Errorf("embed: input %d has %d tokens; the batched path supports at most %d tokens per input", i, len(ids[i]), maxItemTokens)
		}
	}

	// 2. de-duplicate identical id sequences (text-only items; an item with media is always its own unit)
	uniq := make([]*packUnit, 0, len(items))
	byHash := map[uint64][]int{}
	for i, s := range ids {
		st.Tokens += len(s)
		if hasMedia(&items[i]) {
			uniq = append(uniq, &packUnit{ids: s, spans: spans[i], item: &items[i], orig: []int{i}})
			continue
		}
		h := fnv.New64a()
		var w [4]byte
		for _, v := range s {
			w[0], w[1], w[2], w[3] = intconv.Wrap[byte](v), intconv.Wrap[byte](v>>8), intconv.Wrap[byte](v>>16), intconv.Wrap[byte](v>>24)
			_, _ = h.Write(w[:])
		}
		key := h.Sum64()
		found := -1
		for _, u := range byHash[key] {
			if equalIDs(uniq[u].ids, s) {
				found = u
				break
			}
		}
		if found < 0 {
			found = len(uniq)
			uniq = append(uniq, &packUnit{ids: s})
			byHash[key] = append(byHash[key], found)
		}
		uniq[found].orig = append(uniq[found].orig, i)
	}
	st.Unique = len(uniq)
	longest := 0
	for _, u := range uniq {
		st.UniqueTokens += len(u.ids)
		longest = max(longest, len(u.ids))
	}
	st.Tokenize = time.Since(t0)

	// 3. length-sorted packed batches, enqueued back to back (no host/device sync until the end)
	h0 := time.Now()
	order := make([]int, len(uniq))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, c int) bool { return len(uniq[order[a]].ids) > len(uniq[order[c]].ids) })

	limit := max(maxTokens, longest)
	if err := b.ensureCap((limit+egTokGran-1)/egTokGran*egTokGran, limit/2+2); err != nil {
		return nil, st, err
	}
	dim := b.t.embDim
	dRes, err := b.drv.Alloc(int64(len(uniq)) * int64(dim) * 4)
	if err != nil {
		return nil, st, err
	}
	defer func() { _ = b.drv.Free(dRes) }()
	resRow := make([]int, len(uniq)) // row of each unique item inside dRes

	row := 0
	for i := 0; i < len(order); {
		select {
		case <-ctx.Done():
			_ = b.drv.SynchronizeDevice()
			return nil, st, ctx.Err()
		default:
		}
		var batch []*packUnit
		tokens := 0
		for i < len(order) {
			u := uniq[order[i]]
			if tokens+len(u.ids) > limit || len(batch) >= b.capS-1 { // one sequence slot is reserved for the padding sequence
				break
			}
			resRow[order[i]] = row + len(batch)
			batch = append(batch, u)
			tokens += len(u.ids)
			i++
		}
		if len(batch) == 0 {
			return nil, st, fmt.Errorf("embed: batch empty (internal: input does not fit the %d-token batch)", limit)
		}
		if err := b.runBatch(batch, dRes, row); err != nil {
			_ = b.drv.SynchronizeDevice()
			return nil, st, err
		}
		row += len(batch)
		st.Batches++
	}
	st.Host = time.Since(h0)
	st.Compile, st.Programs = b.compileTime, b.compiled

	// 4. read the vectors back once (this waits for the device)
	rb0 := time.Now()
	flat := make([]float32, len(uniq)*dim)
	if err := backend.ReadSlice(b.drv, dRes, flat); err != nil {
		return nil, st, err
	}
	st.Readback = time.Since(rb0)
	st.Wait = st.Readback
	out := make([][]float32, len(items))
	for u, it := range uniq {
		vec := flat[resRow[u]*dim : (resRow[u]+1)*dim]
		for _, o := range it.orig {
			out[o] = append([]float32(nil), vec...)
		}
	}
	st.Total = time.Since(t0)
	return out, st, nil
}

func equalIDs(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// fillMedia runs the media towers of u and writes their soft tokens into the embedding rows reserved for them.
func (b *gemma2Batch) fillMedia(u *packUnit, off int) error {
	H := b.t.hidden
	sr := u.item.AudioSampleRate
	if sr == 0 {
		sr = 16000
	}
	for _, s := range u.spans {
		var dTok backend.DevicePtr
		var got int
		var err error
		if s.audio {
			dTok, got, err = b.e.audio.Encode(u.item.Audio[s.index], sr)
		} else {
			dTok, got, err = b.e.vision.Encode(u.item.Images[s.index])
		}
		if err != nil {
			return err
		}
		if got != s.n {
			_ = b.drv.Free(dTok)
			return fmt.Errorf("embed: media tower produced %d soft tokens, prompt reserved %d", got, s.n)
		}
		err = b.drv.MemcpyD2D(b.dEmb32, int64((off+s.start)*H*4), dTok, 0, int64(s.n*H*4))
		_ = b.drv.Free(dTok)
		if err != nil {
			return err
		}
	}
	return nil
}

// buildProgram records and compiles the two stages of a batch shape: the embedding lookup (separate so media
// towers can fill soft-token rows between it and the layers) and everything after it up to the L2-normalised
// vectors in dProj.
func (b *gemma2Batch) buildLook(sh egShape) (*backend.Program, error) {
	t := b.t
	H := t.hidden
	b.beginRec()
	ids, scale := b.slot(b.structPtr(egStructLayout(sh).ids, sh.T)), float32(math.Sqrt(float64(H)))
	if t.embedType == backend.QUANT_FP_32 {
		b.rec.Call("EmbeddingLookupScaled", ids, b.slot(t.embedTokens), b.slot(b.dEmb32), sh.T, H, scale)
	} else {
		b.rec.Call("BatchEmbeddingLookup", b.slot(t.embedTokens), b.slot(b.dEmb32), ids, sh.T, H, t.embedType, scale)
	}
	return b.endRec()
}

func (b *gemma2Batch) buildBody(sh egShape) (*backend.Program, error) {
	b.beginRec()
	if err := b.recordBody(sh); err != nil {
		b.rec, b.slots = nil, nil
		return nil, err
	}
	p, err := b.endRec()
	if err == nil {
		b.compiled++
	}
	return p, err
}

// recordBody records the layer sequence for a padded shape: residual init, the 24 layers, final norm, mean pool
// (linear, so it commutes with the embedding projection), 512->768 projection, L2 norm.
func (b *gemma2Batch) recordBody(sh egShape) error {
	t := b.t
	tc := &t.cfg.Text
	H, P := t.hidden, t.pleDim
	inter := tc.IntermediateSize
	eps := tc.RMSNormEps
	T, S := sh.T, sh.S
	lay := egStructLayout(sh)
	pos := b.structPtr(lay.pos, T)
	seqStart, seqLen := b.structPtr(lay.seqStart, S), b.structPtr(lay.seqLen, S)
	tiles := sh.tiles()
	tok0, cnt, ss, sl := b.structPtr(lay.tok0, tiles), b.structPtr(lay.cnt, tiles), b.structPtr(lay.ss, tiles), b.structPtr(lay.sl, tiles)

	n := int64(T) * int64(H)
	b.copyF32(b.dH32, b.dEmb32, n)
	b.cast(b.dEmb32, b.dEmb16, n, 1)

	window := tc.SlidingWindow
	for li := range t.layers {
		l := &t.layers[li]
		hd, nkv, nh := l.headDim, l.nKVHeads, t.nHeads
		nTot := nh + 2*nkv

		b.normH(b.dH32, l.inputNorm, b.dN16, T, H, eps)
		b.gemm(b.dN16, b.wqkv[li], b.dQKV, T, nTot*hd, H, false)
		b.rec.Call("QKVPrep", b.slot(b.dQKV), b.slot(l.qNorm), b.slot(l.kNorm), b.slot(pos), b.slot(b.invFreq[[2]int{hd, int(math.Float32bits(l.ropeTheta))}]), T, nh, nkv, hd, eps)
		win := 0
		if l.sliding {
			win = window
		}
		b.rec.Call("VarlenAttentionAct", b.slot(b.dQKV), b.slot(b.dAttn), b.slot(tok0), b.slot(cnt), b.slot(ss), b.slot(sl), tiles, nh, nkv, hd, win)
		b.gemm(b.dAttn, b.wo[li], b.dO32, T, H, nh*hd, true)
		b.normAdd(b.dO32, l.postAttnNorm, b.dH32, nil, T, H, eps, 1)
		b.normH(b.dH32, l.preFFNorm, b.dN16, T, H, eps)
		b.gemm(b.dN16, b.wgu[li], b.dGU, T, 2*inter, H, false)
		b.rec.Call("GeGLUConcatAct", b.slot(b.dGU), b.slot(b.dG16), T, inter)
		b.gemm(b.dG16, b.wdown[li], b.dD32, T, H, inter, true)
		b.normAdd(b.dD32, l.postFFNorm, b.dH32, b.dH16, T, H, eps, 1)

		// PLE block: h += norm(proj(gelu_tanh(gate(h)) * pli_l)), pli_l = RMSNorm(embeds @ Wple_l^T / sqrt(H))
		wIn := b.wpleIn.Offset(int64(li*P*H*b.eb), int64(P*H*b.eb))
		b.gemm(b.dEmb16, wIn, b.dPli32, T, P, H, true)
		b.normH(b.dPli32, t.pleNorm, b.dPli16, T, P, eps)
		b.gemm(b.dH16, b.wpleGate[li], b.dPg16, T, P, H, false)
		b.rec.Call("GeGLUAct", b.slot(b.dPg16), b.slot(b.dPli16), b.slot(b.dPg16), T*P)
		b.gemm(b.dPg16, b.wpleProj[li], b.dPp32, T, H, P, true)
		b.normAdd(b.dPp32, l.plePostNorm, b.dH32, nil, T, H, eps, l.layerScalar)
	}

	dim := t.embDim
	b.rec.Call("RMSNorm", b.slot(b.dH32), b.slot(t.finalNorm), b.slot(b.dN32), T, H, eps, backend.NORM_TYPE_STANDARD)
	b.rec.Call("SegmentMeanPool", b.slot(b.dN32), b.slot(seqStart), b.slot(seqLen), b.slot(b.dPooled), S, H)
	b.rec.Call("SegmentMatMul", b.slot(b.dPooled), b.slot(t.embedProj), b.slot(b.dProj), b.slot(seqLen), S, dim, H)
	b.rec.Call("L2NormRows", b.slot(b.dProj), S, dim)
	return nil
}

// egMaxPrograms bounds the program cache (a graph/ICB per shape; a workload of very many distinct batch shapes, e.g.
// single queries of every length, would otherwise grow it without limit). Programs are cheap to rebuild (about 3 ms).
const egMaxPrograms = 256

// program returns the compiled program of a padded shape, building it on first use.
func (b *gemma2Batch) program(sh egShape) (look, body *backend.Program, err error) {
	if b.bodyC.Len() >= egMaxPrograms {
		if err := b.drv.SynchronizeDevice(); err != nil { // programs in flight must finish before they are released
			return nil, nil, err
		}
		b.dropPrograms()
	}
	if look, err = b.lookC.Get(sh); err != nil {
		return nil, nil, err
	}
	if body, err = b.bodyC.Get(sh); err != nil {
		return nil, nil, err
	}
	return look, body, nil
}

// runBatch runs the packed sequences through the tower and writes the L2-normalised vectors into dRes rows
// [row, row+len(units)). The batch is padded to its shape bucket (egPad) with one dummy sequence of <pad> tokens.
func (b *gemma2Batch) runBatch(units []*packUnit, dRes backend.DevicePtr, row int) error {
	t, drv := b.t, b.drv
	pad := t.cfg.Text.PadTokenID

	T, S := 0, len(units)
	for _, u := range units {
		T += len(u.ids)
	}
	sh := egPad(T, S, b.capS)
	lay := egStructLayout(sh)
	R := sh.tiles()
	buf := make([]int32, lay.total/4)
	ids, pos := buf[lay.ids/4:lay.pos/4], buf[lay.pos/4:lay.seqStart/4]
	seqStart, seqLen := buf[lay.seqStart/4:lay.seqLen/4], buf[lay.seqLen/4:lay.tok0/4]
	tTok0, tCnt, tSS, tSL := buf[lay.tok0/4:lay.cnt/4], buf[lay.cnt/4:lay.ss/4], buf[lay.ss/4:lay.sl/4], buf[lay.sl/4:]
	if len(tTok0) != R {
		return fmt.Errorf("embed: internal: tile layout %d != %d", len(tTok0), R)
	}
	nt := 0
	addSeq := func(k, off, n int, soft []mediaSpan, p int32) {
		seqStart[k], seqLen[k] = intconv.To[int32](off), intconv.To[int32](n)
		for q := 0; q < n; q += 16 {
			tTok0[nt], tCnt[nt], tSS[nt], tSL[nt] = intconv.To[int32](off+q), intconv.To[int32](min(16, n-q)), intconv.To[int32](off), intconv.To[int32](n)
			nt++
		}
		for j := 0; j < n; j++ {
			pos[off+j] = int32(j)
			ids[off+j] = p
		}
	}
	off := 0
	for k, u := range units {
		addSeq(k, off, len(u.ids), nil, 0)
		copy(ids[off:off+len(u.ids)], u.ids)
		for _, sp := range u.spans { // soft-token rows are looked up as <pad> and overwritten by the towers
			for i := 0; i < sp.n; i++ {
				ids[off+sp.start+i] = pad
			}
		}
		off += len(u.ids)
	}
	if sh.T > T { // padding sequence: the rest of the bucket, never read back
		addSeq(S, T, sh.T-T, nil, pad)
	}
	if nt > R {
		return fmt.Errorf("embed: internal: %d tiles exceed the bucket's %d", nt, R)
	}

	if b.drv.Name() == "metal" { // immediate buffer writes are not ordered against the stream
		if err := drv.SynchronizeDevice(); err != nil { // the previous batch must be done reading the structural buffer
			return err
		}
	}
	if err := drv.MemcpyH2DAsync(b.bStruct, unsafeBytes(buf), b.stream); err != nil {
		return err
	}
	progLook, progBody, err := b.program(sh)
	if err != nil {
		return err
	}
	if err := progLook.Launch(); err != nil {
		return fmt.Errorf("embed: lookup: %w", err)
	}
	off = 0
	synced := false
	for _, u := range units {
		if len(u.spans) > 0 {
			if !synced { // the towers and the blocking D2D copies below must see the finished lookup
				if err := drv.SynchronizeDevice(); err != nil {
					return err
				}
				synced = true
			}
			if err := b.fillMedia(u, off); err != nil {
				return err
			}
		}
		off += len(u.ids)
	}
	if err := progBody.Launch(); err != nil {
		return err
	}
	dim := t.embDim
	if err := drv.MemcpyD2DAsync(dRes, int64(row*dim)*4, b.dProj, 0, int64(S*dim)*4, b.stream); err != nil {
		return err
	}
	return drv.CommitDeferred(b.stream) // Metal: submit the queued command buffers (no-op elsewhere)
}

func unsafeBytes(s []int32) []byte {
	return membytes.Of(s)
}
