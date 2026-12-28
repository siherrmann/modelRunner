package vlm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// visionRopeTheta is Qwen2.5-VL's vision rotary embedding's own theta
// (Qwen2_5_VisionRotaryEmbedding's constructor default). Distinct from the
// TEXT model's rope.freq_base (1e6 for olmOCR-2/Qwen2.5-VL-7B) -- the vision
// tower's construction in transformers never passes a custom theta, so it
// keeps the class default. Getting this wrong doesn't error; it silently
// scrambles every patch's spatial rotation.

// Qwen25VLVisionEncoder runs Qwen2-VL/Qwen2.5-VL's vision transformer end to
// end on GPU: patch embed -> Depth transformer blocks (RMSNorm -> QKV+bias ->
// 2D RoPE -> windowed-or-full bidirectional attention -> Wo+bias -> residual
// -> RMSNorm -> SwiGLU FFN+bias -> residual) -> patch merger.
//
// Unlike modelrunner's LLM decode path (which AGENTS.md requires run
// entirely through gpuer's compiled-program VM), this follows
// SigLIPVisionEncoder's existing precedent: a sequence of direct, imperative
// backend.MathEngine dispatch calls. That split is deliberate, not an
// oversight -- see SigLIPVisionEncoder's own doc comment history; the
// gpuer's VM exists to eliminate per-token host round-trips in an
// autoregressive decode loop, which a single-pass, non-autoregressive vision
// forward has none of to begin with.
//
// Every math operation here (patch embed GEMM, RMSNorm, QKV projections +
// bias, 2D RoPE, attention, SwiGLU FFN, merger GEMMs) runs on GPU via
// backend.MathEngine -- zero CPU floating-point computation, per
// gpuer/AGENTS.md §3. The only CPU-side work in this whole feature is the
// index/permutation bookkeeping in qwen25vlVisionWindow.go and
// qwen25vlVisionRope.go (window ordering, per-token h/w position ids),
// which runs on freshly-produced patch data before it ever reaches a GPU
// buffer -- see those files' own doc comments for why that is not the
// "CPU math" the rule targets.
type Qwen25VLVisionEncoder struct {
	Driver  backend.GPUDriver
	Engine  backend.MathEngine
	Stream  backend.Stream
	Config  *Qwen25VLVisionConfig
	Weights *Qwen25VLVisionWeights

	// compiled programs by image layout (a document is usually encoded once per size); mu serialises the runs.
	mu    sync.Mutex
	progs *prog.Cache[qwenKey]
}

// TODO: add comment
func NewQwen25VLVisionEncoder(driver backend.GPUDriver, engine backend.MathEngine, stream backend.Stream, cfg *Qwen25VLVisionConfig, weights *Qwen25VLVisionWeights) (*Qwen25VLVisionEncoder, error) {
	if driver == nil || engine == nil || cfg == nil || weights == nil {
		return nil, fmt.Errorf("NewQwen25VLVisionEncoder: driver, engine, cfg and weights are all required")
	}
	return &Qwen25VLVisionEncoder{Driver: driver, Engine: engine, Stream: stream, Config: cfg, Weights: weights}, nil
}

func (v *Qwen25VLVisionEncoder) gpuCtx() core.GPUContext {
	return core.GPUContext{Driver: v.Driver, Stream: v.Stream}
}

// VisionForwardInput is everything Forward needs for one image, already
// computed by the CPU-side helpers in qwen25vlVisionWindow.go /
// qwen25vlVisionRope.go. Patches and the position arrays must already be
// permuted into WINDOW-MAJOR order (see ReorderPatchRowsByWindow /
// ReorderByWindowGroups) -- Forward does not reorder anything itself, it
// only runs the transformer over whatever order it's given and undoes the
// permutation once at the very end via ReverseIndex.
type VisionForwardInput struct {
	// Patches is [NumPatches, PatchDim] row-major, window-major order.
	Patches []float32
	// HPos, WPos are [NumPatches] int32, window-major order (same
	// permutation as Patches).
	HPos, WPos []int32
	NumPatches int

	// CuSeqlens are the full-image (non-windowed) attention boundaries, in
	// window-major raw-patch-index units -- for a single image this is
	// simply {0, NumPatches}; kept as an explicit slice (rather than
	// hardcoding that) so a future multi-image batch only needs to pass a
	// longer list, not a different code path.
	CuSeqlens []int32
	// CuWindowSeqlens are the per-window attention boundaries (see
	// VisionWindowIndex.CuWindowSeqlens), same units.
	CuWindowSeqlens []int32
	// ReverseIndex undoes the window-major merged-token order at the very
	// end (see VisionWindowIndex.ReverseIndex), length NumPatches/MergeUnit.
	ReverseIndex []int32
	MergeUnit    int // SpatialMergeSize^2
}

type qwenKey struct {
	numPatches, mergeUnit int
	layout                string // hPos|wPos|cuSeqlens|cuWindowSeqlens|reverseIndex bytes
}

type qwenAux struct{ patches, out backend.DevicePtr }

func qwenLayoutKey(in VisionForwardInput) string {
	var b []byte
	for _, s := range [][]int32{in.HPos, in.WPos, in.CuSeqlens, in.CuWindowSeqlens, in.ReverseIndex} {
		b = append(b, i32Bytes(s)...)
		b = append(b, 0xff, 0xff, 0xff, 0xff)
	}
	return string(b)
}

// Forward runs the vision tower on one image: patch embed, every transformer block and the patch merger are ONE compiled
// program per (patch count, window layout), replayed with the patches as the only input (the window / position / reverse
// index arrays are constants of the layout and are uploaded with the program). The result is [numMerged, OutHiddenDim] in
// image order, in a buffer the caller frees.
func (v *Qwen25VLVisionEncoder) Forward(in VisionForwardInput) (backend.DevicePtr, error) {
	if len(in.Patches) == 0 || in.NumPatches <= 0 {
		return nil, fmt.Errorf("Qwen25VLVisionEncoder.Forward: empty input")
	}
	cfg := v.Config
	if len(in.Patches) != in.NumPatches*v.Weights.PatchDim {
		return nil, fmt.Errorf("Qwen25VLVisionEncoder.Forward: patches has %d floats, expected %d (numPatches=%d * patchDim=%d)",
			len(in.Patches), in.NumPatches*v.Weights.PatchDim, in.NumPatches, v.Weights.PatchDim)
	}
	if len(in.HPos) != in.NumPatches || len(in.WPos) != in.NumPatches {
		return nil, fmt.Errorf("Qwen25VLVisionEncoder.Forward: hPos/wPos must have NumPatches=%d entries, got %d/%d", in.NumPatches, len(in.HPos), len(in.WPos))
	}
	if in.MergeUnit <= 0 || in.NumPatches%in.MergeUnit != 0 {
		return nil, fmt.Errorf("Qwen25VLVisionEncoder.Forward: NumPatches=%d not a multiple of MergeUnit=%d", in.NumPatches, in.MergeUnit)
	}
	for _, chk := range []struct {
		name string
		len  int
	}{{"CuWindowSeqlens", len(in.CuWindowSeqlens)}, {"CuSeqlens", len(in.CuSeqlens)}, {"reverse index", len(in.ReverseIndex)}} {
		if chk.len == 0 {
			return nil, fmt.Errorf("Forward: upload %s: empty slice", chk.name)
		}
	}

	ctx := v.gpuCtx()
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.progs == nil {
		v.progs = prog.NewCache[qwenKey](4)
	}
	c, err := v.progs.GetOr(qwenKey{in.NumPatches, in.MergeUnit, qwenLayoutKey(in)}, func() (*prog.Compiled, error) { return v.build(ctx, in) })
	if err != nil {
		return nil, fmt.Errorf("Forward: program: %w", err)
	}
	aux := c.Aux.(*qwenAux)
	if err := v.Driver.MemcpyH2D(c.Ptr(aux.patches), core.Float32ToBytes(in.Patches)); err != nil {
		return nil, fmt.Errorf("Forward: upload patches: %w", err)
	}
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("Forward: run: %w", err)
	}
	outBytes := int64((in.NumPatches/in.MergeUnit)*cfg.OutHiddenDim) * 4
	final, err := ctx.AllocBuf(outBytes)
	if err != nil || final == nil {
		return nil, fmt.Errorf("Forward: alloc final output: %w", err)
	}
	if err := v.Driver.MemcpyD2D(final, 0, c.Ptr(aux.out), 0, outBytes); err != nil {
		ctx.FreeBuf(final)
		return nil, err
	}
	return final, nil
}

func (v *Qwen25VLVisionEncoder) build(ctx core.GPUContext, in VisionForwardInput) (*prog.Compiled, error) {
	const visionRopeTheta = 10000.0
	const maxAttnQueryChunk = 256
	cfg := v.Config
	dim := cfg.EmbeddingDim
	n := in.NumPatches
	p := prog.NewPlan(v.Engine, ctx.DriverContext())
	aux := &qwenAux{patches: p.Input(int64(n*v.Weights.PatchDim) * 4), out: p.Input(int64((n/in.MergeUnit)*cfg.OutHiddenDim) * 4)}
	dHPos, dWPos := p.Input(int64(n)*4), p.Input(int64(n)*4)
	dCuWindow := p.Input(int64(len(in.CuWindowSeqlens)) * 4)
	dCu := p.Input(int64(len(in.CuSeqlens)) * 4)
	dReverse := p.Input(int64(len(in.ReverseIndex)) * 4)

	proj := func(x, w, bias backend.DevicePtr, rows, inDim, outDim int) backend.DevicePtr {
		out := p.Scratch(int64(rows*outDim) * 4)
		p.MatMul(x, w, out, rows, outDim, inDim, false, true)
		p.BiasAdd(out, bias, out, rows, outDim)
		return out
	}
	rms := func(x, w backend.DevicePtr, rows, d int) backend.DevicePtr {
		out := p.Scratch(int64(rows*d) * 4)
		p.Call("RMSNorm", x, w, out, rows, d, cfg.NormEps, backend.NORM_TYPE_STANDARD)
		return out
	}

	hidden := p.Scratch(int64(n*dim) * 4)
	p.MatMul(aux.patches, v.Weights.PatchEmbedW, hidden, n, dim, v.Weights.PatchDim, false, true)

	headDim := cfg.HeadDim()
	fullAttn := cfg.FullAttentionLayers()
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	numWindowSegs := len(in.CuWindowSeqlens) - 1
	numFullSegs := len(in.CuSeqlens) - 1
	outTokenMajor := p.Scratch(int64(n*dim) * 4)

	for l := 0; l < cfg.Depth; l++ {
		bw := v.Weights.Blocks[l]
		normed := rms(hidden, bw.LN1W, n, dim)
		q := proj(normed, bw.QW, bw.QB, n, dim, dim)
		k := proj(normed, bw.KW, bw.KB, n, dim, dim)
		vProj := proj(normed, bw.VW, bw.VB, n, dim, dim)
		p.Call("VisionRoPE2D", q, k, dHPos, dWPos, n, cfg.NumHeads, headDim, float32(visionRopeTheta))

		dSegs, numSegs := dCuWindow, numWindowSegs
		if fullAttn[l] {
			dSegs, numSegs = dCu, numFullSegs
		}
		for qStart := 0; qStart < n; qStart += maxAttnQueryChunk {
			qCount := n - qStart
			if qCount > maxAttnQueryChunk {
				qCount = maxAttnQueryChunk
			}
			p.Call("WindowedAttention", q, k, vProj, dSegs, outTokenMajor, numSegs, n, cfg.NumHeads, headDim, scale, qStart, qCount)
		}
		attnProj := proj(outTokenMajor, bw.OutW, bw.OutB, n, dim, dim)
		p.ResidualAdd(hidden, attnProj, n*dim)

		normed2 := rms(hidden, bw.LN2W, n, dim)
		gate := proj(normed2, bw.GateW, bw.GateB, n, dim, cfg.InterDim)
		up := proj(normed2, bw.UpW, bw.UpB, n, dim, cfg.InterDim)
		swiglu := p.Scratch(int64(n*cfg.InterDim) * 4)
		p.Call("SwiGLU", gate, up, swiglu, n*cfg.InterDim)
		down := proj(swiglu, bw.DownW, bw.DownB, n, cfg.InterDim, dim)
		p.ResidualAdd(hidden, down, n*dim)
	}

	normedFinal := rms(hidden, v.Weights.PostLNW, n, dim)
	numMerged := n / in.MergeUnit
	mergedIn := in.MergeUnit * dim
	mm0 := proj(normedFinal, v.Weights.Merge0W, v.Weights.Merge0B, numMerged, mergedIn, mergedIn)
	gelu := p.Scratch(int64(numMerged*mergedIn) * 4)
	p.Call("GELU", mm0, gelu, numMerged*mergedIn)
	mergedWindowMajor := proj(gelu, v.Weights.Merge2W, v.Weights.Merge2B, numMerged, mergedIn, cfg.OutHiddenDim)
	p.Call("BatchEmbeddingLookup", mergedWindowMajor, aux.out, dReverse, numMerged, cfg.OutHiddenDim, backend.QUANT_FP_32, float32(1.0))

	c, err := p.Build()
	if err != nil {
		return nil, err
	}
	for _, up := range []struct {
		d backend.DevicePtr
		s []int32
	}{{dHPos, in.HPos}, {dWPos, in.WPos}, {dCuWindow, in.CuWindowSeqlens}, {dCu, in.CuSeqlens}, {dReverse, in.ReverseIndex}} {
		if err := v.Driver.MemcpyH2D(c.Ptr(up.d), i32Bytes(up.s)); err != nil {
			c.Release()
			return nil, err
		}
	}
	c.Aux = aux
	return c, nil
}

// maxAttnQueryChunk bounds how many query tokens one WindowedAttention
// dispatch is ever asked to compute in a single call (Forward loops it in
// query-token chunks of at most this size). WindowedAttention has no fixed-
// size limitation of its own; this exists because ONE dispatch spanning a
// full-attention layer's WHOLE image (thousands of tokens, every token a
// key for every other token) was confirmed, 2026-09-18
// (TestQwen25VLVisionEncoder_RealImage, a real 2204-patch image), to
// reliably trip macOS's GPU watchdog
// (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) -- not a rare,
// load-dependent fluke, but a repeatable failure in the ordinary test
// suite. Chunking the query range is mathematically IDENTICAL to one
// whole-image call (attention is independent per query row -- see
// WindowedAttention's own doc comment) and costs nothing for the common
// window-attention layer case (a real checkpoint's windows are already
// smaller than this, so one chunk covers all of them). 256 matches the
// value that was already validated safe here before this file's
// 2026-09-18 rewrite (see git history's runSegmentedAttention).

// Window/full-attention (Forward's dSegs/numSegs) runs through
// the WindowedAttention op, backed by gpuer's WindowedAttention
// primitive (see its doc comment), query-chunked by maxAttnQueryChunk --
// replacing a Go-level loop that issued a separate transpose-K, transpose-V,
// [transpose-Q, cross-attention, transpose-output-back] dispatch sequence
// PER WINDOW (up to ~60+ windows per layer for a real document-page-sized
// image; this file's history has it under the name runSegmentedAttention).
// That old per-window loop was replaced 2026-09-18: measured on a real
// 3600-patch page, its many-small-dispatches pattern cost several hundred
// milliseconds of genuine GPU execution time per window-attention layer
// (not sync overhead -- confirmed by instrumenting each stage separately
// and ruling out GPU QoS) purely from dispatch-count overhead, dominating
// olmOCR-2's whole time-to-first-token. WindowedAttention fixes this at the
// root: one dispatch computes an entire query chunk's worth of windowed
// attention (every window, every head, in that chunk) at once, reading
// Q/K/V directly in their natural token-major post-projection layout (no
// transpose in or out needed at all, unlike the old per-window scratch
// buffers). A first version of this change (see git history) dropped
// query-chunking entirely, on the reasoning that the watchdog trip this
// whole mechanism guards against was a one-off; TestQwen25VLVisionEncoder_
// RealImage promptly reproduced it on an ordinary test run, so chunking is
// back -- accepting a smaller residual risk (many chunked dispatches per
// layer instead of the true minimum of one) rather than the confirmed one.

// Close releases the compiled programs. The weights belong to whoever loaded them (Qwen25VLVisionWeights.Close); a second Close does nothing.
func (v *Qwen25VLVisionEncoder) Close() {
	if v == nil {
		return
	}
	v.progs.Release()
}

// Encode runs the tower on a preprocessed image: the patches go through it in window order, the rows come back in the order of the image. The
// caller frees them.
func (v *Qwen25VLVisionEncoder) Encode(img *mediaimage.PatchedImage) (backend.DevicePtr, error) {
	window, err := ComputeVisionWindowIndex(img.GridT, img.GridH, img.GridW, img.MergeSize, v.Config.WindowSize, v.Config.PatchSize)
	if err != nil {
		return nil, fmt.Errorf("window index: %w", err)
	}
	pos, err := ComputeVisionPatchPositions(img.GridT, img.GridH, img.GridW, img.MergeSize)
	if err != nil {
		return nil, fmt.Errorf("patch positions: %w", err)
	}
	unit := img.MergeSize * img.MergeSize
	patches, err := ReorderPatchRowsByWindow(img.Patches, img.PatchDim, window.Index, unit)
	if err != nil {
		return nil, fmt.Errorf("reordering patches: %w", err)
	}
	h, err := ReorderByWindowGroups(pos.HPos, window.Index, unit)
	if err != nil {
		return nil, fmt.Errorf("reordering H positions: %w", err)
	}
	w, err := ReorderByWindowGroups(pos.WPos, window.Index, unit)
	if err != nil {
		return nil, fmt.Errorf("reordering W positions: %w", err)
	}
	rows, err := v.Forward(VisionForwardInput{
		Patches: patches, HPos: h, WPos: w, NumPatches: img.NumPatches(),
		CuSeqlens: []int32{0, intconv.To[int32](img.NumPatches())}, CuWindowSeqlens: window.CuWindowSeqlens,
		ReverseIndex: window.ReverseIndex, MergeUnit: unit,
	})
	if err != nil {
		return nil, fmt.Errorf("vision encoder: %w", err)
	}
	return rows, nil
}
