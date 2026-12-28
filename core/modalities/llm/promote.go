package llm

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"time"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// stitchFloorAndBeyondChunks plans a model's weight chunks with an explicit
// boundary cut at floorLayers, instead of gkvcache.PlanWeightChunks's plain
// greedy packing up to safetyBytes. Without this cut, a model whose floor
// is much smaller than one chunk (the common, intended case -- a ~1GB
// floor against a ~3.5GB chunk cap) would have its first chunk span every
// layer that fits in that ~3.5GB, not just the floor's own few layers --
// engineLoad.go's floor load would then allocate that WHOLE chunk
// immediately, even though only the floor's own bytes are actually used
// yet. Measured directly: a 1-layer/108MB floor ended up consuming 5.4GB
// of real VRAM before this fix, almost all of it one chunk's worth of
// never-yet-promoted layers. Splitting the plan at floorLayers keeps the
// floor's own chunk(s) sized to the floor alone; layers beyond the floor
// get their own separate chunk sequence (continuing the same chunk-index
// and logical-offset space, so chunkOfLayer/layerLogicalOffset behave
// identically to one unsplit call from every other caller's perspective --
// wByte/WeightChunks.Resolve doesn't care whether a chunk's bytes came
// from the floor split or the beyond-floor split, only that Bases/Buffers
// together cover every layer's logical offset correctly).
//
// floorChunkCount is how many of the returned chunkSizes belong to the
// floor (indices [0, floorChunkCount) are always allocated together, up
// front, at load -- see engineLoad.go's dynamic-residency branch); the
// rest (promoted later, one at a time, by PromoteLayer via
// ensureAllChunksAllocatedLocked) are allocated back-to-back the first
// time promotion needs any one of them, from either this model's own
// driver.Alloc or a shared SharedWeightArena, depending on whether Arena
// was set in RunnerOptions.
func stitchFloorAndBeyondChunks(perLayerBytes []int64, floorLayers int, safetyBytes, beyondSafetyBytes int64) (
	chunkOfLayer []int, offsetInChunk []int64, logicalOffset []uint64,
	chunkSizes []int64, chunkLogicalBase []uint64, floorChunkCount int,
) {
	n := len(perLayerBytes)
	if floorLayers < 0 {
		floorLayers = 0
	}
	if floorLayers > n {
		floorLayers = n
	}

	fCOL, fOIC, fLO, fCS, fCLB := gkvcache.PlanWeightChunksWithLimit(perLayerBytes[:floorLayers], safetyBytes)
	var bCOL []int
	var bOIC []int64
	var bLO []uint64
	var bCS []int64
	var bCLB []uint64
	if floorLayers < n {
		// Skip this call entirely (rather than passing an empty slice)
		// when the floor already covers every layer -- the single-model,
		// fully-resident case this whole split exists to support directly
		// at load. PlanWeightChunksWithLimit's own `len(chunkSizes) == 0`
		// fallback unconditionally appends one zero-byte chunk for an
		// empty input, which would otherwise show up as a spurious
		// trailing entry in chunkSizes/chunkLogicalBase with nothing
		// (layer-wise) ever mapping to it.
		bCOL, bOIC, bLO, bCS, bCLB = gkvcache.PlanWeightChunksWithLimit(perLayerBytes[floorLayers:], beyondSafetyBytes)
	}

	floorChunkCount = len(fCS)
	var floorTotalBytes uint64
	for _, b := range perLayerBytes[:floorLayers] {
		floorTotalBytes += intconv.To[uint64](b)
	}

	chunkOfLayer = make([]int, n)
	offsetInChunk = make([]int64, n)
	logicalOffset = make([]uint64, n)
	copy(chunkOfLayer[:floorLayers], fCOL)
	copy(offsetInChunk[:floorLayers], fOIC)
	copy(logicalOffset[:floorLayers], fLO)
	for i, c := range bCOL {
		chunkOfLayer[floorLayers+i] = floorChunkCount + c
	}
	copy(offsetInChunk[floorLayers:], bOIC)
	for i, lo := range bLO {
		logicalOffset[floorLayers+i] = floorTotalBytes + lo
	}

	chunkSizes = append(append([]int64{}, fCS...), bCS...)
	chunkLogicalBase = make([]uint64, 0, len(chunkSizes))
	chunkLogicalBase = append(chunkLogicalBase, fCLB...)
	for _, base := range bCLB {
		chunkLogicalBase = append(chunkLogicalBase, floorTotalBytes+base)
	}
	return chunkOfLayer, offsetInChunk, logicalOffset, chunkSizes, chunkLogicalBase, floorChunkCount
}

// promote.go implements dynamic residency: growing or shrinking how many
// transformer layers are pinned in VRAM (residencePlan.NumResident) one
// layer at a time, while the model keeps serving GenerateBatched calls.
// Every model loads through this path -- a single model with a
// generous/unlimited GPULimitMB simply starts with NumResident already at
// every layer (PlanResidence's own behavior when limitBytes <= 0), so
// there's nothing further to promote; Promote/Evict matter once
// GPULimitMB bounds residency below the full model, or multiple models
// share a SharedWeightArena (see arena.go). See ModelRunner's residencyMu
// and minResidentLayers doc comments for the concurrency and
// eviction-floor reasoning this relies on.

// PromoteLayer copies the next cold layer into a freshly-allocated resident
// VRAM buffer and extends NumResident by one. No-op (returns nil) if every
// layer is already resident (NumResident never advances past totalLayers,
// so there's nothing this method could safely grow).
func (mr *ModelRunner) PromoteLayer(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()

	if mr.closed {
		return ErrRunnerClosed
	}

	n := len(mr.layouts)
	l := mr.residencePlan.NumResident
	if l >= n {
		return nil
	}

	if mr.promoteCeiling > 0 && l >= mr.promoteCeiling {
		return ErrArenaFull // the residency is capped here: an expected end state like a full arena, the rest stays streamed
	}
	sz := mr.layouts[l].TotalBytes
	if sz <= 0 {
		mr.residencePlan.NumResident++
		return nil
	}

	// Ensure every chunk this model will EVER need is allocated before
	// writing layer l's bytes -- see ensureAllChunksAllocatedLocked's doc
	// comment for why: allocating chunks lazily, one at a time as
	// promotion reaches each boundary, measured a real ~60-90% slower
	// gemv_pq2_0_icb_kernel (the dominant decode cost) versus allocating
	// them all back-to-back, because of the real wall-clock gap (host-side
	// packing, MemcpyH2D, the 10ms pacing between PromoteLayer calls)
	// between one chunk's Alloc and the next. This does mean a model's
	// VRAM reservation jumps to its full footprint the moment promotion
	// starts on it, rather than growing chunk-by-chunk -- only the DATA
	// (and therefore NumResident/decode speed) still grows one layer at a
	// time. Cheap no-op once every chunk already exists.
	if err := mr.ensureAllChunksAllocatedLocked(); err != nil {
		return fmt.Errorf("promote layer %d: %w", l, err)
	}
	// A model whose beyond-floor weights are bigger than the shared arena
	// (see SharedWeightArena) is promoted only as far as the arena reaches;
	// the rest stay cold and are streamed per token, exactly like a floor-
	// resident model's layers. Say so with ErrArenaFull, before reading the
	// layer's bytes, so Promote can stop quietly.
	if mr.chunkOfLayer[l] >= len(mr.weightChunks.Buffers) {
		return ErrArenaFull
	}
	blob, err := mr.coldLayerBlobLocked(l, sz)
	if err != nil {
		return fmt.Errorf("promote layer %d: %w", l, err)
	}
	c := mr.chunkOfLayer[l]
	buf := mr.weightChunks.Buffers[c]
	dst := buf.Offset(mr.offsetInChunk[l], sz)
	if err := mr.Gpuer.Driver.MemcpyH2D(dst, blob); err != nil {
		return fmt.Errorf("promote layer %d: upload: %w", l, err)
	}

	if mr.layerLogicalOffset == nil {
		mr.layerLogicalOffset = make([]uint64, n)
	}
	mr.layerLogicalOffset[l] = mr.chunkLogicalBase[c] + intconv.To[uint64](mr.offsetInChunk[l])
	if l < len(mr.residentLayers) {
		if l == 0 {
			mr.residentLayers[0] = buf
		} else {
			mr.residentLayers[l] = dst
		}
	}
	mr.residencePlan.NumResident++
	if mr.vmRunner != nil {
		mr.vmRunner.ClearGraphCache()
	}
	return nil
}

// EvictLayer frees the highest-indexed resident layer's VRAM buffer and
// shrinks NumResident by one, making that layer cold again. No-op (returns
// nil) if NumResident is already at minResidentLayers (the load-time floor —
// see ModelRunner.minResidentLayers's doc comment for why eviction never
// goes lower; for a model loaded with unbounded GPULimitMB this floor is
// every layer, so EvictLayer is then permanently a no-op).
func (mr *ModelRunner) EvictLayer(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()

	if mr.closed {
		return ErrRunnerClosed
	}

	if mr.residencePlan.NumResident <= mr.minResidentLayers {
		return nil
	}
	l := mr.residencePlan.NumResident - 1

	// Only free a chunk's VRAM when l is the FIRST layer that lives in it
	// (mr.chunkOfLayer strictly increases with layer index, so a chunk is
	// fully drained -- every layer inside it evicted -- exactly when
	// eviction, which only ever proceeds from the tail, reaches that
	// chunk's own first layer). Evicting a later layer sharing a chunk
	// with still-resident earlier layers must leave that chunk's buffer
	// alone; only this layer's own bookkeeping (residentLayers/
	// layerLogicalOffset below) changes.
	isChunkHead := l == 0 || mr.chunkOfLayer[l-1] != mr.chunkOfLayer[l]
	if isChunkHead {
		c := mr.chunkOfLayer[l]
		buf := mr.weightChunks.RemoveLastChunk()
		if mr.arena != nil && c >= mr.floorChunkCount {
			// Arena-backed chunk: the buffer belongs to the shared arena,
			// not this model -- never free it. Release ownership once
			// this eviction brings NumResident back down to the floor
			// (the only state a shared arena chunk can be fully drained
			// at, since every arena chunk's layer range starts at or
			// above minResidentLayers).
			if mr.residencePlan.NumResident-1 <= mr.minResidentLayers {
				mr.arena.Release(mr)
			}
		} else if buf != nil {
			if err := mr.Gpuer.Driver.Free(buf); err != nil {
				return fmt.Errorf("evict layer %d: free: %w", l, err)
			}
		}
	}
	if l < len(mr.residentLayers) {
		mr.residentLayers[l] = nil
	}
	if l < len(mr.layerLogicalOffset) {
		// Reset to the same zero value every cold layer that was NEVER
		// promoted carries (engineLoad.go's dynamic-residency branch only
		// ever sets an offset for the initially-resident layers; every
		// other index keeps make()'s zero value). LayerBase
		// reads this for EVERY layer unconditionally, resident or streamed
		// -- for a streamed layer it's not really "a logical address" at
		// all, it's always effectively "offset 0 within whatever staging
		// slot buffer gets rebound for this layer this step". Leaving this
		// layer's stale promoted-time offset in place after eviction made
		// its compiled program read at that same large offset inside its
		// new, single-layer-sized staging slot -- out of bounds/wrong data,
		// which is exactly what produced garbled output ("!!!!!!!!!!!!")
		// in testing: the buffer bookkeeping (residentLayers/weightChunks)
		// was correct, but this array wasn't included in "undo everything
		// promotion did".
		mr.layerLogicalOffset[l] = 0
	}
	mr.residencePlan.NumResident--
	if mr.vmRunner != nil {
		mr.vmRunner.ClearGraphCache()
	}
	return nil
}

// coldLayerBlobLocked returns layer l's packed bytes, for promotion. Callers
// must hold residencyMu. Layer l is always one that started cold (promotion
// only ever advances NumResident forward from its load-time value), so it
// was staged into coldStore/layerFile at load -- this never needs the
// zero-copy ColdStore.Buffer path (Windows and every discrete-GPU backend
// return nil there, per ColdStore's own doc comment; NewColdStoreLazy's
// layerFile-backed streaming source is what actually backs it).
func (mr *ModelRunner) coldLayerBlobLocked(l int, sz int64) ([]byte, error) {
	if mr.packedLayers != nil && l < len(mr.packedLayers) && len(mr.packedLayers[l]) > 0 {
		return mr.packedLayers[l], nil
	}
	if mr.coldStore != nil && mr.coldStore.Streamable() {
		buf := make([]byte, sz)
		n, err := mr.coldStore.ReadLayer(l, buf)
		if err != nil {
			return nil, fmt.Errorf("read cold blob: %w", err)
		}
		return buf[:n], nil
	}
	return nil, fmt.Errorf("no cold source available (packedLayers empty and coldStore not stream-backed)")
}

// ensureAllChunksAllocatedLocked allocates every chunk in mr.chunkSizes that
// isn't already in mr.weightChunks.Buffers, back-to-back with no other GPU
// work interleaved, extending weightChunks in increasing chunk-index order.
// Callers must hold residencyMu (Lock, not RLock -- it mutates weightChunks).
//
// This exists because lazily allocating each chunk only when promotion
// crosses into it (the original design -- simple, and correct) left a
// timing-dependent gap in the GPU's virtual address space between chunks:
// with real wall-clock work (host-side layer packing, MemcpyH2D, Promote's
// 10ms inter-layer pacing) happening between one chunk's Alloc and the
// next's, the two chunks landed ~1.3GB apart in one measurement, versus
// ~46MB apart when allocated back-to-back (confirmed by printing each
// chunk's DevicePtr.Uintptr() right after allocation). That gap alone,
// with byte-for-byte identical weight content, an identical compiled ICB
// program (same commandCount, confirmed via plannedCommandBuffer.go's HIP
// graph capture counter) and identical kernel launch configs, measured a
// consistent ~60-90% slower gemv_pq2_0_icb_kernel -- the dominant decode
// cost for a ternary-quantized model -- via a per-kernel ROCm
// profile. Every other kernel (activation-only, not reading
// from the chunked weight buffers) was unaffected, isolating this to a real
// GPU/driver address-locality effect on the weight reads specifically, not
// a software indirection cost (WeightChunks.Resolve() only runs once, at
// compile time -- see compile.go's wByte doc comments).
func (mr *ModelRunner) ensureAllChunksAllocatedLocked() error {
	if mr.arena != nil {
		return mr.ensureArenaChunksAllocatedLocked()
	}
	for c, sz := range mr.chunkSizes {
		if c < len(mr.weightChunks.Buffers) {
			continue
		}
		buf, err := mr.Gpuer.Driver.Alloc(sz)
		if err != nil {
			return fmt.Errorf("alloc chunk %d (%d B): %w", c, sz, err)
		}
		mr.weightChunks.AppendChunk(mr.chunkLogicalBase[c], buf)
	}
	return nil
}

// ensureArenaChunksAllocatedLocked is ensureAllChunksAllocatedLocked's
// arena-backed counterpart: every chunk beyond the floor (index >=
// mr.floorChunkCount) is a byte-offset sub-view of the SHARED arena's one
// buffer, laid out back-to-back starting at arena offset 0 (safe because
// exactly one model ever holds the arena at a time -- Claim enforces
// this), instead of each getting its own driver.Alloc. Claims the arena
// (growing it if this model's beyond-floor total exceeds its current
// capacity) before taking any sub-view, so a too-small arena is a clean
// error here rather than a corrupt offset later.
func (mr *ModelRunner) ensureArenaChunksAllocatedLocked() error {
	var need int64
	for c := mr.floorChunkCount; c < len(mr.chunkSizes); c++ {
		need += mr.chunkSizes[c]
	}
	if need <= 0 {
		return nil
	}
	if err := mr.arena.Claim(mr, mr.Gpuer.Driver, need); err != nil {
		return fmt.Errorf("claim arena: %w", err)
	}
	arenaBuf, arenaSize := mr.arena.Buffer()
	if arenaBuf == nil || arenaSize <= 0 {
		return fmt.Errorf("claim arena: arena has no buffer")
	}
	// Hand out sub-views back-to-back from arena offset 0 for every chunk
	// that fits. The arena may be smaller than this model's beyond-floor
	// total (see SharedWeightArena); chunks past its end are simply not
	// allocated, and PromoteLayer reports ErrArenaFull when it reaches one.
	var arenaOffset int64
	for c := mr.floorChunkCount; c < len(mr.chunkSizes); c++ {
		sz := mr.chunkSizes[c]
		if arenaOffset+sz > arenaSize {
			break
		}
		if c >= len(mr.weightChunks.Buffers) {
			mr.weightChunks.AppendChunk(mr.chunkLogicalBase[c], arenaBuf.Offset(arenaOffset, sz))
		}
		arenaOffset += sz
	}
	return nil
}

// ClaimArena ensures RunnerOptions.Arena (if any) is big enough for this
// model's full residency and marks this ModelRunner as its current owner,
// without promoting any layers yet. Safe to call before Promote/
// PromoteLayer (which claim internally via ensureAllChunksAllocatedLocked
// on their first arena-backed allocation) -- calling it explicitly first
// lets a caller (coder's model switcher) get an immediate, authoritative
// error if another model still holds the arena, rather than discovering
// it deep inside the first PromoteLayer call. No-op (returns nil) if this
// model wasn't loaded with an Arena.
func (mr *ModelRunner) ClaimArena(ctx context.Context) error {
	if mr.arena == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	if mr.closed {
		return ErrRunnerClosed
	}
	return mr.ensureArenaChunksAllocatedLocked()
}

// ReleaseArena clears this model's arena ownership (a no-op if it wasn't
// the current owner, or this model wasn't loaded with an Arena) without
// touching its own residency bookkeeping. EvictLayer already calls this
// automatically once eviction brings NumResident back down to the floor;
// this exists for explicit cleanup -- e.g. before closing a model runner
// that still holds the arena, so the next model to claim it isn't blocked
// on a runner that's going away anyway.
func (mr *ModelRunner) ReleaseArena() {
	if mr.arena == nil {
		return
	}
	mr.arena.Release(mr)
}

// Promote runs PromoteLayer in a loop until every layer is resident or ctx
// is cancelled, pausing briefly between layers so GenerateBatched calls
// waiting on residencyMu's read lock (held for a whole call, see its doc
// comment in batched.go) get a chance to run between promotions rather than
// being shut out for the whole climb to full residency. The returned
// channel is closed when the loop ends (success, cancellation, or error --
// callers that care about which should check ctx.Err() or watch for log
// output; this is deliberately fire-and-forget for the common case of
// "start promoting the newly-selected model and don't block on it").
func (mr *ModelRunner) Promote(ctx context.Context) <-chan struct{} {
	done := make(chan struct{})
	go func() {
		defer close(done)
		n := len(mr.layouts)
		// Stage the cold layers ahead of the upload loop, in parallel. Each cold
		// layer is packed from the checkpoint on its first read; done one at a
		// time inside PromoteLayer that capped promotion at one CPU thread's
		// worth (~0.45 GB/s, a 13 s climb for a 6 GB model) with the PCIe link
		// and every other core idle.
		mr.residencyMu.RLock()
		cs, from := mr.coldStore, mr.residencePlan.NumResident
		mr.residencyMu.RUnlock()
		if cs != nil && cs.Streamable() && from < n {
			stageCtx, cancelStage := context.WithCancel(ctx)
			defer cancelStage()
			go func() { _ = cs.StageLayers(stageCtx, from, n, promoteStageWorkers()) }()
		}
		for {
			if ctx.Err() != nil {
				return
			}
			mr.residencyMu.RLock()
			resident := mr.residencePlan.NumResident
			mr.residencyMu.RUnlock()
			if resident >= n {
				return
			}
			if err := mr.PromoteLayer(ctx); err != nil {
				if errors.Is(err, ErrArenaFull) || errors.Is(err, ErrRunnerClosed) {
					return
				}
				fmt.Fprintf(os.Stderr, "⚠️ [Promote] layer %d: %v\n", resident, err)
				return
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(1 * time.Millisecond):
			}
		}
	}()
	return done
}

// Evict runs EvictLayer in a loop until NumResident reaches targetResident
// (clamped to minResidentLayers) or ctx is cancelled. See Promote's doc
// comment for the pacing/channel-closing rationale, which applies the same
// way here.
func (mr *ModelRunner) Evict(ctx context.Context, targetResident int) <-chan struct{} {
	done := make(chan struct{})
	go func() {
		defer close(done)
		if targetResident < mr.minResidentLayers {
			targetResident = mr.minResidentLayers
		}
		for {
			if ctx.Err() != nil {
				return
			}
			mr.residencyMu.RLock()
			resident := mr.residencePlan.NumResident
			mr.residencyMu.RUnlock()
			if resident <= targetResident {
				return
			}
			if err := mr.EvictLayer(ctx); err != nil {
				fmt.Fprintf(os.Stderr, "⚠️ [Evict] layer %d: %v\n", resident-1, err)
				return
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(10 * time.Millisecond):
			}
		}
	}()
	return done
}

// ErrArenaFull is returned by PromoteLayer when the next layer's weights do
// not fit in the shared arena. It is an expected end state for a model bigger
// than the arena, not a failure: the layers already promoted stay resident and
// the rest stay on the cold, streamed path.
var ErrArenaFull = errors.New("promote: shared weight arena is full")

// ErrRunnerClosed is returned by promotion and eviction on a runner that was Closed.
var ErrRunnerClosed = errors.New("promote: model runner is closed")

// ReleaseKV frees this model's KV cache and recurrent-state pools, the
// largest per-model VRAM consumers after the weights. Pools are allocated on a
// model's first generation and otherwise kept for its whole life, which for a
// model that is merely parked (loaded but not the active one) is VRAM that
// nothing is using -- with several parked models it is most of the card. The
// next generation allocates them again (a cheap, GPU-side zero fill).
//
// Waits for any in-flight generation (it holds residencyMu's read lock for
// the whole call) and clears the compiled-graph cache, whose graphs captured
// the freed buffers' addresses.
func (mr *ModelRunner) ReleaseKV() {
	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	if mr.Gpuer == nil || mr.Gpuer.Driver == nil {
		return
	}
	mr.prefixKV.clear()
	mr.kvPool.release()
	mr.kvChunkPool.release()
	mr.deltaStatePool.release()
	mr.deltaHistPool.release()
	if mr.vmRunner != nil {
		mr.vmRunner.ClearGraphCache()
	}
}

// ARENA_CHUNK_BYTES is the chunk size for beyond-floor weights that live in a
// shared arena. Those chunks are only bookkeeping -- sub-views handed out
// back-to-back from one arena buffer, so they are as contiguous as one big
// chunk would be -- and promotion into an arena smaller than the model stops at
// a chunk boundary, so small chunks mean a capped arena wastes at most one
// chunk instead of up to ~3.5 GB.
const ARENA_CHUNK_BYTES int64 = 512 << 20

// beyondFloorChunkBytes picks the chunk size for the layers beyond a model's
// floor: ARENA_CHUNK_BYTES when an arena backs them (never above the
// hardware's own per-buffer limit, safetyBytes), safetyBytes otherwise.
// arenaChunkBytes is ARENA_CHUNK_BYTES as a variable so tests can use a chunk
// small enough to exercise a capped arena with a tiny synthetic model.
var arenaChunkBytes = ARENA_CHUNK_BYTES

func beyondFloorChunkBytes(arenaBacked bool, safetyBytes int64) int64 {
	if arenaBacked && arenaChunkBytes < safetyBytes {
		return arenaChunkBytes
	}
	return safetyBytes
}

// promoteStageWorkers is how many cold layers Promote packs at once: enough to
// outrun the PCIe upload, few enough to keep the transient host memory (one
// layer-sized buffer per worker, up to ~230 MB each) modest.
func promoteStageWorkers() int {
	n := runtime.NumCPU() / 2
	if n > 8 {
		n = 8
	}
	if n < 2 {
		n = 2
	}
	return n
}
