package llm

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// arena.go: a VRAM region shared across multiple ModelRunners, for coder's
// "load every model, fast-switch between them" design. See this session's
// plan (soft-dazzling-lerdorf.md, "What Phase 1 verification found") for
// the measurement behind why this exists: giving each model's "beyond
// floor" (promoted) layers their own independent driver.Alloc calls lets
// the GPU driver's allocator scatter them across address space the moment
// ANY other model's buffers sit nearby -- which is unavoidable once more
// than one model is parked at once, exactly this feature's premise -- and
// that alone measured a ~60-90% slower decode kernel on otherwise
// identical weights and compiled program. One shared buffer, claimed by
// whichever single model is currently the promoted one and never freed or
// reallocated during normal switching, means addresses never move, so
// there is nothing left for the allocator to scatter.
//
// Each model's FLOOR buffer is unaffected by this file -- it's still the
// model's own small, permanent allocation (engineLoad.go's two-pass
// back-to-back chunk load), because every parked model needs independent
// floor residency to serve its first request instantly. Only the
// exclusive "beyond floor" region -- which only one model ever occupies at
// a time, by this feature's own design -- is shared.

// SharedWeightArena is one VRAM buffer, reused by whichever ModelRunner is
// currently the "beyond floor" owner. Safe for concurrent use: Claim/
// Release/EnsureCapacity all take arenaMu.
//
// The arena is bounded: it never grows past what the card can hold once the
// caller's own reservation (see SetReserve) is set aside, and a model whose
// beyond-floor weights are bigger than the arena is promoted only as far as
// the arena reaches -- its remaining layers stay on the same cold,
// streamed-per-token path every floor-resident model already uses. That is
// deliberate: a driver that is asked for more than the card has does not fail
// on Windows, it silently pages the allocation into system memory, and every
// token then reads those weights over PCIe (a ~10x decode slowdown with
// nothing in any log).
type SharedWeightArena struct {
	mu    sync.Mutex
	buf   backend.DevicePtr
	size  int64
	owner *ModelRunner

	// maxBytes, when > 0, is a hard cap on the arena's size.
	maxBytes int64
	// reserveBytes, when > 0, is VRAM the arena must leave free for everything
	// else that lives on the card (KV cache, activations, every parked model's
	// floor, the desktop): the arena may use at most total VRAM - reserveBytes.
	reserveBytes int64
}

// NewSharedWeightArena returns an empty arena (no VRAM allocated yet --
// EnsureCapacity grows it lazily the first time a model needs more than it
// currently holds). Share ONE instance across every ModelRunner that should
// compete for the same "beyond floor" VRAM region -- typically every model
// profile coder loads.
func NewSharedWeightArena() *SharedWeightArena {
	return &SharedWeightArena{}
}

// SetMaxBytes caps the arena at n bytes (0 = no explicit cap).
func (a *SharedWeightArena) SetMaxBytes(n int64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.maxBytes = n
}

// SetReserve sets the VRAM the arena must leave free for everything that is
// not weights in the arena (0 = none). The cap is applied against the card's
// total VRAM when the arena is first sized, see ensureCapacityLocked.
func (a *SharedWeightArena) SetReserve(n int64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.reserveBytes = n
}

// Size is the arena's current capacity in bytes.
func (a *SharedWeightArena) Size() int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.size
}

// vramHeadroomMargin is kept free beyond a requested allocation when sizing
// against the card's reported free memory, so ordinary allocator rounding and
// the desktop's own small allocations do not tip a fitting arena into paging.
const vramHeadroomMargin = 256 << 20

// targetSizeLocked is how big the arena should be for a model whose beyond-
// floor weights total need bytes: need, bounded by the explicit cap and by
// the card's total VRAM less the reserve. Callers must hold a.mu.
func (a *SharedWeightArena) targetSizeLocked(driver backend.GPUDriver, need int64) int64 {
	target := need
	if a.maxBytes > 0 && a.maxBytes < target {
		target = a.maxBytes
	}
	if a.reserveBytes > 0 {
		if mi, ok := driver.(backend.MemoryInfoer); ok {
			if _, total := mi.FreeMemory(); total > 0 {
				if limit := total - a.reserveBytes; limit < target {
					target = limit
				}
			}
		}
	}
	if target < 0 {
		target = 0
	}
	return target
}

// ensureCapacityLocked grows the arena's backing buffer toward what a model
// needing sizeBytes of beyond-floor weights wants (see targetSizeLocked),
// freeing the old (smaller) buffer FIRST. The arena's content is dead whenever
// it is resized -- it only grows while no model owns it -- so freeing first
// costs nothing, and it removes the old-plus-new peak that, on a card this
// close to full, was itself enough to push an allocation into paged memory.
// The arena only ever grows, never shrinks. Callers must hold a.mu.
func (a *SharedWeightArena) ensureCapacityLocked(driver backend.GPUDriver, sizeBytes int64) error {
	target := a.targetSizeLocked(driver, sizeBytes)
	if target <= a.size {
		return nil
	}
	if a.buf != nil {
		if err := driver.Free(a.buf); err != nil {
			return fmt.Errorf("arena: free old %d B buffer while growing to %d B: %w", a.size, target, err)
		}
		a.buf, a.size = nil, 0
	}
	if mi, ok := driver.(backend.MemoryInfoer); ok {
		if free, _ := mi.FreeMemory(); free > 0 && target > free-vramHeadroomMargin {
			target = free - vramHeadroomMargin
		}
	}
	if target <= 0 {
		return fmt.Errorf("arena: no VRAM left for a weight arena (wanted %d B)", sizeBytes)
	}
	newBuf, err := driver.Alloc(target)
	if err != nil {
		return fmt.Errorf("arena: grow to %d B: %w", target, err)
	}
	a.buf = newBuf
	a.size = target
	return nil
}

// Claim sizes the arena for sizeBytes of beyond-floor weights (bounded, see
// SetMaxBytes/SetReserve) and marks mr as its owner. The arena may come out
// smaller than sizeBytes: the owner then promotes only as many layers as
// fit. Returns an error, without side effects, if another model already owns
// the arena -- callers must Release the previous owner (via that
// ModelRunner's ReleaseArena, after EvictLayer/Evict has brought it back to
// its floor) before claiming for a new one. This is a hard invariant, not
// best-effort: exactly one model may hold the arena at a time.
func (a *SharedWeightArena) Claim(mr *ModelRunner, driver backend.GPUDriver, sizeBytes int64) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.owner != nil && a.owner != mr {
		return fmt.Errorf("arena: still owned by another model; release it before claiming")
	}
	if a.owner != mr {
		if err := a.ensureCapacityLocked(driver, sizeBytes); err != nil {
			return err
		}
	}
	if a.size <= 0 {
		return fmt.Errorf("arena: empty")
	}
	a.owner = mr
	return nil
}

// Release clears ownership if mr is the current owner (a no-op otherwise,
// so a model that never claimed the arena -- or was already superseded --
// can call this unconditionally during eviction/close without checking
// first). Does not free the underlying buffer; the arena persists for the
// next claimant.
func (a *SharedWeightArena) Release(mr *ModelRunner) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.owner == mr {
		a.owner = nil
	}
}

// Buffer returns the arena's current backing buffer and size. Callers must
// hold the arena (via Claim) before relying on the returned buffer staying
// valid -- it can be replaced by a concurrent EnsureCapacity growth
// otherwise.
func (a *SharedWeightArena) Buffer() (backend.DevicePtr, int64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.buf, a.size
}

// Discard gives the arena's buffer back to the driver, releasing ownership
// first if owner is the current owner (a no-op if another model owns it).
// For callers that swap one model out for another and need the VRAM back
// BEFORE the next model loads: the buffer is only ever bookkeeping for the
// departing model's weights, so nothing is lost, and the next Claim sizes and
// allocates a fresh one -- contiguous, and matched to what is free then.
func (a *SharedWeightArena) Discard(owner *ModelRunner, driver backend.GPUDriver) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.owner != nil && a.owner != owner {
		return
	}
	a.owner = nil
	if a.buf != nil && driver != nil {
		_ = driver.Free(a.buf)
	}
	a.buf, a.size = nil, 0
}
