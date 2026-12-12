package llm

import (
	"fmt"
	"os"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
)

// persistentPool is a device buffer the runner keeps across generation calls.
//
// Before round 3 the KV cache, and Qwen3.5's DeltaNet state and conv history,
// were allocated and freed on every GenerateBatched call, and zeroed by
// allocating a Go byte slice of the same size and copying it to the device. For
// Gemma-4 E4B at 4096 slots that is a 1.31 GB host allocation and a 1.31 GB
// host-to-device copy per request -- pure overhead before a single token is
// produced, plus the garbage-collector pressure of a gigabyte-scale allocation
// per call.
//
// These pools are reused instead: the buffer survives between calls and is
// zeroed on the device. Reuse is only valid when nothing carries over between
// requests, which is true today -- every call starts at position 0 with an
// empty cache. Persisting the CONTENTS across calls (a session cache, so a
// multi-turn conversation re-prefills only its new tokens) is the natural next
// step and is what this ownership move exists to enable; see the KV plan.
type persistentPool struct {
	buf   backend.DevicePtr
	bytes int64
	name  string

	// filePath, when set, backs this pool with an mmap'd scratch file at that
	// path instead of device memory (see gpuer/gkvcache.KVFileBacking). This is
	// what lets a context larger than the KV budget run at all: the resident
	// footprint becomes whatever the page cache keeps, and the ceiling becomes
	// disk rather than memory. It is a capacity mechanism and costs throughput
	// on a model that already fits, so it is opt-in.
	filePath string
	file     *gkvcache.KVFileBacking

	// zeroOnlyWhenFresh: clear this pool when it is first allocated, but not on
	// every later ensure().
	//
	// The KV cache sets it. Nothing ever reads a KV slot it has not written:
	// attention reads positions [sStart, seqLen) and every one of those was
	// written by the KV store earlier in the same run, so last generation's
	// leftovers beyond seqLen are unreachable. Re-clearing the whole pool per
	// generation therefore bought nothing and cost a full-pool CPU memset --
	// over a gigabyte of dirtied pages immediately before the first dispatch,
	// on a machine where memory pressure is exactly what makes the GPU fault.
	//
	// The DeltaNet state and conv history do NOT set it: those are recurrent
	// state read before they are written, so they genuinely must start at zero
	// for every generation.
	zeroOnlyWhenFresh bool
}

// TODO: add comment
func (p *persistentPool) useFile() bool { return p != nil && p.filePath != "" }

// TODO: add comment
func (p *persistentPool) ensure(ctx backend.DriverContext, eng backend.MathEngine, n int64) (backend.DevicePtr, error) {
	if n <= 0 {
		return nil, fmt.Errorf("%s pool: non-positive size %d", p.name, n)
	}
	if p.useFile() {
		if p.file == nil || p.bytes < n {
			if p.file != nil {
				p.file.Close()
				p.file = nil
			}
			fb, err := gkvcache.NewKVFileBacking(ctx.Driver, p.filePath, n)
			if err != nil {
				return nil, fmt.Errorf("%s pool: file backing: %w", p.name, err)
			}
			p.file, p.buf, p.bytes = fb, fb.Buffer(), fb.Bytes()
		}
		p.file.Zero()
		return p.buf, nil
	}

	fresh := false
	if p.buf == nil || p.bytes < n {
		if p.buf != nil {
			_ = ctx.Driver.Free(p.buf)
			p.buf, p.bytes = nil, 0
		}
		warnIfOversubscribed(ctx.Driver, p.name+" pool", n)
		b, err := ctx.Driver.Alloc(n)
		if err != nil || b == nil {
			return nil, fmt.Errorf("%s pool: alloc %d bytes: %w", p.name, n, err)
		}
		p.buf, p.bytes = b, n
		fresh = true
	}
	if fresh || !p.zeroOnlyWhenFresh {
		if err := gengine.ZeroDeviceRange(ctx, p.buf, n); err != nil {
			return nil, fmt.Errorf("%s pool: zero: %w", p.name, err)
		}
	}
	return p.buf, nil
}

func (p *persistentPool) release(drv backend.GPUDriver) {
	if p.file != nil {
		p.file.Close()
		p.file = nil
		p.buf, p.bytes = nil, 0
		return
	}
	if p.buf != nil && drv != nil {
		_ = drv.Free(p.buf)
	}
	p.buf, p.bytes = nil, 0
}

// warnIfOversubscribed reports, loudly, an allocation the card cannot hold.
//
// On Windows a device allocation larger than the free VRAM does not fail: the
// driver pages it into system memory and every access then crosses PCIe, which
// shows up only as a mysterious several-fold slowdown. Failing the allocation
// would break callers who knowingly run a model that does not fit, so this
// only says so -- once per allocation, with the numbers. Drivers that cannot
// report free memory are silently skipped.
func warnIfOversubscribed(drv backend.GPUDriver, what string, bytes int64) {
	mi, ok := drv.(backend.MemoryInfoer)
	if !ok || bytes <= 0 {
		return
	}
	free, total := mi.FreeMemory()
	if total <= 0 || bytes <= free {
		return
	}
	fmt.Fprintf(os.Stderr, "⚠️ [VRAM] %s needs %.2f GB but only %.2f GB of %.2f GB is free: it will be paged into system memory and run over PCIe "+
		"(expect a large slowdown). Release other models' memory, lower the KV budget, or use a smaller context.\n",
		what, float64(bytes)/(1<<30), float64(free)/(1<<30), float64(total)/(1<<30))
}
