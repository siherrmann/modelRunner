package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
)

// chunkedPool is persistentPool's counterpart for a KV cache that has to be
// split across several device buffers -- see gkvcache.PlanKVChunks and
// gkvcache.KV_CHUNK_SAFETY_BYTES' doc comment for WHY: a real Metal/hardware
// buffer-offset limit silently wraps any single bound buffer argument's
// offset at 2^32 bytes, confirmed for the KV pool specifically (not just the
// weights pool, which already had this) by
// gpuer/tests/shaders/fourGiBBoundaryProbe_test.go and
// realWeightChainChunkedFix_test.go. Gemma-4 E4B's real per-layer KV layout
// crosses that point starting around layer 13 once kvSlots gets large enough
// (32768 slots is the concrete case that surfaced it), so its KV pool can no
// longer always be one buffer the way persistentPool assumes.
//
// Reuses chunk buffers across calls exactly like persistentPool (avoids
// per-request alloc+zero of a multi-GB pool): ensure only reallocates when
// the chunk plan actually changes (kvSlots or batch size changed).
type chunkedPool struct {
	buffers []backend.DevicePtr
	bases   []uint64
	sizes   []int64
	name    string
}

func samePlan(sizesA []int64, basesA []uint64, sizesB []int64, basesB []uint64) bool {
	if len(sizesA) != len(sizesB) || len(basesA) != len(basesB) {
		return false
	}
	for i := range sizesA {
		if sizesA[i] != sizesB[i] || basesA[i] != basesB[i] {
			return false
		}
	}
	return true
}

// TODO: add comment
func (p *chunkedPool) ensure(ctx backend.DriverContext, regionBytes []int64) (gkvcache.KVChunks, error) {
	if len(regionBytes) == 0 {
		return gkvcache.KVChunks{}, fmt.Errorf("%s chunked pool: no regions", p.name)
	}
	_, _, _, chunkSizes, chunkBases := gkvcache.PlanKVChunks(regionBytes)
	if samePlan(p.sizes, p.bases, chunkSizes, chunkBases) {
		return gkvcache.KVChunks{Bases: p.bases, Buffers: p.buffers}, nil
	}
	for _, b := range p.buffers {
		if b != nil {
			_ = ctx.Driver.Free(b)
		}
	}
	buffers := make([]backend.DevicePtr, len(chunkSizes))
	for i, sz := range chunkSizes {
		b, err := ctx.Driver.Alloc(sz)
		if err != nil || b == nil {
			for _, ob := range buffers {
				if ob != nil {
					_ = ctx.Driver.Free(ob)
				}
			}
			return gkvcache.KVChunks{}, fmt.Errorf("%s chunked pool: alloc chunk %d (%d bytes): %w", p.name, i, sz, err)
		}
		if err := gengine.ZeroDeviceRange(ctx, b, sz); err != nil {
			for _, ob := range buffers {
				if ob != nil {
					_ = ctx.Driver.Free(ob)
				}
			}
			return gkvcache.KVChunks{}, fmt.Errorf("%s chunked pool: zero chunk %d: %w", p.name, i, err)
		}
		buffers[i] = b
	}
	p.buffers, p.sizes, p.bases = buffers, chunkSizes, chunkBases
	return gkvcache.KVChunks{Bases: p.bases, Buffers: p.buffers}, nil
}

func (p *chunkedPool) release(drv backend.GPUDriver) {
	if drv != nil {
		for _, b := range p.buffers {
			if b != nil {
				_ = drv.Free(b)
			}
		}
	}
	p.buffers, p.bases, p.sizes = nil, nil, nil
}

// TODO: add comment
func buildKVRegionBytes(kOff []uint64, totalKFloats uint64, batch int) []int64 {
	n := len(kOff)
	if n == 0 || batch < 1 {
		return nil
	}
	perLayerFloats := make([]uint64, n)
	for j := 0; j < n; j++ {
		next := totalKFloats
		if j+1 < n {
			next = kOff[j+1]
		}
		perLayerFloats[j] = next - kOff[j]
	}
	regions := make([]int64, 0, 2*n*batch)
	for s := 0; s < batch; s++ {
		for j := 0; j < n; j++ {
			regions = append(regions, int64(perLayerFloats[j])*4)
		}
		for j := 0; j < n; j++ {
			regions = append(regions, int64(perLayerFloats[j])*4)
		}
	}
	return regions
}

// TODO: add comment
func kOffStrictlyIncreasing(kOff []uint64, totalKFloats uint64) bool {
	for j := 1; j < len(kOff); j++ {
		if kOff[j] <= kOff[j-1] {
			return false
		}
	}
	return len(kOff) == 0 || totalKFloats > kOff[len(kOff)-1]
}
