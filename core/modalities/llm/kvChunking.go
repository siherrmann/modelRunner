package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/intconv"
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
	mem     kvMemory // where the chunks are allocated
	free    []func() // give the chunks back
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

// ensure returns chunks that hold regionBytes, no region across two chunks. The same regions reuse the chunks.
func (p *chunkedPool) ensure(ctx backend.DriverContext, regionBytes []int64) (gkvcache.KVChunks, error) {
	if len(regionBytes) == 0 {
		return gkvcache.KVChunks{}, fmt.Errorf("%s chunked pool: no regions", p.name)
	}
	_, _, _, chunkSizes, chunkBases := gkvcache.PlanKVChunks(regionBytes)
	if samePlan(p.sizes, p.bases, chunkSizes, chunkBases) {
		return gkvcache.KVChunks{Bases: p.bases, Buffers: p.buffers}, nil
	}
	p.release()
	for i, sz := range chunkSizes {
		buf, zeroed, free, err := p.mem.alloc(ctx.Driver, p.name, sz)
		if err != nil {
			p.release()
			return gkvcache.KVChunks{}, fmt.Errorf("%s pool: chunk %d: %w", p.name, i, err)
		}
		p.buffers, p.free = append(p.buffers, buf), append(p.free, free)
		if !zeroed {
			if err := gengine.ZeroDeviceRange(ctx, buf, sz); err != nil {
				p.release()
				return gkvcache.KVChunks{}, fmt.Errorf("%s pool: zero chunk %d: %w", p.name, i, err)
			}
		}
	}
	p.sizes, p.bases = chunkSizes, chunkBases
	return gkvcache.KVChunks{Bases: p.bases, Buffers: p.buffers}, nil
}

func (p *chunkedPool) release() {
	for _, free := range p.free {
		free()
	}
	p.buffers, p.bases, p.sizes, p.free = nil, nil, nil, nil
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
			regions = append(regions, intconv.To[int64](perLayerFloats[j])*4)
		}
		for j := 0; j < n; j++ {
			regions = append(regions, intconv.To[int64](perLayerFloats[j])*4)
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
