package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// prefixcache_park.go: carrying a model's prefix cache across an unload.
//
// A model switch unloads the old model completely (see the coder's model
// switcher), which throws its KV pool away. ParkKV copies every cached region
// to host memory first and UnparkKV hands that copy to a later runner of the
// SAME model, which writes it back into its fresh pool on its first call, so a
// conversation that switched away and back continues from its cached prefix.
//
// A region is one contiguous byte range of the pool whatever the architecture
// or KV format, so parking is a plain copy of the regions that hold an entry.

// ParkedKV is the host-side copy of a prefix cache. It is only valid for a
// runner whose pool has the same geometry (regions, slots, KV format, hybrid);
// anything else ignores it.
type ParkedKV struct {
	geom        kvCacheGeometry
	regionBytes int64
	regions     []parkedRegion // one per region; data is nil for an empty one
}

type parkedRegion struct {
	entry kvCacheEntry
	data  []byte
}

// Bytes is the host memory the parked copy holds (regions plus any hybrid
// state checkpoints).
func (p *ParkedKV) Bytes() int64 {
	if p == nil {
		return 0
	}
	var n int64
	for _, r := range p.regions {
		n += int64(len(r.data))
		for _, c := range r.entry.ckpts {
			n += int64(len(c.blob))
		}
	}
	return n
}

// Tokens is how many cached positions the copy holds, summed over regions.
func (p *ParkedKV) Tokens() int {
	if p == nil {
		return 0
	}
	n := 0
	for _, r := range p.regions {
		n += len(r.entry.toks)
	}
	return n
}

// ParkKV copies the prefix cache to host memory. It returns nil when there is
// nothing worth keeping (caching off, pool not allocated, every region empty).
// The runner keeps working afterwards; call it before Close.
func (mr *ModelRunner) ParkKV() (*ParkedKV, error) {
	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	// A copy handed to this runner that no call has restored yet is still the
	// best record of what it holds.
	if q := mr.prefixKV.queued(); q != nil {
		return q, nil
	}
	if mr.Gpuer == nil || mr.Gpuer.Driver == nil || mr.kvPool.buf == nil {
		return nil, nil
	}
	c := &mr.prefixKV
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.poolID == 0 || c.regionBytes <= 0 || len(c.entries) == 0 {
		return nil, nil
	}
	if int64(len(c.entries))*c.regionBytes > mr.kvPool.bytes {
		return nil, fmt.Errorf("ParkKV: pool is %d bytes, %d regions of %d need more", mr.kvPool.bytes, len(c.entries), c.regionBytes)
	}
	drv := mr.Gpuer.Driver
	if err := drv.SynchronizeDevice(); err != nil {
		return nil, err
	}
	p := &ParkedKV{geom: c.geom, regionBytes: c.regionBytes, regions: make([]parkedRegion, len(c.entries))}
	any := false
	for r := range c.entries {
		e := c.entries[r]
		if len(e.toks) == 0 {
			continue
		}
		data := make([]byte, c.regionBytes)
		if err := drv.MemcpyD2H(data, mr.kvPool.buf.Offset(int64(r)*c.regionBytes, c.regionBytes)); err != nil {
			return nil, fmt.Errorf("ParkKV: region %d: %w", r, err)
		}
		e.toks = append([]int32(nil), e.toks...)
		p.regions[r] = parkedRegion{entry: e, data: data}
		any = true
	}
	if !any {
		return nil, nil
	}
	return p, nil
}

// UnparkKV queues p to be restored into this runner's pool on its next
// generation call. It is a no-op for nil, and silently dropped at restore time
// if the pool turns out to have a different shape.
func (mr *ModelRunner) UnparkKV(p *ParkedKV) {
	if p == nil {
		return
	}
	mr.prefixKV.mu.Lock()
	mr.prefixKV.parked = p
	mr.prefixKV.mu.Unlock()
}

// installParked moves a queued ParkedKV into the (empty) cache entries so the
// plan can see them; their bytes are written by uploadParked once the pool
// exists. It does nothing unless the cache is empty and p matches geometry g.
func (c *prefixCache) installParked(g kvCacheGeometry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	p := c.parked
	if p == nil {
		return
	}
	for i := range c.entries {
		if len(c.entries[i].toks) > 0 {
			return // live entries win; keep the copy queued
		}
	}
	c.parked = nil
	if !p.geom.sameShape(g) || len(c.entries) != len(p.regions) {
		return
	}
	for i, r := range p.regions {
		c.entries[i] = r.entry
	}
	c.pending = p
}

// uploadParked writes the installed copy into the pool at base (region 0). On a
// shape mismatch or copy failure every entry is dropped, so the call simply
// prefills from scratch.
func (c *prefixCache) uploadParked(drv backend.GPUDriver, base backend.DevicePtr, regionBytes int64) error {
	c.mu.Lock()
	p := c.pending
	c.pending = nil
	c.mu.Unlock()
	if p == nil {
		return nil
	}
	fail := func(err error) error {
		c.mu.Lock()
		c.entries = make([]kvCacheEntry, len(c.entries))
		c.mu.Unlock()
		return err
	}
	if p.regionBytes != regionBytes {
		return fail(fmt.Errorf("parked KV regions are %d bytes, this pool needs %d", p.regionBytes, regionBytes))
	}
	for r, pr := range p.regions {
		if pr.data == nil {
			continue
		}
		if err := drv.MemcpyH2D(base.Offset(int64(r)*regionBytes, regionBytes), pr.data); err != nil {
			return fail(fmt.Errorf("restore parked KV region %d: %w", r, err))
		}
	}
	return nil
}

// queued is the copy UnparkKV handed over that no call has written back yet
// (nil if none, or once a call has installed it into the entries).
func (c *prefixCache) queued() *ParkedKV {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pending != nil {
		return c.pending
	}
	return c.parked
}
