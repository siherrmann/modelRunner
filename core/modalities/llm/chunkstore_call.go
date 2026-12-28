package llm

import (
	"context"
	"fmt"
	"os"
	"sort"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// chunkStageBytes is the size of the staging buffers of the device KV copies: one
// pinned host buffer and one device buffer, reused by every chunk store call.
const chunkStageBytes = 48 << 20

// kvStage is the staging pair. Moving a layer of KV one (head, plane) at a time
// costs ~90us per transfer on this driver whatever its size, and pageable host
// memory tops out near 9 GB/s; staging a whole layer in pinned memory moves it
// in one ~20 GB/s transfer and the pool is reached with device-to-device copies
// (~4us each).
type kvStage struct {
	host     []byte
	freeHost func()
	dev      backend.DevicePtr
	busy     atomic.Bool
}

// acquireStage returns the staging buffers, or nil if they are in use or cannot be
// allocated (the copies then go one transfer per run, as before).
func (mr *ModelRunner) acquireStage() *kvStage {
	ci := &mr.chunk
	ci.stageMu.Lock()
	defer ci.stageMu.Unlock()
	if ci.stage == nil {
		drv := mr.Gpuer.Driver
		dev, err := drv.Alloc(chunkStageBytes)
		if err != nil || dev == nil {
			return nil
		}
		host, freeHost, _ := backend.AllocHostBuffer(drv, chunkStageBytes)
		ci.stage = &kvStage{host: host, freeHost: freeHost, dev: dev}
	}
	if !ci.stage.busy.CompareAndSwap(false, true) {
		return nil
	}
	return ci.stage
}

func (s *kvStage) release() {
	if s != nil {
		s.busy.Store(false)
	}
}

type devCopy struct{ poolOff, stageOff, n int64 }

// devKV is one sequence region of the device KV pool seen as a chunkstore
// KVReader/KVWriter: positions map to byte ranges through the geometry and move
// with device copies, staged per layer when a stage is available.
type devKV struct {
	drv    backend.GPUDriver
	pool   backend.DevicePtr // base of region 0 (nil until bound)
	region int64             // byte offset of this region
	g      *chunkstore.Geometry
	stage  *kvStage
	shift  backend.KShiftOps               // RoPE shift operation of the engine (free chunks)
	rope   func(int) chunkstore.RopeParams // rotary configuration per layer
	// keep is the position range [lo,hi) the caller has just recomputed in this sequence (the seam repair of a free chunk): installs and
	// RoPE shifts leave it alone on every layer, whatever order the writers run in -- the recomputed values are fresher than the stored
	// standalone ones. Zero value: nothing to keep.
	keep [2]int

	used    int64
	pending []devCopy
	// prefetched layer (reads)
	pfLayer, pfP0, pfP1 int
	pfOff               map[int]int64
}

func (d *devKV) ReadKV(layer int, plane chunkstore.Plane, head, p0, p1 int, dst []byte) error {
	if d.stage != nil && d.pfOff != nil && d.pfLayer == layer && d.pfP0 == p0 && d.pfP1 == p1 {
		off := d.pfOff[int(plane)*d.g.Layers[layer].Heads+head]
		copy(dst, d.stage.host[off:off+int64(len(dst))])
		return nil
	}
	vb := d.g.VecBytes(layer)
	for _, r := range d.g.Runs(layer, plane, head, p0, p1) {
		n := int64(r.N * vb)
		o := (r.Pos - p0) * vb
		if err := d.drv.MemcpyD2HDirect(dst[o:o+int(n)], d.pool.Offset(d.region+r.Off, n)); err != nil {
			return err
		}
	}
	return nil
}

// PrefetchLayer gathers K and V of every head of the layer for [p0,p1) into the
// staging buffer with device copies and brings it to the host in one transfer.
func (d *devKV) PrefetchLayer(layer, p0, p1 int) error {
	d.pfOff = nil
	if d.stage == nil {
		return nil
	}
	lg := d.g.Layers[layer]
	vb := int64(d.g.VecBytes(layer))
	total := int64(2*lg.Heads) * int64(p1-p0) * vb
	if total > chunkStageBytes {
		return nil
	}
	offs := map[int]int64{}
	var at int64
	for pl := chunkstore.Plane(0); pl < 2; pl++ {
		for hd := 0; hd < lg.Heads; hd++ {
			offs[int(pl)*lg.Heads+hd] = at
			for _, r := range d.g.Runs(layer, pl, hd, p0, p1) {
				n := int64(r.N) * vb
				if err := d.drv.MemcpyD2D(d.stage.dev, at, d.pool, d.region+r.Off, n); err != nil {
					return err
				}
				at += n
			}
		}
	}
	if err := d.drv.MemcpyD2HDirect(d.stage.host[:total], d.stage.dev.Offset(0, total)); err != nil {
		return err
	}
	d.pfLayer, d.pfP0, d.pfP1, d.pfOff = layer, p0, p1, offs
	return nil
}

// clip is [p0,p1) without the kept range (d.keep). A write run starts at or after the start of the chunk it belongs to, so the kept range
// (the leading share of that chunk) can only cover a prefix of a run.
func (d *devKV) clip(p0, p1 int) (int, int) {
	if d.keep[1] > d.keep[0] && p0 >= d.keep[0] && p0 < d.keep[1] {
		return min(max(p0, d.keep[1]), p1), p1
	}
	return p0, p1
}

func (d *devKV) WriteKV(layer int, plane chunkstore.Plane, head, p0, p1 int, src []byte) error {
	if d.pool == nil {
		return fmt.Errorf("chunk store: KV pool not bound")
	}
	vb := d.g.VecBytes(layer)
	if q0, q1 := d.clip(p0, p1); q0 != p0 || q1 != p1 {
		if q0 >= q1 {
			return nil
		}
		src, p0, p1 = src[(q0-p0)*vb:], q0, q1
	}
	for _, r := range d.g.Runs(layer, plane, head, p0, p1) {
		n := int64(r.N * vb)
		o := (r.Pos - p0) * vb
		if d.stage == nil || n > chunkStageBytes {
			if err := d.drv.MemcpyH2D(d.pool.Offset(d.region+r.Off, n), src[o:o+int(n)]); err != nil {
				return err
			}
			continue
		}
		if d.used+n > chunkStageBytes {
			if err := d.FlushKV(); err != nil {
				return err
			}
		}
		copy(d.stage.host[d.used:d.used+n], src[o:o+int(n)])
		d.pending = append(d.pending, devCopy{poolOff: d.region + r.Off, stageOff: d.used, n: n})
		d.used += n
	}
	return nil
}

// FlushKV copies the collected writes to the device: one host-to-device transfer of
// the staging buffer, then a device-to-device copy into the pool for each run.
func (d *devKV) FlushKV() error {
	if d.used == 0 {
		return nil
	}
	if err := d.drv.MemcpyH2D(d.stage.dev.Offset(0, d.used), d.stage.host[:d.used]); err != nil {
		return err
	}
	for _, c := range d.pending {
		if err := d.drv.MemcpyD2D(d.pool, c.poolOff, d.stage.dev, c.stageOff, c.n); err != nil {
			return err
		}
	}
	d.used, d.pending = 0, d.pending[:0]
	return nil
}

// chunkRow is the store plan of one batch row.
type chunkRow struct {
	pm      chunkstore.PrefixMatch
	taken   int // tokens the store supplies (0: not used)
	oldReu  int // tokens the in-memory cache already had
	handle  chunkstore.LoadHandle
	dev     *devKV
	started time.Time
	done    int       // prompt positions already written behind (chunk aligned)
	free    []freeUse // free chunks loaded into this row, ascending (chunkstore_free.go)
	limit   int       // exact chunks are only persisted below this position; -1: no limit
}

// chunkCall is the chunk store state of one GenerateBatched call.
type chunkCall struct {
	mr      *ModelRunner
	m       chunkstore.ModelID
	g       *chunkstore.Geometry
	rows    []chunkRow
	info    ChunkReuseInfo
	putFree int // PutFreeChunk: persist this many tokens of row 0 as a free chunk
}

// chunkCost estimates the prefill cost model of the loaded model (matmul FLOPs
// per token and attention FLOPs per attended position) for the admission rule.
func chunkCost(cfg formats.ModelConfig) chunkstore.CostModel {
	d := float64(cfg.EmbeddingDim)
	nh := float64(cfg.HeadCount)
	nkv := float64(cfg.KVHeadCount)
	if nkv == 0 {
		nkv = nh
	}
	hd := float64(cfg.HeadDim)
	if hd == 0 {
		hd = 128
	}
	inter := float64(cfg.IntermediateDim)
	layers := float64(cfg.BlockCount)
	perLayer := d*(nh+2*nkv)*hd + nh*hd*d + 3*d*inter
	return chunkstore.CostModel{FlopsPerToken: 2 * layers * perLayer, AttnFlopsPerTokenPerPos: 4 * layers * nh * hd}
}

// chunkBegin looks every prompt up in the chunk store and starts reading the
// chunks it can use in the background. cacheReuse[b] is raised to the tokens the
// store supplies when that beats the in-memory prefix cache. With extras naming
// ChunkSpans, stored free chunks inside the prompt are planned too (see
// chunkstore_free.go). It returns nil when the store is off or the call cannot use it.
func (mr *ModelRunner) chunkBegin(ctx context.Context, prompts [][]int32, cacheReuse []int, spec kvlayout.Spec, slots int, kvq string,
	cfg formats.ModelConfig, perSeqBytes int64, hybrid, hybridOK bool, extras *BatchedExtras) *chunkCall {
	if mr.chunk.store == nil {
		return nil
	}
	refuse := func(why string) *chunkCall {
		mr.setChunkInfo(func(i *ChunkReuseInfo) { *i = ChunkReuseInfo{Enabled: true, Refused: why, Rows: len(prompts)} })
		return nil
	}
	switch {
	case mr.loraRank > 0 || mr.adapterID != "":
		return refuse("a LoRA adapter changes the KV")
	case hybrid && !hybridOK:
		return refuse("hybrid recurrent model in a multi-row call without padding-row support: no row state is exact")
	}
	t0 := time.Now()
	g := mr.chunkGeometry(spec, slots, kvq, perSeqBytes)
	if err := g.Validate(); err != nil {
		return refuse(err.Error())
	}
	c := &chunkCall{mr: mr, g: g, rows: make([]chunkRow, len(prompts))}
	c.m = chunkstore.ModelID{FP: mr.chunkFingerprint(kvq, cfg), Geom: g, Cost: chunkCost(cfg), Hybrid: hybrid, RopeFor: mr.ropeFor}
	c.info = ChunkReuseInfo{Enabled: true, Rows: len(prompts)}
	for b := range c.rows {
		c.rows[b].limit = -1
	}
	if n := mr.chunk.freeNext; n > 0 {
		// PutFreeChunk: this call only prefills the chunk standalone; nothing is looked up
		// or loaded, and it writes the free chunk, not exact ones.
		c.putFree = n
		return c
	}
	var shifter backend.KShiftOps
	if extras != nil && len(extras.ChunkSpans) > 0 && extras.usesMRoPE() {
		// A free chunk is moved by rotating its keys along one position axis; M-RoPE rotates by three.
		c.info.FreeRefused = "M-RoPE: a free chunk cannot be moved along the three position axes"
	} else if extras != nil && len(extras.ChunkSpans) > 0 && !hybrid {
		var why string
		if shifter, why = mr.freeShifter(kvq); shifter == nil {
			c.info.FreeRefused = why
		}
	} else if extras != nil && len(extras.ChunkSpans) > 0 {
		// A hybrid model carries a recurrent state (DeltaNet) that depends on every token before a position: a chunk computed at position 0 has no position independent KV-only form.
		c.info.FreeRefused = "hybrid recurrent model: the linear-attention state is not position independent"
	}
	for b, p := range prompts {
		pm := mr.chunk.store.LookupPrefix(c.m, p, len(p)-1)
		c.info.Chained += pm.Chained
		row := &c.rows[b]
		row.pm, row.oldReu = pm, cacheReuse[b]
		row.done = cacheReuse[b] / chunkstore.ChunkTokens * chunkstore.ChunkTokens
		// Take the store only for a real gain over what the device already holds.
		if pm.Tokens >= cacheReuse[b]+chunkstore.ChunkTokens/2 {
			row.taken = pm.Tokens
			row.dev = &devKV{drv: mr.Gpuer.Driver, g: g}
			h, err := mr.chunk.store.Load(ctx, c.m, pm.Hits, row.dev, 0, chunkstore.LoadOpts{FromPos: cacheReuse[b], ResumeAt: pm.Tokens, Window: 6})
			if err != nil {
				row.taken = 0
				row.dev = nil
			} else {
				row.handle, row.started = h, time.Now()
				cacheReuse[b] = pm.Tokens
				row.done = pm.Tokens
				c.info.TokensLoaded += pm.Tokens - row.oldReu
			}
		}
		if shifter != nil && b < len(extras.ChunkSpans) && len(extras.ChunkSpans[b]) > 0 {
			c.planFree(ctx, b, p, extras.ChunkSpans[b], extras.ChunkRepairRatio, shifter)
		}
	}
	c.info.LookupDur = time.Since(t0)
	mr.setChunkInfo(func(i *ChunkReuseInfo) { *i = c.info })
	return c
}

// load installs the chunks into the pool once it exists: pool is region 0 of the
// (unshifted) pool, regionBytes the size of one region, r0 the first region of
// this call window. A row whose load fails falls back to a full prefill (its
// reuse is reset to 0).
func (c *chunkCall) load(pool backend.DevicePtr, regionBytes int64, r0 int, cacheReuse []int) {
	if c == nil {
		return
	}
	drv := c.mr.Gpuer.Driver
	_ = drv.SynchronizeDevice()
	t0 := time.Now()
	stage := c.mr.acquireStage()
	defer stage.release()
	for b := range c.rows {
		row := &c.rows[b]
		if row.dev != nil {
			row.dev.pool, row.dev.region = pool, int64(r0+b)*regionBytes
		}
		if row.handle == nil {
			continue
		}
		row.dev.stage = stage
		if err := row.handle.Wait(); err != nil {
			c.info.Err = err
			c.info.TokensLoaded -= row.taken - row.oldReu
			cacheReuse[b] = 0
			row.taken = 0
			fmt.Fprintf(os.Stderr, "[chunk-store] load failed, prefilling row %d from scratch: %v\n", b, err)
			continue
		}
		if c.m.Hybrid {
			last := row.pm.Hits[len(row.pm.Hits)-1]
			blob, err := c.mr.chunk.store.LoadState(last)
			if err != nil {
				c.info.Err = err
				c.info.TokensLoaded -= row.taken - row.oldReu
				cacheReuse[b] = 0
				row.taken = 0
				fmt.Fprintf(os.Stderr, "[chunk-store] state checkpoint unreadable, prefilling row %d from scratch: %v\n", b, err)
				continue
			}
			c.mr.prefixKV.addCheckpoint(r0+b, row.taken, blob)
		}
		res := row.handle.Result()
		c.info.BytesRead += res.BytesRead
		c.info.BytesHost += res.BytesHost
		c.info.BytesInstalled += res.BytesWritten
		c.info.WaitRead += time.Duration(res.WaitTime)
		c.info.Install += time.Duration(res.InstallTime)
	}
	_ = drv.SynchronizeDevice()
	c.info.LoadWait = time.Since(t0)
	c.mr.setChunkInfo(func(i *ChunkReuseInfo) { *i = c.info })
}

// abort cancels loads that were started but never installed (early error returns).
func (c *chunkCall) abort() {
	if c == nil {
		return
	}
	for b := range c.rows {
		if h := c.rows[b].handle; h != nil {
			h.Cancel()
		}
	}
}

// persist writes the chunks of every row prefilled prompt behind: the device
// reads happen here (the pool must hold the prefilled K/V), the checksumming and
// the NVMe write run in the store write-behind goroutine. promptEnd[b] is how
// many positions of row b are prefilled (positions [0, promptEnd) hold KV).
//
// A hybrid model can only resume where it has a recurrent-state checkpoint, so it
// stores the chunks up to its last checkpoint at a chunk boundary (ckpts[b], the
// ones the prefill took) together with that state.
func (c *chunkCall) persist(pool backend.DevicePtr, regionBytes int64, r0 int, prompts [][]int32, promptEnd []int, ckpts [][]kvCkpt) {
	if c == nil {
		return
	}
	t0 := time.Now()
	drv := c.mr.Gpuer.Driver
	_ = drv.SynchronizeDevice()
	stage := c.mr.acquireStage()
	defer stage.release()
	for b, p := range prompts {
		if c.putFree > 0 {
			if b == 0 {
				dev := &devKV{drv: drv, pool: pool, region: int64(r0) * regionBytes, g: c.g, stage: stage}
				lead := c.mr.chunk.freeLead
				if err := c.mr.chunk.store.Put(c.m, p[lead:lead+c.putFree], dev, chunkstore.Span{Start: lead, End: lead + c.putFree}, chunkstore.KindFree, chunkstore.PutOpts{Written: lead + c.putFree}); err != nil {
					c.info.Err = err
				} else {
					c.info.PersistedTokens += c.putFree
				}
			}
			continue
		}
		end := promptEnd[b] / chunkstore.ChunkTokens * chunkstore.ChunkTokens
		if lim := c.rows[b].limit; lim >= 0 {
			end = min(end, lim)
		}
		var state []byte
		if c.m.Hybrid {
			end = 0
			if b < len(ckpts) {
				for _, k := range ckpts[b] {
					if k.pos%chunkstore.ChunkTokens == 0 && k.pos <= promptEnd[b] && k.pos > end {
						end, state = k.pos, k.blob
					}
				}
			}
		}
		if end <= c.rows[b].done {
			continue
		}
		dev := &devKV{drv: drv, pool: pool, region: int64(r0+b) * regionBytes, g: c.g, stage: stage}
		err := c.mr.chunk.store.Put(c.m, p, dev, chunkstore.Span{Start: c.rows[b].done, End: end}, chunkstore.KindPrefix,
			chunkstore.PutOpts{Written: promptEnd[b], State: state})
		if err != nil {
			c.info.Err = err
			continue
		}
		c.info.PersistedTokens += end - c.rows[b].done
		c.rows[b].done = end
	}
	c.info.PersistDur += time.Since(t0)
	c.mr.setChunkInfo(func(i *ChunkReuseInfo) { *i = c.info })
}

// addStops adds the last chunk boundary of row b prompt to the positions a hybrid
// prefill takes recurrent-state checkpoints at, so the chunks up to it can be
// resumed from later. wanted is ascending; so is the result. A tile that is not a
// whole number of chunks rounds the stop to a position that is not a boundary, and
// nothing is stored for it (a correct fallback, not an error).
func (c *chunkCall) addStops(b int, wanted []int, from, promptEnd int) []int {
	if c == nil || !c.m.Hybrid {
		return wanted
	}
	stop := (promptEnd - 1) / chunkstore.ChunkTokens * chunkstore.ChunkTokens
	if stop < from+chunkstore.ChunkTokens {
		return wanted
	}
	for _, w := range wanted {
		if w == stop {
			return wanted
		}
	}
	out := append(append([]int(nil), wanted...), stop)
	sort.Ints(out)
	return out
}

// observePrefill feeds the measured prefill speed to the store admission rule.
func (c *chunkCall) observePrefill(from, tokens int, d time.Duration) {
	if c == nil {
		return
	}
	// Installed free chunks were not computed: only their repaired share was, so count that, or the GPU would look faster than it is and the
	// rule would refuse the very chunks that made this prefill short.
	for b := range c.rows {
		for _, f := range c.rows[b].free {
			tokens -= f.end - f.start - f.repair
		}
	}
	if tokens < 64 {
		return
	}
	c.mr.chunk.store.ObservePrefill(c.m, from, tokens, d)
}

// progress is called after every prefill tile with each row next unprefilled
// position (pos) and its prefill target (to). Sliding-window ring layers keep only
// the last ring-length positions, so chunks must be captured WHILE the prefill
// runs, before a later tile overwrites their ring slots: otherwise the chunks of
// the early part of a long prompt would be stored without ring data and could
// never be resumed from. Every few hundred positions the completed chunks are
// written behind (the device reads are one device copy per layer, head and plane).
func (c *chunkCall) progress(pool backend.DevicePtr, regionBytes int64, r0 int, prompts [][]int32, pos, to []int) {
	if c == nil || pool == nil || c.m.Hybrid || c.putFree > 0 {
		return
	}
	step := 1024
	if r := c.g.MinRing(); r > 0 {
		step = min(step, (r-640)/chunkstore.ChunkTokens*chunkstore.ChunkTokens)
	}
	if step < chunkstore.ChunkTokens {
		step = chunkstore.ChunkTokens
	}
	drv := c.mr.Gpuer.Driver
	for b := range c.rows {
		row := &c.rows[b]
		written := min(pos[b], to[b])
		end := written / chunkstore.ChunkTokens * chunkstore.ChunkTokens
		if lim := row.limit; lim >= 0 {
			end = min(end, lim)
		}
		if end-row.done < step {
			continue
		}
		t0 := time.Now()
		stage := c.mr.acquireStage()
		dev := &devKV{drv: drv, pool: pool, region: int64(r0+b) * regionBytes, g: c.g, stage: stage}
		err := c.mr.chunk.store.Put(c.m, prompts[b], dev, chunkstore.Span{Start: row.done, End: end}, chunkstore.KindPrefix, chunkstore.PutOpts{Written: written})
		stage.release()
		if err != nil {
			c.info.Err = err
		} else {
			c.info.PersistedTokens += end - row.done
		}
		row.done = end
		c.info.PersistDur += time.Since(t0)
	}
}

// pieceCursor reads consecutive bytes out of a list of pieces.
type pieceCursor struct {
	pieces [][]byte
	i, o   int
}

// take fills dst from the cursor.
func (c *pieceCursor) take(dst []byte) {
	for len(dst) > 0 {
		n := copy(dst, c.pieces[c.i][c.o:])
		dst = dst[n:]
		if c.o += n; c.o == len(c.pieces[c.i]) {
			c.i, c.o = c.i+1, 0
		}
	}
}

// WriteKVPieces writes a run given as consecutive pieces (one per stored chunk),
// copying each piece once, straight into the staging buffer.
func (d *devKV) WriteKVPieces(layer int, plane chunkstore.Plane, head, p0, p1 int, pieces [][]byte) error {
	if d.pool == nil {
		return fmt.Errorf("chunk store: KV pool not bound")
	}
	vb := d.g.VecBytes(layer)
	cur := pieceCursor{pieces: pieces}
	for _, r := range d.g.Runs(layer, plane, head, p0, p1) {
		n := int64(r.N * vb)
		if d.stage == nil || n > chunkStageBytes {
			buf := make([]byte, n)
			cur.take(buf)
			if err := d.drv.MemcpyH2D(d.pool.Offset(d.region+r.Off, n), buf); err != nil {
				return err
			}
			continue
		}
		if d.used+n > chunkStageBytes {
			if err := d.FlushKV(); err != nil {
				return err
			}
		}
		cur.take(d.stage.host[d.used : d.used+n])
		d.pending = append(d.pending, devCopy{poolOff: d.region + r.Off, stageOff: d.used, n: n})
		d.used += n
	}
	return nil
}

// exactStop reports whether a hybrid checkpoint stop is a chunk boundary the store
// asked for: the prefill then ends its span exactly there (a partial last tile is
// padding, which a hybrid leaves alone) instead of rounding down to a tile
// boundary, so the stored prefix is as long as possible.
func (c *chunkCall) exactStop(stop int) bool {
	return c != nil && c.m.Hybrid && stop%chunkstore.ChunkTokens == 0
}
