package llm

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
)

// chunkstore_free.go: free (position-independent) chunks at runtime.
//
// A free chunk is the KV of a span computed standalone at position 0
// (ModelRunner.PutFreeChunk). Where a later prompt contains the same tokens at
// another position, the stored KV is written into the pool at that position, K is
// rotated by the position offset on the GPU (backend.KShiftOps: RoPE is a rotation, so
// R(p+s) = R(s) R(p)), and the first share of its tokens is recomputed through all
// layers (seam repair) so they attend to the context in front of the chunk. V and
// the unrotated rest of K are the standalone values: layer 0 is exact, deeper
// layers deviate by how much the preceding context changes the chunk hidden
// states. That is the CacheBlend trade-off; the result is close to a full
// prefill, not identical, and is only used when the caller names spans
// (BatchedExtras.ChunkSpans).
//
// What the recompute covers: CacheBlend picks the tokens whose KV deviates most
// after recomputing the early layers; the engine has no program that runs the first
// layers alone and compares, so the repair set is the leading share of each chunk
// (the tokens next to the seam), contiguous, which a prefill dispatch can take.
// The deviation based selection is implemented and tested in gpuer/core/engine/kvcache/chunkstore
// (SelectRepairTokens, TokenDeviations).

// freeUse is one free chunk loaded into a row.
type freeUse struct {
	hit        chunkstore.ChunkHit
	start, end int
	repair     int // tokens recomputed from start
	handle     chunkstore.LoadHandle
}

// ropeFor is the rotary configuration the kernels apply on layer l: the theta and
// rotary width of the layer layout, NeoX pairing for Gemma and for layouts with a
// half-split rotation, interleaved pairing otherwise.
func (mr *ModelRunner) ropeFor(l int) chunkstore.RopeParams {
	p := chunkstore.RopeParams{Theta: 10000, Style: chunkstore.RopeNeoX}
	if l >= 0 && l < len(mr.layouts) {
		if t := mr.layouts[l].RoPETheta; t > 0 {
			p.Theta = float64(t)
		}
		p.RotaryDim = mr.layouts[l].RotaryDim
		if !mr.layouts[l].RoPEHalfSplit && !strings.Contains(strings.ToLower(mr.Extractor.GetModelConfig().Architecture), "gemma") {
			p.Style = chunkstore.RopeInterleaved
		}
	}
	return p
}

// freeShifter returns the engine's RoPE-shift operation (every platform has it), nil (with the reason) when this KV format
// cannot be shifted.
func (mr *ModelRunner) freeShifter(kvq string) (backend.KShiftOps, string) {
	if kvq != "" && kvq != backend.KV_QUANT_Q_8_0 {
		return nil, fmt.Sprintf("the RoPE shift does not handle %s KV", kvq)
	}
	s, ok := mr.Gpuer.Engine.(backend.KShiftOps)
	if !ok {
		return nil, "the math engine has no RoPE shift"
	}
	return s, ""
}

// ShiftK implements chunkstore.KVWriter.ShiftK on the device pool: rotate the K vectors of
// positions [p0,p1) of the layer forward by delta, in place.
func (d *devKV) ShiftK(layer, p0, p1, delta int) error {
	if d.shift == nil || d.rope == nil {
		return fmt.Errorf("chunk store: no RoPE shift operation")
	}
	rope := d.rope(layer)
	if rope.Style == chunkstore.RopeNone {
		return nil
	}
	if p0, p1 = d.clip(p0, p1); p0 >= p1 {
		return nil
	}
	lg := d.g.Layers[layer]
	vb := int64(d.g.VecBytes(layer))
	base := d.g.Runs(layer, chunkstore.PlaneK, 0, 0, 1)[0].Off
	planeBytes := int64(lg.Heads) * int64(lg.Stride) * vb
	plane := d.pool.Offset(d.region+base, planeBytes)
	for _, r := range d.g.Runs(layer, chunkstore.PlaneK, 0, p0, p1) {
		slot := r.Pos
		if lg.Ring {
			slot = r.Pos % lg.Stride
		}
		err := d.shift.KShift(backend.DriverContext{Driver: d.drv}, backend.KShiftParams{Plane: plane, Slot0: slot, N: r.N, Heads: lg.Heads, HeadStrideVecs: lg.Stride, HeadDim: lg.HeadDim,
			Rot: rope.RotaryDim, NeoX: rope.Style == chunkstore.RopeNeoX, Theta: float32(rope.Theta), Delta: delta, Quant: d.g.Quant})
		if err != nil {
			return err
		}
	}
	return nil
}

// planFree looks the row free spans up and starts reading the chunks it can use.
func (c *chunkCall) planFree(ctx context.Context, b int, prompt []int32, spans [][2]int, ratio float64, shifter backend.KShiftOps) {
	row := &c.rows[b]
	hits := c.mr.chunk.store.LookupFree(c.m, prompt, spans)
	sort.Slice(hits, func(i, j int) bool { return hits[i].Start < hits[j].Start })
	floor := row.taken
	if row.taken == 0 {
		floor = row.oldReu
	}
	for _, h := range hits {
		end := h.Start + h.Tokens
		if !h.Admit || h.Start < floor || end > len(prompt)-1 {
			continue
		}
		k := int(math.Ceil(chunkstore.ClampRepairRatio(ratio) * float64(h.Tokens)))
		if row.dev == nil {
			row.dev = &devKV{drv: c.mr.Gpuer.Driver, g: c.g}
		}
		row.dev.shift, row.dev.rope = shifter, c.mr.ropeFor
		hd, err := c.mr.chunk.store.Load(ctx, c.m, []chunkstore.ChunkHit{h}, row.dev, 0, chunkstore.LoadOpts{ResumeAt: end, Window: 6})
		if err != nil {
			continue
		}
		row.free = append(row.free, freeUse{hit: h, start: h.Start, end: end, repair: k, handle: hd})
		floor = end
	}
	if len(row.free) > 0 {
		// Chunks before the first free chunk are exact; everything after is approximate and
		// must not be stored as an exact prefix.
		row.limit = row.free[0].start / chunkstore.ChunkTokens * chunkstore.ChunkTokens
		c.info.FreeChunks += len(row.free)
		for _, f := range row.free {
			c.info.FreeTokens += f.end - f.start
			c.info.FreeRepaired += f.repair
		}
	}
}

// hasFree reports whether any row uses a free chunk.
func (c *chunkCall) hasFree() bool {
	if c == nil {
		return false
	}
	for i := range c.rows {
		if len(c.rows[i].free) > 0 {
			return true
		}
	}
	return false
}

// prefill runs the prefill of a call with free chunks as stages: normal prefill up
// to a free chunk, recompute its leading share (seam repair), install the stored chunk
// (write, rotate) around the recomputed part, continue after it. span is the engine
// prefill of positions [from[b], to[b]) per row; rows with nothing in a stage idle
// through it.
//
// One fixed flow for every chunk length, no flag. Why the repair comes first: a
// sliding-window layer keeps a ring (Gemma-4: 1536 slots, window 512, position p in slot
// p mod 1536), so with a chunk longer than the ring the installed tail [end-window, end)
// and the repair span [start, start+k) share slots. Running the repair after the install
// (a) overwrites the newer tail with older positions and (b) lets the repair read tail
// K/V in place of the context it recomputes through, which corrupts the recomputed
// values. Running it before the install on a clean ring avoids both. The install then has
// to leave the recomputed positions alone (they are fresher than the stored standalone
// values on every layer): that is the devKV freshness guarantee (devKV.keep), applied by
// the shared write path, not by the loader. baseline/T2-report.md has the measurements
// and the alternative that was tried (a frontier clamp in the KV store kernels).
func (c *chunkCall) prefill(span func(from, to []int) error, cacheReuse, promptEnd []int) error {
	B := len(c.rows)
	cursor := append([]int(nil), cacheReuse...)
	stages := 0
	for i := range c.rows {
		stages = max(stages, len(c.rows[i].free))
	}
	drv := c.mr.Gpuer.Driver
	stage := c.mr.acquireStage()
	defer stage.release()
	for j := 0; j < stages; j++ {
		from, to := append([]int(nil), cursor...), append([]int(nil), cursor...)
		for b := 0; b < B; b++ {
			if j < len(c.rows[b].free) {
				to[b] = c.rows[b].free[j].start
			}
		}
		if err := span(from, to); err != nil {
			return err
		}
		if err := drv.SynchronizeDevice(); err != nil {
			return err
		}
		// Seam repair: recompute the leading share of the chunk through all layers.
		f2, t2 := append([]int(nil), cursor...), append([]int(nil), cursor...)
		repair := false
		for b := 0; b < B; b++ {
			if j < len(c.rows[b].free) {
				fu := c.rows[b].free[j]
				f2[b], t2[b] = fu.start, fu.start+fu.repair
				repair = true
			}
		}
		if repair {
			if err := span(f2, t2); err != nil {
				return err
			}
			if err := drv.SynchronizeDevice(); err != nil {
				return err
			}
		}
		t0 := time.Now()
		for b := 0; b < B; b++ {
			if j >= len(c.rows[b].free) {
				continue
			}
			fu := c.rows[b].free[j]
			c.rows[b].dev.stage = stage
			c.rows[b].dev.keep = [2]int{fu.start, fu.start + fu.repair}
			if err := fu.handle.Wait(); err != nil {
				return fmt.Errorf("chunk store: free chunk at %d: %w", fu.start, err)
			}
			c.rows[b].dev.keep = [2]int{}
			res := fu.handle.Result()
			c.info.BytesRead += res.BytesRead
			c.info.BytesHost += res.BytesHost
			c.info.BytesInstalled += res.BytesWritten
		}
		if err := drv.SynchronizeDevice(); err != nil {
			return err
		}
		c.info.FreeInstall += time.Since(t0)
		for b := 0; b < B; b++ {
			if j < len(c.rows[b].free) {
				cursor[b] = c.rows[b].free[j].end
			}
		}
	}
	return span(cursor, promptEnd)
}

// invalidateApprox drops the in-memory prefix cache entry of every row that used a
// free chunk: its KV is approximate, and a later call must not take it for a prefill.
func (c *chunkCall) invalidateApprox(r0 int) {
	if c == nil {
		return
	}
	for b := range c.rows {
		if len(c.rows[b].free) > 0 {
			c.mr.prefixKV.invalidate(r0+b, 1)
		}
	}
}

// PutFreeChunk prefills lead+toks standalone at position 0 (as the only row of a
// call) and stores the KV of toks as a free chunk (the lead, typically the BOS token
// or the chat template head the chunk will sit behind, only gives the chunk the
// context a model expects at the start of a sequence: its KV is not stored), reusable at any position of any
// prompt that contains the same tokens (BatchedExtras.ChunkSpans). It returns once
// the chunk is on disk. The chunk should be at most the sliding-window ring length
// of the model so every layer holds all of it.
func (mr *ModelRunner) PutFreeChunk(ctx context.Context, toks, lead []int32) error {
	if mr.chunk.store == nil {
		return fmt.Errorf("chunk store is off")
	}
	if len(toks) < 2 {
		return fmt.Errorf("PutFreeChunk: chunk too short")
	}
	// One more token than the chunk: the engine never prefills the last prompt token.
	prompt := append(append(append([]int32(nil), lead...), toks...), toks[len(toks)-1])
	mr.chunk.freeNext, mr.chunk.freeLead = len(toks), len(lead)
	defer func() { mr.chunk.freeNext, mr.chunk.freeLead = 0, 0 }()
	if _, err := mr.GenerateBatched(ctx, [][]int32{prompt}, samplingGreedy(), 1, nil, nil, nil); err != nil {
		return err
	}
	if err := mr.chunk.store.Flush(); err != nil {
		return err
	}
	return mr.LastChunkReuse().Err
}
