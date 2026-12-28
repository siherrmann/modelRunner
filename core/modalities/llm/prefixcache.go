package llm

import (
	"sort"
	"sync"
)

// prefixcache.go: reuse of KV-cache contents across generation calls.
//
// GenerateBatched is stateless -- every call takes whole token prompts and
// prefills them from position 0 -- but the KV pool itself outlives a call, and
// an agent loop re-sends a prompt that is the previous prompt plus a little
// more. Prefilling those thousands of tokens again is most of its latency.
//
// With RunnerOptions.KVCacheSeqs = N the pool is split into N fixed REGIONS
// (one sequence each, KVCacheSlots positions long) that never change shape for
// the lifetime of the pool, and each region remembers the token sequence whose
// K/V it holds. A call picks a contiguous window of B regions, takes from each
// the longest common prefix with that row's prompt, and prefills only the rest.
//
// Why contiguous windows: a batch row b addresses region b of the pool through
// one base pointer and one per-sequence stride, so shifting the base pointer by
// r0 regions maps rows 0..B-1 onto regions r0..r0+B-1 without touching any
// kernel. A single request can therefore land on whichever region holds its
// conversation.

// MIN_PREFIX_REUSE_TOKENS is the shortest shared prefix worth reusing: below it
// the bookkeeping outweighs the prefill it saves, and a reuse that short is
// usually a shared chat-template header rather than the same conversation.
const MIN_PREFIX_REUSE_TOKENS = 16

// kvCacheGeometry is the pool shape the cache entries are valid for. Any change
// to it (pool reallocated, slots or format different) invalidates every entry.
type kvCacheGeometry struct {
	regions int    // sequences the pool holds
	slots   int    // positions per region
	quant   string // KV format: "" (fp32), "q8_0" or "q4_1"
	hybrid  bool   // recurrent (DeltaNet) layers: reuse needs a state checkpoint
	// ringSlack is, when some layers keep only a sliding-window ring of their K/V
	// (kvlayout.RING_SLACK_SLOTS beyond the window), how far a cached sequence can
	// be cut back and still hold the window of the position it resumes from; 0 when
	// every layer keeps every position.
	ringSlack int
}

func (g kvCacheGeometry) sameShape(o kvCacheGeometry) bool {
	return g.regions == o.regions && g.slots == o.slots && g.quant == o.quant && g.hybrid == o.hybrid && g.ringSlack == o.ringSlack
}

// kvCkpt is a host copy of a hybrid model recurrent state after pos tokens.
type kvCkpt struct {
	pos  int
	blob []byte
}

// MAX_CHECKPOINTS_PER_REGION bounds the host memory a hybrid entry can hold
// (each checkpoint is the whole recurrent state, ~157 MB for Qwen3.5-27B).
const MAX_CHECKPOINTS_PER_REGION = 4

// MIN_CHECKPOINT_SPAN is the least a divergence point must lie beyond the
// position a call resumes from to be worth its own checkpoint.
const MIN_CHECKPOINT_SPAN = 64

// kvCacheEntry is what one region currently holds: its K/V is valid for
// positions [0, len(toks)), and those positions were computed from toks.
type kvCacheEntry struct {
	toks []int32
	// promptLen is how many of toks are the prompt (the rest were generated); it
	// is what lets a later call work out how long the prompt tail that never
	// recurs (the chat template generation header) is.
	promptLen int
	lastUse   uint64

	// Hybrid (recurrent) models only: the recurrent state can not be cut back to
	// an arbitrary position the way K/V can, so the entry keeps host checkpoints
	// of the state at a few exact lengths (ascending), and can only be reused at
	// one of them.
	ckpts []kvCkpt
}

// prefixCache is the per-ModelRunner cache state. Safe for concurrent use.
type prefixCache struct {
	mu      sync.Mutex
	geom    kvCacheGeometry
	poolID  uintptr // address of the pool the entries live in, 0 until bound
	entries []kvCacheEntry
	tick    uint64

	// regionBytes is the size of one pool region, recorded when the pool is bound.
	regionBytes int64
	// parked is a host copy queued by UnparkKV; pending is one installed into the
	// entries whose bytes have not been written to the pool yet (prefixcache_park.go).
	parked, pending *ParkedKV
}

func commonPrefixLen(a, b []int32) int {
	n := min(len(a), len(b))
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

// reusable is how many leading tokens of prompt can be taken from e as-is.
// Always leaves the prompt's last token to the decode step (which is what
// writes its K/V), and for a hybrid model only returns the checkpoint length.
func (e *kvCacheEntry) reusable(prompt []int32, hybrid bool, ringSlack int) int {
	n := commonPrefixLen(e.toks, prompt)
	if limit := len(prompt) - 1; n > limit {
		n = limit
	}
	// A windowed layer's ring has been overwritten by every position written after
	// n: cutting the entry back by more than the slack lost part of the window the
	// resumed position attends to, and only a prefill from the start restores it.
	if ringSlack > 0 && len(e.toks)-n > ringSlack {
		return 0
	}
	if hybrid {
		best := 0
		for _, c := range e.ckpts {
			if c.pos <= n && c.pos > best && (ringSlack == 0 || len(e.toks)-c.pos <= ringSlack) {
				best = c.pos
			}
		}
		return best
	}
	if n < MIN_PREFIX_REUSE_TOKENS {
		return 0
	}
	return n
}

// reset forgets every entry and adopts geom (nil entries for each region).
func (c *prefixCache) reset(geom kvCacheGeometry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.geom = geom
	c.entries = make([]kvCacheEntry, geom.regions)
	c.tick, c.poolID = 0, 0
}

// clear forgets everything and the geometry, e.g. when the pool is freed.
func (c *prefixCache) clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.geom, c.poolID = kvCacheGeometry{}, 0
	c.entries = nil
}

// adopt makes the cache describe a pool of shape g, forgetting everything if
// that is not the shape it already described.
func (c *prefixCache) adopt(g kvCacheGeometry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.geom.sameShape(g) && len(c.entries) == g.regions {
		return
	}
	c.geom = g
	c.entries = make([]kvCacheEntry, g.regions)
	c.tick, c.poolID = 0, 0
}

// bindPool records the address of the pool the entries live in. It reports
// false -- and forgets every entry -- if that is not the pool they were
// recorded against (the pool was freed or reallocated, so its contents are
// gone). The first bind after a reset always succeeds.
func (c *prefixCache) bindPool(id uintptr) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.poolID == 0 || c.poolID == id {
		c.poolID = id
		return true
	}
	c.entries = make([]kvCacheEntry, len(c.entries))
	c.tick, c.poolID = 0, id
	return false
}

// plan chooses which region each row of a call runs on and, per row, how many
// leading tokens are already in it.
//
// A row finds its conversation whichever region holds it: every row is matched to
// the entry it shares the most with (reusable tokens first, then shared tokens,
// then the older entry), a row that matches nothing takes the least recently used
// entry, and then the entries are moved so that the call's rows occupy the
// contiguous run of regions r0.. its dispatch addresses. A move is a swap of two
// regions' contents; swaps lists them, in order, as pairs of region indices, and
// the entries here have already been rearranged to match, so the caller only has
// to carry the same swaps out on the pool. The entry a row displaces from the
// window is swapped out to the region the row's own entry vacated, so a
// conversation that is not part of this call keeps its cache.
//
// A hybrid model reuses a multi-sequence call only when hybridBatch says the
// driver can leave a padded row's recurrent state alone (see PadRowSkip): its
// state is advanced by every row of every prefill tile, so a row that has nothing
// left to prefill would otherwise be advanced again by each later tile.
func (c *prefixCache) plan(prompts [][]int32, hybridBatch bool) (r0 int, reuse []int, swaps [][2]int) {
	return c.planOpts(prompts, hybridBatch, false)
}

// planOpts is plan with fresh: no row may take anything from a region (a measurement that needs every prefill row, see MeasureAttnMass), and every row lands on the entry nobody wants:
// an empty region first, then the least recently used one, so the conversations of the other regions keep their cache.
func (c *prefixCache) planOpts(prompts [][]int32, hybridBatch, fresh bool) (r0 int, reuse []int, swaps [][2]int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	b := len(prompts)
	reuse = make([]int, b)
	n := len(c.entries)
	if b == 0 || b > n {
		return 0, reuse, nil
	}
	hybrid := c.geom.hybrid
	allowReuse := !hybrid || b == 1 || hybridBatch

	type pair struct {
		row, entry, reusable, shared int
		age                          uint64
	}
	var pairs []pair
	reusableOf := make([][]int, b)
	for i := range prompts {
		reusableOf[i] = make([]int, n)
		for e := 0; e < n; e++ {
			shared := commonPrefixLen(c.entries[e].toks, prompts[i])
			ru := 0
			if allowReuse {
				ru = c.entries[e].reusable(prompts[i], hybrid, c.geom.ringSlack)
			}
			reusableOf[i][e] = ru
			// A few shared leading tokens (BOS, the start of a chat-template turn) are no conversation: a row that shares less than MIN_PREFIX_REUSE_TOKENS with an entry does not claim it
			// (it would overwrite the conversation of another request that only starts the same way). A recurrent model whose entry has no checkpoint there yet still lands on the entry
			// it shares the most with (below), so the call can learn where it departs.
			if (ru > 0 || shared >= MIN_PREFIX_REUSE_TOKENS) && !fresh {
				pairs = append(pairs, pair{i, e, ru, shared, c.entries[e].lastUse})
			}
		}
	}
	// Reusable tokens first; when nothing is reusable yet (a recurrent model that has
	// not checkpointed the right place) the entry holding the most of the prompt, so
	// the call lands on its own conversation and can learn where it departs.
	sort.SliceStable(pairs, func(x, y int) bool {
		a, d := pairs[x], pairs[y]
		if a.reusable != d.reusable {
			return a.reusable > d.reusable
		}
		if a.shared != d.shared {
			return a.shared > d.shared
		}
		return a.age < d.age
	})
	chosen := make([]int, b) // row -> entry
	for i := range chosen {
		chosen[i] = -1
	}
	taken := make([]bool, n)
	for _, p := range pairs {
		if chosen[p.row] < 0 && !taken[p.entry] {
			chosen[p.row], taken[p.entry] = p.entry, true
		}
	}
	// A row with no conversation anywhere takes the least recently used entry, so a
	// cold request does not evict a live one.
	var free []int
	for e := 0; e < n; e++ {
		if !taken[e] {
			free = append(free, e)
		}
	}
	sort.SliceStable(free, func(x, y int) bool { return c.entries[free[x]].lastUse < c.entries[free[y]].lastUse })
	for i := range chosen {
		if chosen[i] < 0 {
			chosen[i], free = free[0], free[1:]
			taken[chosen[i]] = true
		}
	}

	// The window that leaves the most rows where their entry already is; among
	// equals the one that displaces the oldest entries.
	bestStart, bestHits := 0, -1
	var bestAge uint64
	for start := 0; start+b <= n; start++ {
		hits := 0
		var age uint64
		for i := 0; i < b; i++ {
			if chosen[i] == start+i {
				hits++
			}
			if !taken[start+i] {
				age += c.entries[start+i].lastUse
			}
		}
		if hits > bestHits || (hits == bestHits && age < bestAge) {
			bestStart, bestHits, bestAge = start, hits, age
		}
	}

	for i := range prompts {
		if !fresh {
			reuse[i] = reusableOf[i][chosen[i]]
		}
	}
	at := make([]int, n)  // entry -> region it sits in now
	occ := make([]int, n) // region -> entry sitting in it now
	for e := range at {
		at[e], occ[e] = e, e
	}
	for i := 0; i < b; i++ {
		t, e := bestStart+i, chosen[i]
		p := at[e]
		if p == t {
			continue
		}
		other := occ[t]
		occ[t], occ[p] = e, other
		at[e], at[other] = t, p
		c.entries[t], c.entries[p] = c.entries[p], c.entries[t]
		swaps = append(swaps, [2]int{t, p})
	}
	return bestStart, reuse, swaps
}

// commit records what the regions of a finished call now hold: for each row the
// prompt plus the generated tokens whose K/V was written (every generated token
// but the last, which is sampled and never fed back).
//
// reuse[i] is how many leading tokens row i took from the region's previous
// contents; a hybrid entry keeps the checkpoints of that previous entry that lie
// at or before it (they describe a prefix the new tokens still share) and adds
// the ones this call took (fresh[i]).
func (c *prefixCache) commit(r0 int, prompts [][]int32, generated [][]int32, reuse []int, fresh [][]kvCkpt) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range prompts {
		if r0+i >= len(c.entries) {
			return
		}
		c.tick++
		fed := 0
		if g := len(generated[i]); g > 0 {
			fed = g - 1
		}
		toks := make([]int32, 0, len(prompts[i])+fed)
		toks = append(toks, prompts[i]...)
		toks = append(toks, generated[i][:fed]...)

		e := &c.entries[r0+i]
		var ckpts []kvCkpt
		if c.geom.hybrid {
			if i < len(reuse) {
				for _, k := range e.ckpts {
					if k.pos <= reuse[i] {
						ckpts = append(ckpts, k)
					}
				}
			}
			if i < len(fresh) {
				ckpts = append(ckpts, fresh[i]...)
			}
			ckpts = dedupeCheckpoints(ckpts)
		}
		e.toks, e.promptLen, e.lastUse, e.ckpts = toks, len(prompts[i]), c.tick, ckpts
	}
}

// dedupeCheckpoints sorts by position, keeps one per position (the latest
// listed) and bounds the count, dropping the shortest first: they save the
// least when reused.
func dedupeCheckpoints(in []kvCkpt) []kvCkpt {
	byPos := map[int]kvCkpt{}
	for _, k := range in {
		byPos[k.pos] = k
	}
	out := make([]kvCkpt, 0, len(byPos))
	for _, k := range byPos {
		out = append(out, k)
	}
	sort.Slice(out, func(a, b int) bool { return out[a].pos < out[b].pos })
	if len(out) > MAX_CHECKPOINTS_PER_REGION {
		out = out[len(out)-MAX_CHECKPOINTS_PER_REGION:]
	}
	return out
}

// invalidate empties regions [r0, r0+n): their K/V is no longer trustworthy
// (an error or cancellation left a call half done).
func (c *prefixCache) invalidate(r0, n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := r0; i < r0+n && i < len(c.entries); i++ {
		c.entries[i] = kvCacheEntry{}
	}
}

// checkpointAt returns the saved recurrent state of region r at exactly pos
// tokens, or nil.
func (c *prefixCache) checkpointAt(r, pos int) []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	if r < 0 || r >= len(c.entries) {
		return nil
	}
	for _, k := range c.entries[r].ckpts {
		if k.pos == pos {
			return k.blob
		}
	}
	return nil
}

// MAX_TAIL_TOKENS bounds how long a prompt tail is assumed to be non-recurring.
const MAX_TAIL_TOKENS = 256

// checkpointStops says where a hybrid call, resuming at from, should take extra
// checkpoints while it prefills, and whether the checkpoint at the very end of
// the prompt is still worth taking.
//
// A recurrent model can only resume from a checkpoint, and a prompt never
// resumes at its own end: the next prompt appends messages BEFORE its own
// generation header, so the last few tokens of the old one are not shared. Two
// positions are learnable from how this prompt compares with what the region
// held, and both tend to recur in the next one:
//
//   - the point where the prompt DEPARTED from the region (a plan or history
//     block that changed, say), and
//   - the end of the prompt's MESSAGES: its length minus the tail length the
//     previous call showed (its prompt length minus where this one departed).
//
// As long as the tail is not known (a new conversation), MAX_TAIL_TOKENS stands in for it, so that already the second prompt of a
// conversation resumes and not only the third.
//
// Positions are ascending, strictly inside (from+MIN_CHECKPOINT_SPAN, len-1),
// and skip any that already have a checkpoint. endToo is false once the
// messages-end position is known, since it then supersedes the prompt end.
func (c *prefixCache) checkpointStops(r int, prompt []int32, from int) (stops []int, endToo bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.geom.hybrid || r < 0 || r >= len(c.entries) {
		return nil, true
	}
	e := &c.entries[r]
	have := map[int]bool{}
	for _, k := range e.ckpts {
		have[k.pos] = true
	}
	add := func(p int) {
		if p >= from+MIN_CHECKPOINT_SPAN && p < len(prompt)-1 && !have[p] {
			have[p] = true
			stops = append(stops, p)
		}
	}
	endToo = true
	if len(e.toks) > 0 {
		d := commonPrefixLen(e.toks, prompt)
		if d < len(e.toks) {
			add(d)
		}
		if tail := e.promptLen - d; tail > 0 && tail <= MAX_TAIL_TOKENS {
			add(len(prompt) - tail)
			endToo = false
		}
	}
	if endToo {
		add(len(prompt) - MAX_TAIL_TOKENS)
	}
	sort.Ints(stops)
	return stops, endToo
}
