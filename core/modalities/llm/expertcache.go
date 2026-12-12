package llm

import (
	"fmt"
	"sort"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// expertCache is the VRAM residency tier of the expert store: a pool of unit-sized slots holding the experts the
// router has been picking most. Which experts are resident is invisible to the kernels -- the pointer table simply
// points a resident (layer, expert) at its slot and every other one at its pinned host copy -- so the policy runs
// on the host between decode steps with nothing but the device-side usage counters as input.
//
// Policy: every refresh reads the per-(layer, expert) use counters the router increments, folds the delta since the
// last refresh into an exponentially decayed score, and moves the best-scoring experts into slots (evicting the
// worst resident ones) with a bounded number of unit copies per refresh, hysteresis against thrashing, and one table
// upload when anything moved.
type expertCache struct {
	s      *expertStore
	dev    cacheDev // device side effects (real driver, or a recorder for the policy simulator)
	pool   backend.DevicePtr
	slots  int
	slotOf []int32 // per (layer*experts+expert): slot, or -1
	owner  []int32 // per slot: (layer*experts+expert), or -1
	free   []int32

	score    []float32 // decayed use counts of the decode steps (what a decode refresh optimises for)
	scorePre []float32 // the same for prefill tiles: a tile routes a hundred rows at once, so mixing the two in one table made the cache
	// stay tuned to the last ingestion for ~1800 decode steps (decode 118 -> 73 tok/s after a 4k ingest, back only slowly)
	prev    []uint32
	cur     []uint32
	elig    []int32 // every (layer, expert) index the cache may hold
	cand    []int32 // scratch for refresh
	fresh   []int32
	victims []int32
	want    []bool

	decay                      float32
	every                      int // decode steps between refreshes
	maxMoves                   int
	hits                       uint64 // statistics: routed (token, expert) uses served from VRAM / host since the last reset
	misses                     uint64
	decodeHits0, decodeMisses0 uint64
	moved                      uint64
	refreshes                  int
	promptRows                 int // prefill tiles of at most this many rows (the prompt of a turn, the memory tail tiles) count as decode history (128)
}

// newExpertCache allocates `bytes` of VRAM as slots (0 slots = no cache). The pool is one allocation.
func (s *expertStore) newExpertCache(bytes int64) error {
	n := int(bytes / s.unitBytes)
	backed := 0
	for l := range s.isMoE {
		if s.isMoE[l] && !s.vram[l] {
			backed++
		}
	}
	if max := backed * s.experts; n > max {
		n = max
	}
	if n <= 0 {
		return nil
	}
	pool, err := s.driver.Alloc(int64(n) * s.unitBytes)
	if err != nil {
		return fmt.Errorf("expert cache: allocating %d slots (%d MB): %w", n, int64(n)*s.unitBytes>>20, err)
	}
	s.initCache(n, pool, realDev{s})
	// slot-pool addresses go into the table as experts are promoted, so it needs declaring too
	s.declareResident()
	return nil
}

// initCache builds the policy state for n slots (pool is the device slot pool, nil for the simulator).
func (s *expertStore) initCache(n int, pool backend.DevicePtr, dev cacheDev) {
	c := &expertCache{
		s: s, pool: pool, slots: n, dev: dev,
		slotOf: make([]int32, s.layers*s.experts), owner: make([]int32, n),
		score: make([]float32, s.layers*s.experts), scorePre: make([]float32, s.layers*s.experts), prev: make([]uint32, s.layers*s.experts), cur: make([]uint32, s.layers*s.experts),
		decay: 0.97, every: 8, maxMoves: 384,
	}
	c.promptRows = 128
	for i := range c.slotOf {
		c.slotOf[i] = -1
	}
	c.want = make([]bool, s.layers*s.experts)
	for l := 0; l < s.layers; l++ {
		if s.isMoE[l] && !s.vram[l] {
			for e := 0; e < s.experts; e++ {
				c.elig = append(c.elig, int32(l*s.experts+e))
			}
		}
	}
	c.cand = make([]int32, 0, len(c.elig))
	for i := n - 1; i >= 0; i-- {
		c.owner[i] = -1
		c.free = append(c.free, int32(i))
	}
	s.cache = c
}

func (c *expertCache) close() {
	if c == nil {
		return
	}
	if c.pool != nil {
		_ = c.s.driver.Free(c.pool)
		c.pool = nil
	}
}

// refresh folds the router's use counters into the scores and promotes/evicts experts. It must run between
// device steps (nothing reading the table or the pool is in flight). It returns the number of units moved.
func (c *expertCache) refresh() (int, error) { return c.refreshPhase(false) }

// refreshPrefill is refresh for a prefill tile: the tile's routing is folded into the prefill scores and the cache is tuned for the
// prefill (see scorePre); the decode scores keep the history of the decode steps.
func (c *expertCache) refreshPrefill(rows int) (int, error) {
	if c != nil && rows <= c.promptRows {
		// the prompt of a turn routes like its answer: it counts as decode history (separating it made the steady-state decode 8 % slower), only the
		// big tiles of an ingestion, which route like nothing that will be decoded, get their own table
		return c.refreshPhase(false)
	}
	return c.refreshPhase(true)
}

func (c *expertCache) refreshPhase(prefill bool) (int, error) {
	if c == nil {
		return 0, nil
	}
	sc := c.score
	if prefill {
		sc = c.scorePre
	}
	if err := c.dev.sync(); err != nil {
		return 0, fmt.Errorf("expert cache: device sync: %w", err)
	}
	if err := c.dev.readUsage(c.cur); err != nil {
		return 0, fmt.Errorf("expert cache: reading usage counters: %w", err)
	}
	c.refreshes++
	any := false
	for i, u := range c.cur {
		d := u - c.prev[i]
		c.prev[i] = u
		sc[i] = sc[i]*c.decay + float32(d)
		if d > 0 {
			any = true
			if c.slotOf[i] >= 0 {
				c.hits += uint64(d)
			} else {
				c.misses += uint64(d)
			}
		}
	}
	if !any && c.refreshes > 1 {
		return 0, nil
	}
	eff := sc
	// desired set: the `slots` best-scoring routed experts with a nonzero score (quickselect, no full sort)
	idx := c.cand[:0]
	for _, i := range c.elig {
		if eff[i] > 0 {
			idx = append(idx, i)
		}
	}
	if len(idx) > c.slots {
		selectTopK(idx, eff, c.slots)
		idx = idx[:c.slots]
	}
	c.cand = idx
	clear(c.want)
	c.fresh = c.fresh[:0]
	for _, i := range idx {
		c.want[i] = true
		if c.slotOf[i] < 0 {
			c.fresh = append(c.fresh, i)
		}
	}
	fresh := c.fresh
	sort.Slice(fresh, func(a, b int) bool { return eff[fresh[a]] > eff[fresh[b]] })
	// victims: resident experts that are not wanted, worst score first
	victims := c.victims[:0]
	if len(c.free) < len(fresh) { // only needed once the pool is full
		for sl, o := range c.owner {
			if o >= 0 && !c.want[o] {
				victims = append(victims, int32(sl))
			}
		}
		sort.Slice(victims, func(a, b int) bool { return eff[c.owner[victims[a]]] < eff[c.owner[victims[b]]] })
	}
	c.victims = victims

	moves := 0
	changed := false
	limit := c.maxMoves
	if c.refreshes <= 2 {
		limit = 1 << 20 // the first refreshes see the prompt's routing: fill the pool at once
	}
	for _, i := range fresh {
		if moves >= limit {
			break
		}
		if c.slotOf[i] >= 0 {
			continue
		}
		var slot int32 = -1
		if n := len(c.free); n > 0 {
			slot = c.free[n-1]
			c.free = c.free[:n-1]
		} else if len(victims) > 0 {
			v := victims[0]
			// hysteresis: do not replace an expert that is nearly as hot
			if eff[i] < 1.25*eff[c.owner[v]]+1 {
				continue
			}
			victims = victims[1:]
			old := c.owner[v]
			c.slotOf[old] = -1
			c.dev.toHost(int(old))
			slot = v
		} else {
			break
		}
		if err := c.dev.toSlot(int(i), slot); err != nil {
			return moves, err
		}
		c.owner[slot] = i
		c.slotOf[i] = slot
		moves++
		changed = true
	}
	if changed {
		if err := c.dev.uploadTable(); err != nil {
			return moves, err
		}
	}
	c.moved += uint64(moves)
	return moves, nil
}

// ExpertStats summarises the routed-expert residency of the last generations (see ModelRunner.ExpertStats).
type ExpertStats struct {
	Layers, Experts int   // routed layers x experts per layer
	UnitBytes       int64 // bytes of one expert (gate|up|down)
	HostBytes       int64 // size of the pinned host store
	Slots, Resident int   // VRAM cache slots and how many hold an expert
	Hits, Misses    uint64
	DecodeHits      uint64 // routed uses served from VRAM / from host memory since the last decode start
	DecodeMisses    uint64
	Moved           uint64 // units copied host -> VRAM
	Refreshes       int
}

// HitRate is the share of routed uses served from the VRAM cache.
func (e ExpertStats) HitRate() float64 {
	if e.Hits+e.Misses == 0 {
		return 0
	}
	return float64(e.Hits) / float64(e.Hits+e.Misses)
}

// ExpertStats reports the expert store's residency statistics; ok is false for a model without routed experts.
func (mr *ModelRunner) ExpertStats() (ExpertStats, bool) {
	s := mr.experts
	if s == nil {
		return ExpertStats{}, false
	}
	st := ExpertStats{Layers: countTrue(s.isMoE), Experts: s.experts, UnitBytes: s.unitBytes, HostBytes: s.hostSize}
	if c := s.cache; c != nil {
		st.Slots, st.Resident = c.slots, c.slots-len(c.free)
		st.Hits, st.Misses, st.Moved, st.Refreshes = c.hits, c.misses, c.moved, c.refreshes
		st.DecodeHits, st.DecodeMisses = c.hits-c.decodeHits0, c.misses-c.decodeMisses0
	}
	return st, true
}

// markDecodeStart remembers the counters at the start of a decode phase so DecodeHits/DecodeMisses cover decode only.
func (c *expertCache) markDecodeStart() {
	if c != nil {
		c.decodeHits0, c.decodeMisses0 = c.hits, c.misses
	}
}

// reset empties the cache: every table entry points back at the host copy, scores and statistics restart. Used by
// benchmarks and tests that compare policies from a cold cache.
func (c *expertCache) reset() error {
	if c == nil {
		return nil
	}
	if err := c.dev.sync(); err != nil {
		return err
	}
	for i := range c.slotOf {
		if c.slotOf[i] >= 0 {
			c.dev.toHost(i)
		}
		c.slotOf[i] = -1
		c.score[i] = 0
		c.scorePre[i] = 0
	}
	c.free = c.free[:0]
	for i := c.slots - 1; i >= 0; i-- {
		c.owner[i] = -1
		c.free = append(c.free, int32(i))
	}
	if err := c.dev.readUsage(c.cur); err != nil {
		return err
	}
	copy(c.prev, c.cur)
	c.hits, c.misses, c.moved, c.refreshes, c.decodeHits0, c.decodeMisses0 = 0, 0, 0, 0, 0, 0
	return c.dev.uploadTable()
}

// selectTopK reorders idx so its first k entries are the k with the highest score (any order inside each part):
// iterative quickselect, O(len) on average.
func selectTopK(idx []int32, score []float32, k int) {
	lo, hi := 0, len(idx)-1
	for lo < hi {
		pivot := score[idx[(lo+hi)/2]]
		i, j := lo, hi
		for i <= j {
			for score[idx[i]] > pivot {
				i++
			}
			for score[idx[j]] < pivot {
				j--
			}
			if i <= j {
				idx[i], idx[j] = idx[j], idx[i]
				i++
				j--
			}
		}
		switch {
		case k-1 <= j:
			hi = j
		case k-1 >= i:
			lo = i
		default:
			return
		}
	}
}

// cacheDev is everything the residency policy does to the machine, so the policy itself can run against a
// recorder in a test as well as against the real driver.
type cacheDev interface {
	sync() error
	readUsage(dst []uint32) error // cumulative per-(layer, expert) use counters
	toHost(i int)                 // point table entry i back at its pinned host copy
	toSlot(i int, slot int32) error
	uploadTable() error
}

// realDev drives the actual driver; pool is the slot pool base.
type realDev struct {
	s *expertStore
}

func (d realDev) sync() error { return d.s.driver.SynchronizeDevice() }

func (d realDev) readUsage(dst []uint32) error {
	return d.s.driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4), d.s.usage)
}

// slotBuffers is the cache's own allocation, for the residency list the table entries into it depend on.
func (c *expertCache) slotBuffers() []backend.DevicePtr {
	if c == nil || c.pool == nil {
		return nil
	}
	return []backend.DevicePtr{c.pool}
}

func (d realDev) hostAddr(i int) uint64 {
	s := d.s
	l, e := i/s.experts, i%s.experts
	return uint64(expertUnitAddress(s.hostPtrs[l])) + uint64(e)*uint64(s.unitBytes)
}

func (d realDev) toHost(i int) { d.s.tableShadow[i] = d.hostAddr(i) }

func (d realDev) toSlot(i int, slot int32) error {
	s := d.s
	c := s.cache
	l, e := i/s.experts, i%s.experts
	var src []byte
	if s.hostBufs[l] != nil {
		src = s.hostBufs[l]
	} else {
		src = s.hostOnly[l].(interface{ Bytes() []byte }).Bytes()
	}
	dst := c.pool.Offset(int64(slot)*s.unitBytes, s.unitBytes)
	if err := s.driver.MemcpyH2D(dst, src[int64(e)*s.unitBytes:int64(e+1)*s.unitBytes]); err != nil {
		return fmt.Errorf("expert cache: promoting layer %d expert %d: %w", l, e, err)
	}
	s.tableShadow[i] = uint64(expertUnitAddress(dst))
	return nil
}

func (d realDev) uploadTable() error {
	s := d.s
	if err := s.driver.MemcpyH2D(s.table, unsafe.Slice((*byte)(unsafe.Pointer(&s.tableShadow[0])), len(s.tableShadow)*8)); err != nil {
		return fmt.Errorf("expert cache: table upload: %w", err)
	}
	return nil
}
