package autograd

import (
	"container/list"
	"hash/fnv"
	"math"
	"sync"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// FrozenCache remembers what the frozen part of a graph computes.
//
// With an adapter on the last layers only, every node upstream of the first trainable parameter
// computes the same values on every pass over the same input: they do not depend on anything that
// training changes. A training run passes over each example many times (the loss before, every
// optimizer step, the loss after), so computing that part once per example saves its share of
// every later pass, in the forward pass and in the recomputation of checkpointed blocks.
//
// The cache is keyed by the graph inputs. It stores the boundary values: the outputs of frozen
// nodes that a non-frozen node reads (or that are requested as targets). On a hit the frozen nodes
// are not run and the boundary values are injected; on a miss the pass runs as usual and its
// boundary values are handed to the cache. Entries are evicted least-recently-used once the
// tensors they hold exceed the budget.
//
// An entry is only valid for the same set of frozen nodes: freezing or unfreezing an adapter
// changes it, and such an entry is dropped instead of being served stale.
type FrozenCache struct {
	mu     sync.Mutex
	budget int64
	bytes  int64
	byKey  map[uint64]*list.Element
	lru    *list.List // front = most recently used

	hits, misses int

	hostBudget, hostBytes int64
	hostByKey             map[uint64]*list.Element
	hostLRU               *list.List
}

type frozenEntry struct {
	key    uint64
	frozen []bool // by node: the set the entry was made for
	vals   map[int]*tensor.T
	bytes  int64
}

// NewFrozenCache returns a cache holding at most budgetBytes of tensors (0 disables caching).
func NewFrozenCache(budgetBytes int64) *FrozenCache {
	return &FrozenCache{budget: budgetBytes, byKey: map[uint64]*list.Element{}, lru: list.New()}
}

// Stats reports the hits and misses so far.
func (c *FrozenCache) Stats() (hits, misses int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hits, c.misses
}

// Bytes is the size of the tensors the cache holds.
func (c *FrozenCache) Bytes() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.bytes
}

// Clear frees every entry.
func (c *FrozenCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for c.lru.Len() > 0 {
		c.evictLocked(c.lru.Back())
	}
}

func (c *FrozenCache) evictLocked(el *list.Element) {
	e := c.lru.Remove(el).(*frozenEntry)
	delete(c.byKey, e.key)
	c.bytes -= e.bytes
	for _, t := range e.vals {
		t.Free()
	}
}

// get returns the entry for key if it was made for the same frozen set.
func (c *FrozenCache) get(key uint64, frozen []bool) *frozenEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.byKey[key]
	if ok {
		e := el.Value.(*frozenEntry)
		if sameSet(e.frozen, frozen) {
			c.lru.MoveToFront(el)
			c.hits++
			return e
		}
		c.evictLocked(el)
	}
	c.misses++
	return nil
}

// put hands vals to the cache and reports whether it took them (false: over budget, the caller keeps ownership).
func (c *FrozenCache) put(key uint64, frozen []bool, vals map[int]*tensor.T) bool {
	var size int64
	for _, t := range vals {
		size += int64(t.Size()) * 4
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.budget <= 0 || size > c.budget {
		return false
	}
	if el, ok := c.byKey[key]; ok {
		c.evictLocked(el)
	}
	for c.bytes+size > c.budget && c.lru.Len() > 0 {
		c.evictLocked(c.lru.Back())
	}
	e := &frozenEntry{key: key, frozen: append([]bool(nil), frozen...), vals: vals, bytes: size}
	c.byKey[key] = c.lru.PushFront(e)
	c.bytes += size
	return true
}

func sameSet(a, b []bool) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// inputKey hashes every graph input (ids and data), in the order the graph declares them.
func (g *Graph) inputKey(inputs map[string]*tensor.T) uint64 {
	h := fnv.New64a()
	var buf [4]byte
	put := func(v uint32) {
		buf[0], buf[1], buf[2], buf[3] = intconv.Wrap[byte](v), intconv.Wrap[byte](v>>8), intconv.Wrap[byte](v>>16), byte(v>>24)
		_, _ = h.Write(buf[:])
	}
	for _, name := range g.Inputs {
		t := inputs[name]
		_, _ = h.Write([]byte(name))
		for _, d := range t.Shape {
			put(intconv.To[uint32](d))
		}
		for _, v := range t.IDs {
			put(intconv.Wrap[uint32](v))
		}
		for _, v := range t.Data {
			put(math.Float32bits(v))
		}
	}
	return h.Sum64()
}

// frozenSet marks the needed nodes whose output has no trainable parameter upstream.
func (g *Graph) frozenSet(need, needGrad []bool) []bool {
	f := make([]bool, len(g.Nodes))
	for ni, n := range g.Nodes {
		f[ni] = need[ni] && !needGrad[n.out]
	}
	return f
}

// boundary returns the value ids a frozen set hands to the rest of the graph: outputs of frozen
// nodes read by a node that is not frozen, or requested as targets.
func (g *Graph) boundary(frozen []bool, targets map[int]bool) []int {
	var ids []int
	for ni, n := range g.Nodes {
		if !frozen[ni] {
			continue
		}
		out := false
		if targets[n.out] {
			out = true
		}
		for _, c := range g.consumer[n.out] {
			if !frozen[c] {
				out = true
			}
		}
		if out {
			ids = append(ids, n.out)
		}
	}
	return ids
}

// ---- host tier -------------------------------------------------------------------------------------------------------------------------
// The device tier above is bounded by VRAM (a few examples). The host tier keeps a copy of every boundary in system memory (a 3000-token Flint
// sequence is ~50 MB, a whole 160-sequence run ~8 GB), so epochs after the first skip the frozen layers for every example instead of for the
// few that still fit on the device. A host hit re-uploads the boundary (a few ms) and hands the run tensors it owns and frees itself.

type hostVal struct {
	shape []int
	data  []float32
}

type hostEntry struct {
	key    uint64
	frozen []bool
	vals   map[int]hostVal
	bytes  int64
}

// SetHostBudget enables the host tier with a budget in bytes (0: off).
func (c *FrozenCache) SetHostBudget(bytes int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.hostBudget = bytes
	if c.hostByKey == nil {
		c.hostByKey, c.hostLRU = map[uint64]*list.Element{}, list.New()
	}
	for c.hostBytes > c.hostBudget && c.hostLRU.Len() > 0 {
		c.evictHostLocked(c.hostLRU.Back())
	}
}

// HostBytes is the size of the host tier.
func (c *FrozenCache) HostBytes() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hostBytes
}

func (c *FrozenCache) evictHostLocked(el *list.Element) {
	e := c.hostLRU.Remove(el).(*hostEntry)
	delete(c.hostByKey, e.key)
	c.hostBytes -= e.bytes
}

// getHost returns the host-tier entry for key (a device miss that hits here is counted as a hit).
func (c *FrozenCache) getHost(key uint64, frozen []bool) *hostEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.hostBudget <= 0 {
		return nil
	}
	el, ok := c.hostByKey[key]
	if !ok {
		return nil
	}
	e := el.Value.(*hostEntry)
	if !sameSet(e.frozen, frozen) {
		c.evictHostLocked(el)
		return nil
	}
	c.hostLRU.MoveToFront(el)
	c.misses--
	c.hits++
	return e
}

// putHost copies the boundary values to the host tier (downloading them from the device).
func (c *FrozenCache) putHost(key uint64, frozen []bool, vals map[int]*tensor.T) {
	var size int64
	for _, t := range vals {
		size += int64(t.Size()) * 4
	}
	c.mu.Lock()
	if c.hostBudget <= 0 || size > c.hostBudget {
		c.mu.Unlock()
		return
	}
	if _, ok := c.hostByKey[key]; ok {
		c.mu.Unlock()
		return
	}
	c.mu.Unlock()
	e := &hostEntry{key: key, frozen: append([]bool(nil), frozen...), vals: map[int]hostVal{}, bytes: size}
	for id, t := range vals {
		e.vals[id] = hostVal{shape: append([]int(nil), t.Shape...), data: append([]float32(nil), t.Host()...)}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for c.hostBytes+size > c.hostBudget && c.hostLRU.Len() > 0 {
		c.evictHostLocked(c.hostLRU.Back())
	}
	c.hostByKey[key] = c.hostLRU.PushFront(e)
	c.hostBytes += size
}
