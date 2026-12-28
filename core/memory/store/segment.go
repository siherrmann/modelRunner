// Segmentation (ex package segment, W2.4): cuts a token stream into units from the content alone (EM-LLM style: surprise + representation drift, then a local
// modularity-like refinement). It holds the generic tokenizer, the Embedder interface (implemented by the engine with the model's
// representation) and the Segmenter. Write path of the memory (filler); imports the standard library only.

package store

import (
	"math"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// DefaultSeg is the default segmentation.
func DefaultSeg() models.SegConfig {
	return models.SegConfig{Window: 12, MinUnit: 24, MaxUnit: 256, Gamma: 1.0, SurpriseW: 0.5, RefineR: 8, SurpriseOn: true}
}

// Ring is a ring of weighted token vectors addressed by absolute token index.
type Ring struct {
	D    int
	N    int // tokens pushed
	cap  int
	vecs []float32
	sur  []float32
}

func newRing(d, cap int) *Ring {
	return &Ring{D: d, cap: cap, vecs: make([]float32, cap*d), sur: make([]float32, cap)}
}

func (r *Ring) push(v []float32, sur float32) {
	i := r.N % r.cap
	copy(r.vecs[i*r.D:(i+1)*r.D], v)
	r.sur[i] = sur
	r.N++
}

func (r *Ring) vec(i int) []float32 {
	j := i % r.cap
	return r.vecs[j*r.D : (j+1)*r.D]
}

// Has reports whether token i is still inside the ring.
func (r *Ring) Has(i int) bool { return i >= 0 && i < r.N && i >= r.N-r.cap }

// Sum is the sum of vectors over [a,b) into dst.
func (r *Ring) Sum(a, b int, dst []float32) {
	for i := range dst {
		dst[i] = 0
	}
	for t := a; t < b; t++ {
		vec.Axpy(1, r.vec(t), dst)
	}
}

// Segmenter detects boundaries in a token stream. Push returns the boundary
// positions (absolute token index where a new unit starts) decided so far;
// decisions lag the stream by about 1.5*Window tokens.
type Segmenter struct {
	cfg  models.SegConfig
	r    *Ring
	sig  []float64 // signal ring
	mean float64
	m2   float64
	cnt  float64
	last int // last boundary position (start of the open unit)
	// surprise model: a bounded bigram table (aged when it overflows) and the unigram counts of the owner of the vocabulary (Uni returns the count of a
	// word BEFORE the word being pushed is counted)
	bi  *bigramTable
	Uni func(tok uint32) uint32
	tot uint32
	prv uint32
	// scratch
	l, rr []float32
	nl    []bool
}

// NewSegmenter creates a segmenter over d-dimensional vectors.
func NewSegmenter(d int, cfg models.SegConfig) *Segmenter {
	cap := 4*cfg.MaxUnit + 8*cfg.Window
	sc := cfg.SurpriseCap
	if sc <= 0 {
		sc = DefaultSurpriseCap
	}
	return &Segmenter{cfg: cfg, r: newRing(d, cap), sig: make([]float64, cap), bi: newBigramTable(sc), Uni: func(uint32) uint32 { return 0 },
		l: make([]float32, d), rr: make([]float32, d), nl: make([]bool, cap)}
}

// Ring exposes the vector ring (valid for recent tokens).
func (s *Segmenter) Ring() *Ring { return s.r }

// Push adds token id tok with (already weighted) vector v and returns new
// boundaries.
func (s *Segmenter) Push(tok uint32, v []float32, nl bool) []int {
	s.nl[s.r.N%len(s.nl)] = nl
	// surprise from an online bigram model with unigram back-off
	pu := (float64(s.Uni(tok)) + 0.5) / (float64(s.tot) + 1000)
	c1 := float64(s.Uni(s.prv))
	c2 := float64(s.bi.get(uint64(s.prv)<<32 | uint64(tok)))
	p := (c2 + 2*pu) / (c1 + 2)
	sur := float32(-math.Log2(p))
	s.bi.inc(uint64(s.prv)<<32 | uint64(tok))
	s.tot++
	s.prv = tok
	s.r.push(v, sur)
	n := s.r.N
	W := s.cfg.Window
	var out []int
	// candidate position c: right window [c,c+W) complete when n-1 >= c+W-1
	c := n - W
	if c-W < 0 {
		return nil
	}
	s.r.Sum(c-W, c, s.l)
	s.r.Sum(c, c+W, s.rr)
	drift := 1 - float64(vec.Cosine(s.l, s.rr))
	var ms float64
	for t := c; t < c+3 && t < n; t++ {
		ms += float64(s.r.sur[t%s.r.cap])
	}
	ms /= 3
	// running statistics of both signals via EMA
	sg := drift
	if s.cfg.SurpriseOn && !s.cfg.DriftOnly {
		sg = drift + s.cfg.SurpriseW*ms/10
	}
	s.cnt++
	a := 0.002
	if s.cnt < 500 {
		a = 1 / s.cnt
	}
	d := sg - s.mean
	s.mean += a * d
	s.m2 = (1-a)*s.m2 + a*d*d
	if s.cfg.BlankPrior > 0 && c >= 2 && s.nl[(c-1)%len(s.nl)] && s.nl[(c-2)%len(s.nl)] && !s.nl[c%len(s.nl)] {
		sg += s.cfg.BlankPrior
	}
	s.sig[c%len(s.sig)] = sg
	// local maximum decision at position q = c - W/2 (needs W/2 lookahead)
	q := c - W/2
	if q <= s.last+0 || q < W {
		return nil
	}
	sq := s.sig[q%len(s.sig)]
	std := math.Sqrt(s.m2) + 1e-9
	thr := s.mean + s.cfg.Gamma*std
	isMax := sq > thr
	for t := q - W/2; isMax && t <= q+W/2; t++ {
		if t != q && s.sig[t%len(s.sig)] >= sq {
			isMax = false
		}
	}
	forced := q-s.last >= s.cfg.MaxUnit
	if (isMax && q-s.last >= s.cfg.MinUnit) || forced {
		s.last = q
		out = append(out, q)
	}
	return out
}

// DefaultSurpriseCap is the default capacity of the bigram table of the surprise model.
const DefaultSurpriseCap = 1 << 16

// bigramTable counts word bigrams in a table of bounded size (open addressing, 12 bytes per slot). The exact counts of the former Go map grew with the
// stream (O(tokens) memory, rebuilt from the whole word stream at every restart); here the table holds at most `cap` distinct bigrams, and when one more
// arrives all counts are halved and the zeros dropped ("aging": the model forgets bigrams that stopped occurring). A stream with fewer distinct bigrams
// than the capacity behaves exactly as before. The table is part of the structure checkpoint (struct_mem.go), so a restart continues with the same counts.
type bigramTable struct {
	keys    []uint64 // key+1; 0 = empty slot (word ids stay below 2^31)
	vals    []uint32
	n       int
	cap     int
	maxSize int
	mask    uint64
}

func newBigramTable(capacity int) *bigramTable {
	maxSize := 16
	for maxSize < 2*capacity {
		maxSize <<= 1
	}
	size := min(maxSize, 4096) // grows with the number of bigrams, up to maxSize slots
	return &bigramTable{keys: make([]uint64, size), vals: make([]uint32, size), cap: capacity, maxSize: maxSize, mask: uint64(size - 1)}
}

func bigramHash(k uint64) uint64 {
	k ^= k >> 33
	k *= 0xff51afd7ed558ccd
	k ^= k >> 33
	k *= 0xc4ceb9fe1a85ec53
	k ^= k >> 33
	return k
}

func (t *bigramTable) get(key uint64) uint32 {
	for i := bigramHash(key) & t.mask; ; i = (i + 1) & t.mask {
		switch t.keys[i] {
		case 0:
			return 0
		case key + 1:
			return t.vals[i]
		}
	}
}

func (t *bigramTable) inc(key uint64) {
	for i := bigramHash(key) & t.mask; ; i = (i + 1) & t.mask {
		switch t.keys[i] {
		case 0:
			t.put(key+1, 1)
			for t.n > t.cap {
				t.age()
			}
			return
		case key + 1:
			t.vals[i]++
			return
		}
	}
}

// age halves every count and drops the entries that reach zero.
func (t *bigramTable) age() {
	ok, ov := t.keys, t.vals
	t.keys, t.vals, t.n = make([]uint64, len(ok)), make([]uint32, len(ov)), 0 // (same slot count: the table stays as large as it grew)
	for i, k := range ok {
		if k == 0 || ov[i]>>1 == 0 {
			continue
		}
		t.put(k, ov[i]>>1)
	}
}

// put inserts a key that is known to be absent (the table doubles while it is more than half full and below its maximum size).
func (t *bigramTable) put(key1 uint64, v uint32) {
	if (t.n+1)*2 > len(t.keys) && len(t.keys) < t.maxSize {
		t.grow()
	}
	for i := bigramHash(key1-1) & t.mask; ; i = (i + 1) & t.mask {
		if t.keys[i] == 0 {
			t.keys[i], t.vals[i] = key1, v
			t.n++
			return
		}
	}
}

// each visits the entries in slot order.
func (t *bigramTable) each(f func(key uint64, v uint32)) {
	for i, k := range t.keys {
		if k != 0 {
			f(k-1, t.vals[i])
		}
	}
}

func (t *bigramTable) grow() {
	ok, ov := t.keys, t.vals
	size := len(ok) * 2
	t.keys, t.vals, t.mask, t.n = make([]uint64, size), make([]uint32, size), intconv.To[uint64](size-1), 0
	for i, k := range ok {
		if k != 0 {
			t.put(k, ov[i])
		}
	}
}
