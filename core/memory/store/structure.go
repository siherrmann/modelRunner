package store

import (
	"math"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// structure.go (W3.5): the emergent structure of one principal's stream. It replaces the all-RAM `Memory` (units, graph.Dyn, hierarchy, word stream)
// of V1/V2.W3:
//
//	units     the final segments of the word stream. The sealed ones live in the unit pages of the runs (struct_disk.go); only the units since the last seal
//	          (the tail, bounded by the seal thresholds) are resident. A unit record is self-contained: centroid, word ids, rare words, source blocks.
//	graph     affinity.Lazy: rows with four named channels (seq, sim, ref, use); sealed rows are read from edges.run on demand, only the rows changed since
//	          the last seal and a bounded cache are resident.
//	stream    no word stream any more: the structure keeps the words of the OPEN unit and a counter; positions (Start/End) are numbers in the unit record.
//	vocab     words, counts and document frequencies: O(vocabulary), not O(tokens).
//	routing   the hierarchy is gone: the candidates of a new unit's similarity edges and of a query's seeds are the tail plus the sealed pages whose head
//	          centroid (models.HeadSpec SumVec) is closest; up to ScanAll pages everything is scanned (the former flat scan).
//
// Everything below is mutated under the index lock (memory_index.go).

// Affinity channels of the store's unit graph (models.AffSeq...).
const (
	chSeq = models.AffSeq
	chSim = models.AffSim
	chRef = models.AffRef
	chUse = models.AffUse
)

// StructConfig is the configuration of the structure.
type StructConfig struct {
	Seg  models.SegConfig
	Aff  models.AffinitySpec // channels, hand weights, MaxDeg, KNN, MinSim, RareDF, PostCap
	WSum float32             // weight of a summary -> member edge (carried by the ref channel)

	// Summaries: a community needs SummaryMin units, its newest unit must be StableT units old, a summary covers at most MaxGroup of its most central units.
	SummaryMin, StableT, MaxGroup int

	// Scan policy for the sealed unit pages (struct_disk.go): up to ScanAll pages every unit is a candidate (exact); beyond, the LinkPages (new unit) /
	// QueryPages (seeds of a question) pages whose head centroid is closest to the vector, plus the newest page, are scanned. RowCache bounds the clean rows
	// the graph keeps after a read.
	ScanAll, LinkPages, QueryPages int
	RowCache                       int
}

// DefaultStructConfig is the default configuration. The weight of the use channel is 1 (W3.5 deviation from models.DefaultAffinity, whose hand weight is 0
// until the outcome log of W6 learns it): the success-gated feedback of Maintenance.Learn keeps the strength it had as a scalar edge weight.
func DefaultStructConfig() StructConfig {
	aff := models.DefaultAffinity()
	aff.Hand[chUse] = 1
	return StructConfig{Seg: DefaultSeg(), Aff: aff, WSum: 0.8, SummaryMin: 4, StableT: 20, MaxGroup: 12, ScanAll: 128, LinkPages: 32, QueryPages: 64, RowCache: 4096}
}

// DefaultRetrieve is the default retrieval step.
func DefaultRetrieve() models.SeedOpts {
	return models.SeedOpts{Seeds: 4, Budget: 12, Steps: 2, Decay: 0.5, Keep: 64, Lex: true, SeedTemp: 0.05}
}

const (
	kindReal    byte = 1
	kindSummary byte = 2
)

// Structure is the emergent structure of one principal.
type Structure struct {
	cfg StructConfig
	emb Embedder
	seg *Segmenter
	G   *affinity.Lazy

	// vocabulary
	voc *vocabulary // the words (compact: struct vocab.go)
	cnt []uint32    // occurrences of the word in the stream
	df  []int32     // units containing the word

	// the stream: the open unit's words and the counters
	nToks int
	buf   []uint32 // the words of [open, nToks)
	open  int      // start of the open unit
	bnds  []int
	wv    []float32
	blks  []blkSpan // the fed blocks that reach into [open, nToks)

	// units: [0, sealed) are on disk, [sealed, nUnits) in tail
	nUnits   int
	sealed   int
	tail     []*models.Unit
	trare    map[uint32][]int32 // rare postings of the tail units: word -> unit ids
	tblk     map[uint64][]int32 // block key -> tail units
	sumUnits []int32            // ids of all summary units (they are few)
	deadU    map[int32]struct{} // purged units (revert): never candidates, never hits
	disk     *unitDisk          // the sealed state; nil = RAM only
	tailSum  [][]float32        // per routing page of the tail (tailPageUnits units): the sum of the unit centroids

	comm *commCache // derived communities (overview.go)
}

// blkSpan is a fed block: its key and the word range it occupies in the stream.
type blkSpan struct {
	key        uint64
	start, end int
}

// NewStructure creates an empty structure.
func NewStructure(emb Embedder, cfg StructConfig) *Structure {
	m := &Structure{cfg: cfg, emb: emb, seg: NewSegmenter(emb.Dim(), cfg.Seg), voc: newVocabulary(), wv: make([]float32, emb.Dim()),
		trare: map[uint32][]int32{}, tblk: map[uint64][]int32{}, deadU: map[int32]struct{}{}}
	m.G = affinity.NewLazy(cfg.Aff.MaxDeg, cfg.Aff.HandWeights(), nil, cfg.RowCache)
	m.G.KeepZero = true
	m.seg.Uni = func(tok uint32) uint32 {
		if int(tok) < len(m.cnt) {
			return m.cnt[tok]
		}
		return 0
	}
	return m
}

func (m *Structure) id(tok string) uint32 {
	i, added := m.voc.intern(tok)
	if !added {
		return i
	}
	m.cnt = append(m.cnt, 0)
	m.df = append(m.df, 0)
	return i
}

// idfStream is the arrival-time token weight (down-weights frequent tokens).
func (m *Structure) idfStream(id uint32) float32 {
	t := float64(m.nToks) + 2
	w := math.Log(t/(float64(m.cnt[id])+1)) / math.Log(t)
	if w < 0.05 {
		w = 0.05
	}
	return float32(w)
}

// Append feeds text into the endless stream.
func (m *Structure) Append(text string) {
	for _, t := range Tokenize(text) {
		m.AppendToken(t)
	}
}

// AppendToken feeds one token.
func (m *Structure) AppendToken(tok string) { m.AppendTokenID(tok) }

// AppendTokenID feeds one token and returns its word id.
func (m *Structure) AppendTokenID(tok string) uint32 {
	id := m.id(tok)
	w := m.idfStream(id)
	e := m.emb.Token(tok)
	for i := range m.wv {
		m.wv[i] = w * e[i]
	}
	bnds := m.seg.Push(id, m.wv, tok == "\n") // (the segmenter reads the count of the word BEFORE this occurrence)
	m.cnt[id]++
	m.buf = append(m.buf, id)
	m.nToks++
	for _, b := range bnds {
		m.bnds = append(m.bnds, b)
		m.settle()
	}
	return id
}

// Flush closes the open unit (end of stream / idle).
func (m *Structure) Flush() {
	m.settle()
	n := m.nToks
	if n-m.open >= 4 {
		m.finalize(m.open, n)
	}
}

// settle finalises units whose end boundary is known, applying the local modularity-like refinement of the boundary.
func (m *Structure) settle() {
	for len(m.bnds) > 0 {
		b := m.bnds[0]
		m.bnds = m.bnds[1:]
		b = m.refine(m.open, b)
		if b-m.open >= 4 {
			m.finalize(m.open, b)
		}
	}
}

// refine moves boundary b within +-RefineR to maximise the 2-means gain |S_L|^2/|L| + |S_R|^2/|R| of the two adjacent segments (equal to the
// intra-segment similarity mass: a local modularity optimum).
func (m *Structure) refine(prev, b int) int {
	R := m.cfg.Seg.RefineR
	if R == 0 {
		return b
	}
	r := m.seg.Ring()
	W := m.cfg.Seg.Window
	d := r.D
	left := make([]float32, d)
	right := make([]float32, d)
	best, bg := b, float32(-1)
	for x := b - R; x <= b+R; x++ {
		if x < prev+m.cfg.Seg.MinUnit/2 || x+W > r.N || !r.Has(prev) || !r.Has(x+W-1) {
			continue
		}
		r.Sum(prev, x, left)
		r.Sum(x, x+W, right)
		g := vec.DotSeq(left, left)/float32(x-prev) + vec.DotSeq(right, right)/float32(W)
		if g > bg {
			best, bg = x, g
		}
	}
	return best
}

// finalize closes the unit [s, e) (s is the start of the open unit): centroid, source blocks, then the links.
func (m *Structure) finalize(s, e int) *models.Unit {
	words := append([]uint32(nil), m.buf[:e-m.open]...)
	u := &models.Unit{ID: intconv.To[int32](m.nUnits), Start: s, End: e, Words: words}
	d := m.emb.Dim()
	sum := make([]float32, d)
	for _, id := range words {
		vec.Axpy(m.idfStream(id), m.emb.Token(m.voc.word(id)), sum)
	}
	if nr := vec.Norm(sum); nr > 0 {
		for i := range sum {
			sum[i] /= nr
		}
	}
	u.Cent = sum
	for _, b := range m.blks {
		if b.start < e && b.end > s {
			u.Blocks = append(u.Blocks, b.key)
			u.BlockOff = append(u.BlockOff, intconv.To[int32](max(0, b.start-s)))
		}
	}
	// the open unit moves on
	m.buf = append(m.buf[:0], m.buf[e-m.open:]...)
	m.open = e
	k := 0
	for _, b := range m.blks {
		if b.end > e {
			m.blks[k] = b
			k++
		}
	}
	m.blks = m.blks[:k]
	m.install(u)
	m.linkUnit(u)
	return u
}

// install adds a final unit to the tail and the tail indexes (no links, no counters other than the block map).
func (m *Structure) install(u *models.Unit) {
	p := len(m.tail) / tailPageUnits
	if p == len(m.tailSum) {
		m.tailSum = append(m.tailSum, make([]float32, len(u.Cent)))
	}
	vec.Axpy(1, u.Cent, m.tailSum[p])
	m.tail = append(m.tail, u)
	m.nUnits++
	for _, k := range u.Blocks {
		m.tblk[k] = append(m.tblk[k], u.ID)
	}
}

func (m *Structure) isWord(id uint32) bool {
	w := m.voc.word(id)
	if len(w) <= 2 {
		return false
	}
	c := w[0]
	return (c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z')
}

// candidate is a unit with its similarity to a vector.
type candidate struct {
	id int32
	s  float32
}

// better orders candidates: higher score first, lower id first on ties (deterministic).
func (a candidate) better(b candidate) bool { return a.s > b.s || a.s == b.s && a.id < b.id }

// topN keeps the n best candidates.
type topN struct {
	n  int
	xs []candidate
}

func (t *topN) offer(c candidate) {
	if len(t.xs) == t.n && !c.better(t.xs[len(t.xs)-1]) {
		return
	}
	i := sort.Search(len(t.xs), func(i int) bool { return c.better(t.xs[i]) })
	if len(t.xs) < t.n {
		t.xs = append(t.xs, candidate{})
	}
	copy(t.xs[i+1:], t.xs[i:len(t.xs)-1])
	t.xs[i] = c
}

// tailPageUnits is the number of consecutive tail units that form one routing page: the resident counterpart of a sealed unit page, with the sum of the
// centroids as its head.
const tailPageUnits = 128

// eachCentroid calls f for the centroid of every candidate unit for the vector v. The units are grouped in pages (tail: tailPageUnits consecutive units, sealed:
// the unit pages of the runs). Up to scanAll pages every unit is a candidate; beyond, the `pages` pages whose head centroid is most similar to v are scanned,
// plus the newest page. f must not keep cent.
func (m *Structure) eachCentroid(v []float32, pages, scanAll int, f func(id int32, kind byte, cent []float32)) {
	nDisk := 0
	if m.disk != nil {
		nDisk = m.disk.pages()
	}
	visit := func(id int32, kind byte, cent []float32) {
		if _, dead := m.deadU[id]; !dead {
			f(id, kind, cent)
		}
	}
	scanTail := func(from, to int) {
		for _, u := range m.tail[from:to] {
			k := kindReal
			if u.Start < 0 {
				k = kindSummary
			}
			visit(u.ID, k, u.Cent)
		}
	}
	if nDisk+len(m.tailSum) <= scanAll {
		scanTail(0, len(m.tail))
		if m.disk != nil {
			m.disk.eachCent(nil, visit)
		}
		return
	}
	type cand struct {
		tail bool
		page int
		ref  pageRef
		s    float32
	}
	var all []cand
	for p, sum := range m.tailSum {
		s := float32(-2)
		if nr := vec.Norm(sum); nr > 0 {
			s = vec.DotSeq(v, sum) / nr
		}
		all = append(all, cand{tail: true, page: p, s: s})
	}
	if m.disk != nil {
		for _, ps := range m.disk.pageScores(v) {
			all = append(all, cand{ref: ps.ref, s: ps.s})
		}
	}
	sort.SliceStable(all, func(i, j int) bool { return all[i].s > all[j].s })
	selTail := map[int]bool{}
	selDisk := map[pageRef]struct{}{}
	for i := 0; i < len(all) && i < pages; i++ {
		if all[i].tail {
			selTail[all[i].page] = true
		} else {
			selDisk[all[i].ref] = struct{}{}
		}
	}
	if n := len(m.tailSum); n > 0 {
		selTail[n-1] = true
	} else if m.disk != nil {
		if last, ok := m.disk.lastPage(); ok {
			selDisk[last] = struct{}{}
		}
	}
	for p := range m.tailSum {
		if selTail[p] {
			scanTail(p*tailPageUnits, min(len(m.tail), (p+1)*tailPageUnits))
		}
	}
	if m.disk != nil && len(selDisk) > 0 {
		m.disk.eachCent(selDisk, visit)
	}
}

// linkUnit creates the learned edges of a new unit. Cost: O(candidate units * D) + O(rare words * PostCap).
func (m *Structure) linkUnit(u *models.Unit) {
	n := intconv.To[int32](m.nUnits)
	a := m.cfg.Aff
	// (1) sequence adjacency
	if u.ID > 0 {
		m.G.Add(u.ID-1, u.ID, chSeq, 1)
	}
	// (2) similarity kNN over the candidate units (real units only)
	best := topN{n: a.KNN}
	if a.KNN > 0 {
		m.eachCentroid(u.Cent, m.cfg.LinkPages, m.cfg.LinkPages, func(id int32, kind byte, cent []float32) {
			if id == u.ID || kind != kindReal {
				return
			}
			if s := vec.DotSeq(u.Cent, cent); s >= a.MinSim {
				best.offer(candidate{id, s})
			}
		})
	}
	for _, c := range best.xs {
		m.G.Add(u.ID, c.id, chSim, c.s)
	}
	// (4) co-reference by shared rare words (statistical, no parsing)
	seen := map[uint32]struct{}{}
	for _, id := range u.Words {
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		m.df[id]++
		if !m.isWord(id) {
			continue
		}
		if int(m.df[id]) <= a.RareDF {
			u.Rare = append(u.Rare, id)
			idf := float32(math.Log(float64(n+1) / float64(m.df[id])))
			var p []int32
			if m.df[id] > 1 { // (df == 1: this unit is the first that holds the word)
				p = m.rareUnits(id)
			}
			if len(p) > a.PostCap {
				p = p[len(p)-a.PostCap:]
			}
			for _, o := range p {
				m.G.Add(u.ID, o, chRef, idf/float32(math.Log(float64(n+2))))
			}
			m.trare[id] = append(m.trare[id], u.ID)
		}
	}
}

// rareUnits returns the units whose Rare list holds the word, ascending (sealed ones first).
func (m *Structure) rareUnits(id uint32) []int32 {
	var out []int32
	if m.disk != nil {
		out = m.disk.rareUnits(id)
	}
	return append(out, m.trare[id]...)
}

// blockUnits returns the units that hold words of the block, ascending.
func (m *Structure) blockUnits(key uint64) []int32 {
	var out []int32
	if m.disk != nil {
		out = m.disk.blockUnits(key)
	}
	return append(out, m.tblk[key]...)
}

// hasBlock reports whether the block was fed already (in the open window, in a tail unit or in a sealed one).
func (m *Structure) hasBlock(key uint64) bool {
	for _, b := range m.blks {
		if b.key == key {
			return true
		}
	}
	if _, ok := m.tblk[key]; ok {
		return true
	}
	return m.disk != nil && m.disk.hasBlock(key)
}

// ---- units ----

// NumUnits is the number of units (sealed, tail and summaries).
func (m *Structure) NumUnits() int { return m.nUnits }

// Unit returns the unit (a copy for a sealed unit); ok is false for a purged or unknown unit.
func (m *Structure) Unit(id int32) (*models.Unit, bool) {
	if id < 0 || int(id) >= m.nUnits {
		return nil, false
	}
	if _, dead := m.deadU[id]; dead {
		return nil, false
	}
	if int(id) >= m.sealed {
		return m.tail[int(id)-m.sealed], true
	}
	if m.disk == nil {
		return nil, false
	}
	u, err := m.disk.unit(id)
	return u, err == nil
}

// EachUnit visits all live units in id order until f returns false.
func (m *Structure) EachUnit(f func(u *models.Unit) bool) {
	if m.disk != nil && m.sealed > 0 {
		cont := true
		_ = m.disk.eachUnit(func(u *models.Unit) bool {
			if _, dead := m.deadU[u.ID]; dead {
				return true
			}
			cont = f(u)
			return cont
		})
		if !cont {
			return
		}
	}
	for _, u := range m.tail {
		if _, dead := m.deadU[u.ID]; dead {
			continue
		}
		if !f(u) {
			return
		}
	}
}

// UnitText detokenises a unit (summaries return their text).
func (m *Structure) UnitText(id int32) string {
	u, ok := m.Unit(id)
	if !ok {
		return ""
	}
	return m.textOf(u)
}

func (m *Structure) textOf(u *models.Unit) string {
	if u.Start < 0 {
		return u.Text
	}
	var sb strings.Builder
	for i, id := range u.Words {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(m.voc.word(id))
	}
	return sb.String()
}

// Neighbors returns the adjacency of u with the affinity A as weight.
func (m *Structure) Neighbors(u int32) []graph.Edge {
	r := m.G.Row(u)
	out := make([]graph.Edge, r.Len())
	w := m.G.Weights()
	for i, t := range r.To {
		out[i] = graph.Edge{To: t, W: w.Score(r.Channels(i))}
	}
	return out
}

// Intern returns the id of a token string (adding it to the vocabulary).
func (m *Structure) Intern(tok string) uint32 { return m.id(tok) }

// Word returns the string of a word id.
func (m *Structure) Word(id uint32) string { return m.voc.word(id) }

// Lookup returns the id of a token string without adding it.
func (m *Structure) Lookup(tok string) (uint32, bool) { i, ok := m.voc.lookup(tok); return i, ok }

// DF is the number of units containing the word.
func (m *Structure) DF(id uint32) int { return int(m.df[id]) }

// Tokens is the length of the stream in words.
func (m *Structure) Tokens() int { return m.nToks }

// ---- retrieval ----

// QueryVec embeds query text with unit-level idf weights.
func (m *Structure) QueryVec(q string) ([]float32, []uint32) {
	d := m.emb.Dim()
	v := make([]float32, d)
	var ids []uint32
	N := float64(m.nUnits) + 1
	for _, t := range Tokenize(q) {
		id, ok := m.voc.lookup(t)
		if !ok {
			continue
		}
		ids = append(ids, id)
		w := float32(math.Log(N / (float64(m.df[id]) + 1)))
		if w < 0.05 {
			w = 0.05
		}
		vec.Axpy(w, m.emb.Token(t), v)
	}
	if nr := vec.Norm(v); nr > 0 {
		for i := range v {
			v[i] /= nr
		}
	}
	return v, ids
}

// Seeds computes the normalised seed activations of a query: the o.Seeds units whose centroid is closest to the query vector (all units, or the best
// sealed pages beyond ScanAll) and, with o.Lex, the units that hold the question's rare words.
func (m *Structure) Seeds(q string, o models.SeedOpts) map[int32]float32 {
	qv, ids := m.QueryVec(q)
	top := topN{n: o.Seeds}
	m.eachCentroid(qv, m.cfg.QueryPages, m.cfg.ScanAll, func(id int32, kind byte, cent []float32) { top.offer(candidate{id, vec.DotSeq(qv, cent)}) })
	seeds := map[int32]float32{}
	for _, c := range top.xs {
		seeds[c.id] = float32(math.Exp(float64(c.s-top.xs[0].s) / float64(o.SeedTemp)))
	}
	if o.Lex {
		N := float64(m.nUnits) + 1
		lex := map[int32]float32{}
		for _, id := range ids {
			if m.df[id] == 0 || int(m.df[id]) > m.cfg.Aff.RareDF*3 || !m.isWord(id) {
				continue
			}
			idf := float32(math.Log(N / float64(m.df[id])))
			for _, u := range m.rareUnits(id) {
				if _, dead := m.deadU[u]; !dead {
					lex[u] += idf
				}
			}
		}
		var best float32
		l := topN{n: o.Seeds}
		for k, v := range lex {
			if v > best {
				best = v
			}
			l.offer(candidate{k, v})
		}
		for _, c := range l.xs {
			if w := c.s / best; w > seeds[c.id] {
				seeds[c.id] = w
			}
		}
	}
	normalize(seeds)
	return seeds
}

// normalize scales the activations to sum 1. The sum runs over the units in id order: a float32 sum over a map in its random iteration order would make
// the scores (and, on ties, the ranking) differ from run to run.
func normalize(seeds map[int32]float32) {
	ids := make([]int32, 0, len(seeds))
	for k := range seeds {
		ids = append(ids, k)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	var n0 float32
	for _, k := range ids {
		n0 += seeds[k]
	}
	for _, k := range ids {
		seeds[k] /= n0
	}
}

// Retrieve returns up to Budget units: similarity (+lexical) seeds, expanded by spreading activation over the learned graph.
func (m *Structure) Retrieve(q string, o models.SeedOpts) []models.UnitHit {
	seeds := m.Seeds(q, o)
	act := seeds
	if o.Steps > 0 {
		if o.Spread != nil {
			act = o.Spread(seeds)
		} else {
			act = m.G.Spread(seeds, o.Steps, o.Decay, o.Keep)
		}
	}
	return m.hits(seeds, act, o.Budget)
}

func (m *Structure) hits(seeds, act map[int32]float32, budget int) []models.UnitHit {
	hits := make([]models.UnitHit, 0, len(act))
	for k, v := range act {
		if _, dead := m.deadU[k]; dead {
			continue
		}
		_, isSeed := seeds[k]
		hits = append(hits, models.UnitHit{ID: k, Score: v, Seed: isSeed})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].ID < hits[j].ID
	})
	if len(hits) > budget {
		hits = hits[:budget]
	}
	return hits
}

// trim gives back the slack the loading appends left in the vocabulary arrays.
func (m *Structure) trim() {
	m.voc.trim()
	m.cnt = append(make([]uint32, 0, len(m.cnt)), m.cnt...)
	m.df = append(make([]int32, 0, len(m.df)), m.df...)
}
