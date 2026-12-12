package store

import (
	"math"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// blockIndex lets the emergent structure serve a block store. The blocks of a scope (fixed-size pieces of the stream, in the order they
// were stored) are fed to the Structure as text; the Structure cuts its own content-driven units out of that stream and builds its learned
// untyped edges, and a query returns the blocks the units belong to that the retrieval (similarity + lexical seeds, spreading activation)
// activated. Nothing in here knows what the text is: code, prose, a diary and a chat are the same stream.
type blockIndex struct {
	M       *Structure
	nBlock  int    // blocks fed so far
	lastKey uint64 // highest block key fed
	dirty   bool
	gen     int // bumped by every edit of the graph that does not come from ingest (invalidates the communities)

	onFeed func(key uint64, words []uint32) // records a fed block for the persisted delta (struct.go)
	alive  func(key uint64) bool            // false for a block a tombstone removed: its units may still be in the structure, its hits are dropped

	settleCalls, flushes int // how often settle ran / actually closed a unit (TestSnapshotSettlesOnce checks that a read never settles)
	Retr                 models.SeedOpts
	// LexBoost is the weight of rare-word seeds relative to the best similarity seed (default 3).
	LexBoost float32
}

// newBlockIndex wraps a Structure.
func newBlockIndex(m *Structure) *blockIndex {
	o := DefaultRetrieve()
	o.Seeds, o.Budget, o.Steps = 6, 24, 2
	return &blockIndex{M: m, Retr: o, LexBoost: 3}
}

// add feeds the text of one block. Blocks must be added in stream order; a key that is already present is ignored.
func (b *blockIndex) add(key uint64, text string) {
	m := b.M
	if key <= b.lastKey && m.hasBlock(key) { // (blocks arrive in key order: a key above the highest fed one is new, no lookup)
		return
	}
	// the block is registered open-ended first: the units that close while its words are fed already belong to it
	m.blks = append(m.blks, blkSpan{key, m.nToks, math.MaxInt})
	at := len(m.blks) - 1
	var words []uint32
	for _, t := range Tokenize(text) {
		words = append(words, m.AppendTokenID(t))
	}
	words = append(words, m.AppendTokenID("\n"))
	// finalize compacts m.blks: find the span again
	for i := len(m.blks) - 1; i >= 0; i-- {
		if m.blks[i].key == key && m.blks[i].end == math.MaxInt {
			m.blks[i].end = m.nToks
			at = i
			break
		}
	}
	if m.blks[at].end <= m.open { // all its words went into closed units already
		m.blks = append(m.blks[:at], m.blks[at+1:]...)
	}
	b.nBlock++
	b.lastKey = max(b.lastKey, key)
	b.dirty = true
	if b.onFeed != nil {
		b.onFeed(key, words)
	}
}

// length is the number of blocks fed.
func (b *blockIndex) length() int { return b.nBlock }

// settle closes the open unit so everything fed so far can be retrieved. Since W2.6 it is called from ONE place only: the acquisition of a
// Snapshot (Memory.Snapshot with SnapOpts{Settle: true}); none of the read methods below settles any more.
func (b *blockIndex) settle() {
	b.settleCalls++
	if b.dirty {
		b.flushes++
		b.M.Flush()
		b.dirty = false
	}
}

// query returns up to k blocks for the query text, best first. Summary units spread their activation to the blocks of their members.
func (b *blockIndex) query(q string, k int) []models.BlockHit {
	hits := b.retrieve(q)
	score := map[uint64]float32{}
	seed := map[uint64]bool{}
	add := func(key uint64, s float32, isSeed bool) {
		if b.alive != nil && !b.alive(key) {
			return
		}
		if s > score[key] {
			score[key] = s
		}
		if isSeed {
			seed[key] = true
		}
	}
	m := b.M
	w := m.G.Weights()
	for _, h := range hits {
		u, ok := m.Unit(h.ID)
		if !ok {
			continue
		}
		if u.Start >= 0 {
			for _, key := range u.Blocks {
				add(key, h.Score, h.Seed)
			}
			continue
		}
		r := m.G.Row(h.ID) // a summary: its members
		for i, to := range r.To {
			if mu, ok := m.Unit(to); ok && mu.Start >= 0 {
				e := w.Score(r.Channels(i))
				for _, key := range mu.Blocks {
					add(key, h.Score*e, false)
				}
			}
		}
	}
	out := make([]models.BlockHit, 0, len(score))
	for key, s := range score {
		out = append(out, models.BlockHit{Key: key, Score: s, Seed: seed[key]})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Key < out[j].Key
	})
	if len(out) > k {
		out = out[:k]
	}
	return out
}

// units returns the unit ids of the blocks of the given keys (for feedback).
func (b *blockIndex) units(keys []uint64) []int32 {
	var out []int32
	seen := map[int32]bool{}
	for _, k := range keys {
		for _, u := range b.M.blockUnits(k) {
			if _, dead := b.M.deadU[u]; !seen[u] && !dead {
				seen[u] = true
				out = append(out, u)
			}
		}
	}
	return out
}

// seedsBoosted is Structure.Seeds plus extra weight on the units that contain the question's rarest words: a word that occurs in only a
// few units is the strongest evidence a stream gives (names, identifiers, numbers) and must not tie with the best fuzzy similarity seed.
func (b *blockIndex) seedsBoosted(q string, o models.SeedOpts) map[int32]float32 {
	m := b.M
	seeds := m.Seeds(q, o)
	_, ids := m.QueryVec(q)
	N := float64(m.nUnits) + 1
	lex := map[int32]float32{}
	var best float32
	qids := append([]uint32(nil), ids...)
	for _, w := range Tokenize(q) {
		if id, ok := m.voc.lookup(w); ok && int(m.df[id]) <= m.cfg.Aff.RareDF {
			continue // the word itself is rare evidence already
		}
		qids = append(qids, b.fuzzy(w)...)
	}
	for _, id := range qids {
		df := m.df[id]
		if df == 0 || int(df) > m.cfg.Aff.RareDF || !m.isWord(id) {
			continue
		}
		idf := float32(math.Log(N / float64(df)))
		for _, u := range m.rareUnits(id) {
			if _, dead := m.deadU[u]; dead {
				continue
			}
			lex[u] += idf
			if lex[u] > best {
				best = lex[u]
			}
		}
	}
	if best == 0 {
		return seeds
	}
	for u, v := range lex {
		seeds[u] += b.LexBoost * v / best
	}
	normalize(seeds)
	return seeds
}

func (b *blockIndex) retrieve(q string) []models.UnitHit { return b.retrieveN(q, b.Retr.Budget) }

func (b *blockIndex) retrieveN(q string, budget int) []models.UnitHit {
	o := b.Retr
	seeds := b.seedsBoosted(q, o)
	act := seeds
	if o.Steps > 0 {
		act = b.M.G.Spread(seeds, o.Steps, o.Decay, o.Keep)
	}
	return b.M.hits(seeds, act, budget)
}

// grounded reports whether the answer uses a rare word of the block (a word that occurs in only a few units): the cheap,
// model-free test of "the answer was grounded in this block" that gates the feedback learning. The words of the block are the parts
// of its units that come from it (Unit.BlockOff).
func (b *blockIndex) grounded(key uint64, answer string) bool {
	m := b.M
	words := map[string]bool{}
	for _, t := range Tokenize(answer) {
		words[t] = true
	}
	check := func(ids []uint32) bool {
		for _, id := range ids {
			if m.isWord(id) && len(m.voc.word(id)) >= 5 && m.df[id] > 0 && int(m.df[id]) <= m.cfg.Aff.RareDF && words[m.voc.word(id)] {
				return true
			}
		}
		return false
	}
	for _, uid := range m.blockUnits(key) {
		u, ok := m.Unit(uid)
		if !ok {
			continue
		}
		for i, k := range u.Blocks {
			if k != key {
				continue
			}
			from, to := int(u.BlockOff[i]), len(u.Words)
			if i+1 < len(u.Blocks) {
				to = int(u.BlockOff[i+1])
			}
			if check(u.Words[from:to]) {
				return true
			}
		}
	}
	// the block's words in the open unit (not closed yet)
	for _, sp := range m.blks {
		if sp.key == key {
			lo, hi := max(sp.start, m.open), min(sp.end, m.nToks)
			if lo < hi && check(m.buf[lo-m.open:hi-m.open]) {
				return true
			}
		}
	}
	return false
}

// fuzzy returns the rare words of the stream that are one edit away from the query word (lend/lent, colour/color): a cheap morphological
// bridge for the lexical seeds, so a question phrased with another form of the word still reaches the unit that holds the fact.
func (b *blockIndex) fuzzy(w string) []uint32 {
	if len(w) < 4 {
		return nil
	}
	var out []uint32
	m := b.M
	for i := 0; i < m.voc.n(); i++ {
		id, cand := i, m.voc.word(uint32(i))
		if cand == "" || cand == w || cand[0] != w[0] {
			continue
		}
		stem := len(cand) != len(w) && min(len(cand), len(w)) >= 4 && morphVariant(w, cand)
		if len(cand) != len(w) && !stem {
			continue
		}
		if df := m.df[id]; df == 0 || int(df) > m.cfg.Aff.RareDF || !m.isWord(uint32(id)) {
			continue
		}
		if stem || editLE1(w, cand) {
			out = append(out, uint32(id))
		}
	}
	return out
}

func editLE1(a, b string) bool {
	if len(a) > len(b) {
		a, b = b, a
	}
	if len(b)-len(a) > 1 {
		return false
	}
	i := 0
	for i < len(a) && a[i] == b[i] {
		i++
	}
	if i == len(a) {
		return true
	}
	if len(a) == len(b) {
		return a[i+1:] == b[i+1:]
	}
	return false // insertions are too noisy (plurals of common words)
}

var morphSuffix = []string{"s", "es", "ed", "d", "ing", "er", "ers", "ion", "ions", "ly", "ment", "al"}

// morphVariant: one word is the other plus a common English suffix (book/booked, order/orders), all lowercase letters.
func morphVariant(a, b string) bool {
	if len(a) > len(b) {
		a, b = b, a
	}
	if !strings.HasPrefix(b, a) {
		return false
	}
	rest := b[len(a):]
	for i := 0; i < len(b); i++ {
		if b[i] < 'a' || b[i] > 'z' {
			return false
		}
	}
	for _, s := range morphSuffix {
		if rest == s {
			return true
		}
	}
	return false
}
