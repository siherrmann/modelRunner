package p2b

import (
	"math"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b/layer"
)

// SrcHead is the head of one source (file) in the resident provenance table: monoid states from gpuer/core/agg plus the 400-byte head card. States are
// DECODED from their byte codec, so counter saturation and truncation are what a reader would see.
type SrcHead struct {
	ID, Dir, Name, Ext string
	Tokens             int64
	Card               string    // first 400 bytes (title search)
	Terms              agg.Heavy // TopK: heaviest terms (key = hash32 of the term, count = tf)
	Bloom              agg.Bits  // term membership
	Refs               agg.Heavy // TopK: heaviest path-like references (key = hash64 of the suffix form)
	BloomK             int
}

// OverviewCfg sets the sizes of the source heads.
type OverviewCfg struct {
	KTerms, KRefs int     // TopK capacity per source (terms, references)
	KDir          int     // TopK capacity of a directory head (references per class)
	BloomP        float64 // Bloom false-positive target per source
	IdfSelect     bool    // keep the terms with the largest tf*idf (document frequency over the sources, known at seal time) instead of the largest tf
}

// ExactCfg is the configuration that keeps everything (parity with the prototype).
var ExactCfg = OverviewCfg{KTerms: 1 << 20, KRefs: 1 << 20, KDir: 1 << 22, BloomP: 1e-9}

func (c OverviewCfg) termAgg() agg.TopK { return agg.TopK{K: c.KTerms, KeyBytes: 4, CountBytes: 2} }
func (c OverviewCfg) refAgg() agg.TopK  { return agg.TopK{K: c.KRefs, KeyBytes: 8, CountBytes: 2} }
func (c OverviewCfg) dirAgg() agg.TopK  { return agg.TopK{K: c.KDir, KeyBytes: 8, CountBytes: 4} }

func isRefRune(c byte) bool {
	return c == '/' || c == '.' || c == '_' || c == '-' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// Extract reads the aggregates of one source text exactly as the structure prototype does (words of length >= 3 inside identifier runs, path-like
// runs with their suffix forms of 2..5 segments); no parser, no model.
func Extract(text string) (tf map[string]int32, refs map[string]int32, tokens int) {
	tf, refs = map[string]int32{}, map[string]int32{}
	i := 0
	for i < len(text) {
		c := text[i]
		if isRefRune(c) && c != '.' && c != '-' && c != '/' {
			j := i
			for j < len(text) && isRefRune(text[j]) {
				j++
			}
			run := strings.Trim(text[i:j], "./-")
			if strings.Contains(run, "/") {
				segs := strings.Split(run, "/")
				for k := 2; k <= min(len(segs), 5); k++ {
					refs[strings.Join(segs[len(segs)-k:], "/")]++
				}
			}
			w := 0
			for w < len(run) {
				if run[w] == '_' || run[w] >= '0' && run[w] <= '9' || run[w] >= 'a' && run[w] <= 'z' || run[w] >= 'A' && run[w] <= 'Z' {
					e := w
					for e < len(run) && (run[e] == '_' || run[e] >= '0' && run[e] <= '9' || run[e] >= 'a' && run[e] <= 'z' || run[e] >= 'A' && run[e] <= 'Z') {
						e++
					}
					if e-w >= 3 {
						tf[run[w:e]]++
						tokens++
					}
					w = e
				} else {
					w++
				}
			}
			i = j
			continue
		}
		i++
	}
	return
}

func splitID(id string) (dir, name, ext string) {
	i := strings.LastIndexByte(id, '/')
	dir, name = "", id
	if i >= 0 {
		dir, name = id[:i], id[i+1:]
	}
	if j := strings.LastIndexByte(name, '.'); j > 0 {
		ext = name[j:]
	}
	return
}

// topFromCounts builds the exact top-k summary of a count map (what a filler sealing a source holds): entries by count desc, key asc; D is the
// largest dropped count, so Upper = Lower + D bounds every dropped key.
func topFromCounts(counts map[uint64]uint64, k int) agg.Heavy {
	es := make([]agg.Entry, 0, len(counts))
	for key, n := range counts {
		es = append(es, agg.Entry{Key: key, Count: n})
	}
	sort.Slice(es, func(i, j int) bool {
		return es[i].Count > es[j].Count || (es[i].Count == es[j].Count && es[i].Key < es[j].Key)
	})
	h := agg.Heavy{}
	if len(es) > k {
		h.D = es[k].Count
		es = es[:k]
	}
	h.E = es
	return h
}

// codecLimit: TopK with more counters than this is the "exact" reference configuration and bypasses the byte codec (a fixed-width codec with a
// million slots per source would be absurd); every other configuration is read back from its encoded bytes.
const codecLimit = 4096

// through writes a summary with its byte codec and reads it back (counts saturate at the codec width, exactly what a reader of the stored head sees).
func through(a agg.TopK, h agg.Heavy, countBytes int) agg.Heavy {
	if a.K > codecLimit {
		return h
	}
	limit := uint64(1)<<(8*uint(countBytes)) - 1
	c := agg.Heavy{D: min(h.D, limit)}
	for _, e := range h.E {
		c.E = append(c.E, agg.Entry{Key: e.Key, Count: min(e.Count, limit)})
	}
	sort.Slice(c.E, func(i, j int) bool {
		return c.E[i].Count > c.E[j].Count || (c.E[i].Count == c.E[j].Count && c.E[i].Key < c.E[j].Key)
	})
	d, _, err := a.Get(a.Put(nil, c))
	if err != nil {
		panic(err)
	}
	return d
}

// NewSrcHead folds one source text into its head.
func (c OverviewCfg) NewSrcHead(id, text string, df map[uint64]int, nsrc int) *SrcHead {
	tf, refs, tokens := Extract(text)
	dir, name, ext := splitID(id)
	s := &SrcHead{ID: id, Dir: dir, Name: name, Ext: ext, Tokens: int64(tokens), Card: text[:min(len(text), 400)]}
	tc := make(map[uint64]uint64, len(tf))
	for w, n := range tf {
		tc[uint64(intconv.Wrap[uint32](hashStr(w)))] += intconv.Wrap[uint64](n)
	}
	if c.IdfSelect {
		s.Terms = through(c.termAgg(), topByIdf(tc, c.KTerms, df, nsrc), 2)
	} else {
		s.Terms = through(c.termAgg(), topFromCounts(tc, c.KTerms), 2)
	}
	rc := make(map[uint64]uint64, len(refs))
	for r, n := range refs {
		rc[hashStr(r)] += intconv.Wrap[uint64](n)
	}
	s.Refs = through(c.refAgg(), topFromCounts(rc, c.KRefs), 2)
	bl := agg.NewBloom(max(len(tf), 1), c.BloomP)
	s.BloomK = bl.K
	s.Bloom = bl.Identity()
	for w := range tf {
		bl.Add(s.Bloom, hashStr(w))
	}
	d, _, err := bl.Get(bl.Put(nil, s.Bloom))
	if err != nil {
		panic(err)
	}
	s.Bloom = d
	return s
}

// bucket of a source for the direct-listing histogram: 0 go (non-test), 1 go test, 2 md, 3 txt, 4 other.
func bucket(name, ext string) int {
	switch ext {
	case ".go":
		if strings.HasSuffix(name, "_test.go") {
			return 1
		}
		return 0
	case ".md":
		return 2
	case ".txt":
		return 3
	}
	return 4
}

// dominantClass maps a bucket to the class that "speaks for" a directory in the reference aggregate (go tests count with go).
func class(b int) int {
	if b <= 1 {
		return 0
	}
	return b
}

// Heads is the resident provenance table: source heads and directory heads (Count, Histogram, TopK references per class), all merged from the
// source heads, plus the head cards for title search.
type Heads struct {
	Cfg   OverviewCfg
	Src   []*SrcHead
	byID  map[string]int
	Dirs  map[string]*DirHead
	keys  map[uint64][]string // hash64 of a directory suffix key -> directories
	kstr  map[uint64]string
	bytes int
}

// DirHead is the head of a provenance-tree node.
type DirHead struct {
	Path     string
	Children []string
	Direct   agg.Counts // sources directly in the directory by bucket
	Sub      agg.Counts // sources in the subtree by bucket
	NSub     uint64
	Tokens   int64
	Refs     map[int]agg.Heavy // class -> merged references TopK of the subtree sources of that class
}

var histAgg = agg.Histogram{Buckets: 5, Bytes: 4}

// BuildHeads makes the provenance table from (id, text) pairs.
func BuildOverview(cfg OverviewCfg, ids []string, texts map[string]string) *Heads {
	h := &Heads{Cfg: cfg, byID: map[string]int{}, Dirs: map[string]*DirHead{}, keys: map[uint64][]string{}, kstr: map[uint64]string{}}
	df := map[uint64]int{}
	if cfg.IdfSelect {
		for _, id := range ids {
			tf, _, _ := Extract(texts[id])
			for w := range tf {
				df[uint64(intconv.Wrap[uint32](hashStr(w)))]++
			}
		}
	}
	for _, id := range ids {
		s := cfg.NewSrcHead(id, texts[id], df, len(ids))
		h.byID[id] = len(h.Src)
		h.Src = append(h.Src, s)
	}
	ta, ra, da := cfg.termAgg(), cfg.refAgg(), cfg.dirAgg()
	for _, s := range h.Src {
		if cfg.KTerms <= codecLimit {
			h.bytes += 8 + len(s.Card) + len(s.Bloom)*8 + ta.Width() + ra.Width()
		}
		d := h.dir(s.Dir)
		histAgg.Add(d.Direct, bucket(s.Name, s.Ext), 1)
		for p := s.Dir; ; {
			pd := h.dir(p)
			histAgg.Add(pd.Sub, bucket(s.Name, s.Ext), 1)
			pd.NSub++
			pd.Tokens += s.Tokens
			cl := class(bucket(s.Name, s.Ext))
			cur, ok := pd.Refs[cl]
			if !ok {
				cur = da.Identity()
			}
			da.Merge(&cur, s.Refs)
			cur = through(da, cur, 4)
			pd.Refs[cl] = cur
			if p == "" {
				break
			}
			if k := strings.LastIndexByte(p, '/'); k >= 0 {
				p = p[:k]
			} else {
				p = ""
			}
		}
	}
	for _, d := range h.Dirs {
		if cfg.KDir <= codecLimit {
			h.bytes += len(d.Refs)*da.Width() + 2*5*4
		}
	}
	return h
}

func (h *Heads) dir(p string) *DirHead {
	if d, ok := h.Dirs[p]; ok {
		return d
	}
	d := &DirHead{Path: p, Direct: histAgg.Identity(), Sub: histAgg.Identity(), Refs: map[int]agg.Heavy{}}
	h.Dirs[p] = d
	if p != "" || len(h.Dirs) > 1 {
		parent := ""
		if i := strings.LastIndexByte(p, '/'); i >= 0 {
			parent = p[:i]
		}
		if p != "" {
			pd := h.dir(parent)
			pd.Children = append(pd.Children, p)
			segs := strings.Split(p, "/")
			for k := 2; k <= len(segs); k++ {
				key := strings.Join(segs[len(segs)-k:], "/")
				hk := hashStr(key)
				h.keys[hk] = append(h.keys[hk], p)
				h.kstr[hk] = key
			}
		}
	}
	return d
}

// Bytes is the resident size of the table in the byte codecs (source heads + directory heads), cards included.
func (h *Heads) Bytes() int { return h.bytes }

// ---- queries (the same questions the prototype answers) ----

func (h *Heads) termCount(s *SrcHead, term string) (float64, bool) {
	k := uint64(intconv.Wrap[uint32](hashStr(term)))
	for _, e := range s.Terms.E {
		if e.Key == k {
			return float64(e.Count), true
		}
	}
	bl := agg.Bloom{Words: len(s.Bloom), K: s.BloomK}
	if bl.Has(s.Bloom, hashStr(term)) {
		return estBelow(s), true // present, count below the TopK horizon
	}
	return 0, false
}

// WhereDefined ranks the sources containing the term by (estimated) tf, shorter source first on ties.
func (h *Heads) WhereDefined(term string, k int) []layer.Cand {
	var out []layer.Cand
	for _, s := range h.Src {
		if c, ok := h.termCount(s, term); ok {
			out = append(out, layer.Cand{Source: s.ID, Dir: s.Dir, Score: c - float64(s.Tokens)*1e-7})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Score > out[j].Score })
	if len(out) > k {
		out = out[:k]
	}
	return out
}

// Mentions is every source that (by head) contains the term.
func (h *Heads) Mentions(term string) []layer.Cand { return h.WhereDefined(term, 1<<30) }

// OutRefs aggregates how often the dominant kind of source in dir p (subtree) names other directories.
func (h *Heads) OutRefs(p string) []layer.DirRef {
	d := h.Dirs[p]
	if d == nil {
		return nil
	}
	dom, domN := -1, uint64(0)
	cls := map[int]uint64{}
	for b, n := range d.Sub {
		cls[class(b)] += n
	}
	for c, n := range cls {
		if n > domN || (n == domN && c < dom) {
			dom, domN = c, n
		}
	}
	cur := d.Refs[dom]
	type r struct {
		ref string
		n   int
		dir string
	}
	var rs []r
	for _, e := range cur.E {
		ds, ok := h.keys[e.Key]
		if !ok || len(ds) != 1 {
			continue
		}
		rs = append(rs, r{h.kstr[e.Key], intconv.To[int](e.Count), ds[0]})
	}
	sort.Slice(rs, func(i, j int) bool {
		if len(rs[i].ref) != len(rs[j].ref) {
			return len(rs[i].ref) > len(rs[j].ref)
		}
		return rs[i].ref < rs[j].ref
	})
	cnt := map[string]int{}
	seen := map[string]bool{}
	for _, x := range rs {
		if x.dir == p || strings.HasPrefix(x.dir, p+"/") || strings.HasPrefix(p, x.dir+"/") {
			continue
		}
		dup := false
		for q := range seen {
			if strings.HasSuffix(q, "/"+x.ref) {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		seen[x.ref] = true
		cnt[x.dir] += x.n
	}
	var out []layer.DirRef
	for dd, n := range cnt {
		out = append(out, layer.DirRef{Dir: dd, Count: n})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Dir < out[j].Dir
	})
	return out
}

// GoFiles is the number of direct non-test .go sources of dir p (Histogram bucket 0 of the directory head).
func (h *Heads) GoFiles(p string) (int, bool) {
	d, ok := h.Dirs[p]
	if !ok {
		return 0, false
	}
	return intconv.Wrap[int](d.Direct[0]), true
}

// TitleSearch ranks sources by the idf-weighted overlap of the query words with their head card.
func (h *Heads) TitleSearch(q string, k int) []layer.Cand {
	qw := wordsOf(q)
	df := map[string]int{}
	heads := make([]map[string]bool, len(h.Src))
	for i, s := range h.Src {
		heads[i] = map[string]bool{}
		for _, w := range wordsOf(s.Card) {
			heads[i][w] = true
		}
		for w := range heads[i] {
			df[w]++
		}
	}
	var out []layer.Cand
	for i, s := range h.Src {
		var sc float64
		for _, w := range qw {
			if heads[i][w] {
				sc += math.Log(1 + float64(len(h.Src))/float64(df[w]))
			}
		}
		if sc > 0 {
			out = append(out, layer.Cand{Source: s.ID, Dir: s.Dir, Score: sc})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Score > out[j].Score })
	if len(out) > k {
		out = out[:k]
	}
	return out
}

func wordsOf(s string) []string {
	var out []string
	st := -1
	for i := 0; i <= len(s); i++ {
		w := i < len(s) && (s[i] == '_' || s[i] >= '0' && s[i] <= '9' || s[i] >= 'a' && s[i] <= 'z' || s[i] >= 'A' && s[i] <= 'Z')
		if w && st < 0 {
			st = i
		}
		if !w && st >= 0 {
			if i-st >= 3 {
				out = append(out, strings.ToLower(s[st:i]))
			}
			st = -1
		}
	}
	return out
}

// EstMode selects how a source whose Bloom filter contains the term but whose TopK does not is ranked (its count is only known to be <= D).
// 0: 0.5; 1: D/2; 2: D (the upper bound); 3: 0.5 with the tie-break reversed (see WhereDefined).
var EstMode = 0

func estBelow(s *SrcHead) float64 {
	switch EstMode {
	case 1:
		return math.Max(0.5, float64(s.Terms.D)/2)
	case 2:
		return math.Max(0.5, float64(s.Terms.D))
	}
	return 0.5
}

// topByIdf keeps the k terms with the largest tf*log(1+N/df) (rare identifiers first) with their tf as count; D is the largest dropped tf.
func topByIdf(counts map[uint64]uint64, k int, df map[uint64]int, n int) agg.Heavy {
	es := make([]agg.Entry, 0, len(counts))
	for key, c := range counts {
		es = append(es, agg.Entry{Key: key, Count: c})
	}
	score := func(e agg.Entry) float64 { return float64(e.Count) * math.Log(1+float64(n)/float64(max(df[e.Key], 1))) }
	sort.Slice(es, func(i, j int) bool {
		a, b := score(es[i]), score(es[j])
		return a > b || (a == b && es[i].Key < es[j].Key)
	})
	h := agg.Heavy{}
	if len(es) > k {
		for _, e := range es[k:] {
			h.D = max(h.D, e.Count)
		}
		es = es[:k]
	}
	sort.Slice(es, func(i, j int) bool {
		return es[i].Count > es[j].Count || (es[i].Count == es[j].Count && es[i].Key < es[j].Key)
	})
	h.E = es
	return h
}
