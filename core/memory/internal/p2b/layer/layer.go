// Package structure is the offline PROTOTYPE of the persistent "structure layer" of the memory (plan R2): aggregate
// statistics over the ingested sources that no single retrieved excerpt contains: the provenance tree with counts and
// listings, per-source term statistics, a mention graph between sources/directories (which source names which other
// path), and head cards. Everything is derived from source ids (provenance given at ingest) and from the token
// stream; there are no language parsers, no tags and no model: "go/ast" exists only in the evaluation harness.
// It is incremental (AddSource) and every query answers from aggregates, so an overview question touches headers,
// not the units. The production home is modelrunner/memory/index (the memory specific part); the generic pieces
// (suffix-key resolution, tf-idf top terms) may move to gpuer later. Imports: standard library + gpuer only.
package layer

import (
	"math"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Source is one ingested document (file) with its aggregate statistics.
type Source struct {
	ID, Dir, Name, Ext string
	Tokens             int
	Head               string
	tf                 map[string]int32
	refs               map[string]int32 // path-like strings found in the text (suffix forms) -> count
}

// Dir is a node of the provenance tree.
type Dir struct {
	Path      string
	Children  []string // direct sub-directories
	Sources   []int32  // direct sources
	NSrcTotal int      // sources in the subtree
	Tokens    int
	Ext       map[string]int
}

// Layer is the structure layer.
type Layer struct {
	Src  []*Source
	Dirs map[string]*Dir
	byID map[string]int32
	post map[string][]int32 // word -> sources containing it
	keys map[string][]string
}

// New creates an empty layer.
func New() *Layer {
	return &Layer{Dirs: map[string]*Dir{"": {Ext: map[string]int{}}}, byID: map[string]int32{}, post: map[string][]int32{}, keys: map[string][]string{}}
}

func split(id string) (dir, name, ext string) {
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

func (l *Layer) dir(p string) *Dir {
	if d, ok := l.Dirs[p]; ok {
		return d
	}
	d := &Dir{Path: p, Ext: map[string]int{}}
	l.Dirs[p] = d
	parent := ""
	if i := strings.LastIndexByte(p, '/'); i >= 0 {
		parent = p[:i]
	}
	pd := l.dir(parent)
	pd.Children = append(pd.Children, p)
	// suffix keys of the directory path (>= 2 segments) name it in references
	segs := strings.Split(p, "/")
	for k := 2; k <= len(segs); k++ {
		key := strings.Join(segs[len(segs)-k:], "/")
		l.keys[key] = append(l.keys[key], p)
	}
	return d
}

func isRefRune(c byte) bool {
	return c == '/' || c == '.' || c == '_' || c == '-' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// AddSource ingests (or replaces) one source. Incremental: cost is linear in the text.
func (l *Layer) AddSource(id, text string) {
	if _, ok := l.byID[id]; ok {
		return // replacement is a re-ingest of the aggregates; the prototype only appends
	}
	dir, name, ext := split(id)
	s := &Source{ID: id, Dir: dir, Name: name, Ext: ext, tf: map[string]int32{}, refs: map[string]int32{}}
	s.Head = text[:min(len(text), 400)]
	idx := intconv.To[int32](len(l.Src))
	l.Src = append(l.Src, s)
	l.byID[id] = idx
	// words and path-like runs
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
					s.refs[strings.Join(segs[len(segs)-k:], "/")]++
				}
			}
			// words inside the run
			w := 0
			for w < len(run) {
				if run[w] == '_' || run[w] >= '0' && run[w] <= '9' || run[w] >= 'a' && run[w] <= 'z' || run[w] >= 'A' && run[w] <= 'Z' {
					e := w
					for e < len(run) && (run[e] == '_' || run[e] >= '0' && run[e] <= '9' || run[e] >= 'a' && run[e] <= 'z' || run[e] >= 'A' && run[e] <= 'Z') {
						e++
					}
					if e-w >= 3 {
						s.tf[run[w:e]]++
						s.Tokens++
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
	for w := range s.tf {
		l.post[w] = append(l.post[w], idx)
	}
	// provenance tree counts
	d := l.dir(dir)
	d.Sources = append(d.Sources, idx)
	for p := dir; ; {
		pd := l.dir(p)
		pd.NSrcTotal++
		pd.Tokens += s.Tokens
		pd.Ext[ext]++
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

// Cand is a ranked candidate source.
type Cand struct {
	Source string
	Dir    string
	Score  float64
}

// WhereDefined ranks the sources by how central the term is to them (term count, shorter source first on ties):
// the defining source of a rare identifier is the one that uses it most.
func (l *Layer) WhereDefined(term string, k int) []Cand {
	var out []Cand
	for _, si := range l.post[term] {
		s := l.Src[si]
		out = append(out, Cand{s.ID, s.Dir, float64(s.tf[term]) - float64(s.Tokens)*1e-7})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Score > out[j].Score })
	if len(out) > k {
		out = out[:k]
	}
	return out
}

// Mentions returns all sources containing the term (document frequency order: most mentions first).
func (l *Layer) Mentions(term string) []Cand {
	return l.WhereDefined(term, 1<<30)
}

// DirRef is an aggregated directory-to-directory mention count.
type DirRef struct {
	Dir   string
	Count int
}

// resolve maps a path-like string to the unique directory whose path-suffix it names (longest suffix first).
func (l *Layer) resolve(s *Source, ref string) (string, bool) {
	ds, ok := l.keys[ref]
	if !ok {
		return "", false
	}
	if len(ds) == 1 {
		return ds[0], true
	}
	return "", false
}

// OutRefs aggregates, for directory p (subtree), how often its sources name other directories.
func (l *Layer) OutRefs(p string) []DirRef {
	if l.Dirs[p] == nil {
		return nil
	}
	cnt := map[string]int{}
	dom, domN := "", 0
	for e, n := range l.Dirs[p].Ext {
		if n > domN || (n == domN && e < dom) {
			dom, domN = e, n
		}
	}
	for _, s := range l.Src {
		if s.Dir != p && !strings.HasPrefix(s.Dir, p+"/") {
			continue
		}
		if s.Ext != dom { // only the directory's dominant kind of source speaks for it (prose mentions are noise)
			continue
		}
		// longest-first resolution per reference occurrence group
		seen := map[string]bool{}
		type r struct {
			ref string
			n   int32
		}
		var rs []r
		for ref, n := range s.refs {
			rs = append(rs, r{ref, n})
		}
		sort.Slice(rs, func(i, j int) bool { return len(rs[i].ref) > len(rs[j].ref) })
		for _, x := range rs {
			d, ok := l.resolve(s, x.ref)
			if !ok || d == p || strings.HasPrefix(d, p+"/") || strings.HasPrefix(p, d+"/") {
				continue
			}
			// a shorter suffix of an already-resolved longer reference is the same mention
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
			cnt[d] += int(x.n)
		}
	}
	var out []DirRef
	for d, n := range cnt {
		out = append(out, DirRef{d, n})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Dir < out[j].Dir
	})
	return out
}

// TopTerms returns the k most distinctive terms (tf * idf) of a directory subtree.
func (l *Layer) TopTerms(p string, k int) []string {
	tf := map[string]float64{}
	for _, s := range l.Src {
		if s.Dir != p && !strings.HasPrefix(s.Dir, p+"/") {
			continue
		}
		for w, n := range s.tf {
			tf[w] += float64(n)
		}
	}
	type wt struct {
		w string
		s float64
	}
	var ws []wt
	N := float64(len(l.Src))
	for w, n := range tf {
		df := float64(len(l.post[w]))
		ws = append(ws, wt{w, math.Log1p(n) * math.Log(1+N/df)})
	}
	sort.Slice(ws, func(i, j int) bool { return ws[i].s > ws[j].s || (ws[i].s == ws[j].s && ws[i].w < ws[j].w) })
	var out []string
	for i := 0; i < k && i < len(ws); i++ {
		out = append(out, ws[i].w)
	}
	return out
}

// Card is the header-only answer to "what is in directory p".
type Card struct {
	Dir       string
	Files     []string // direct source names
	SubDirs   []string
	NSrcTotal int
	Tokens    int
	Ext       map[string]int
}

// DirCard returns the card of directory p (no unit is read).
func (l *Layer) DirCard(p string) (Card, bool) {
	d, ok := l.Dirs[p]
	if !ok {
		return Card{}, false
	}
	c := Card{Dir: p, NSrcTotal: d.NSrcTotal, Tokens: d.Tokens, Ext: d.Ext, SubDirs: append([]string(nil), d.Children...)}
	for _, si := range d.Sources {
		c.Files = append(c.Files, l.Src[si].Name)
	}
	sort.Strings(c.Files)
	sort.Strings(c.SubDirs)
	return c, true
}

// TitleSearch ranks sources by the overlap of the query words with their head (first 400 bytes), tf-idf weighted
// by the head's own words (rarer words count more).
func (l *Layer) TitleSearch(q string, k int) []Cand {
	qw := words(q)
	df := map[string]int{}
	heads := make([]map[string]bool, len(l.Src))
	for i, s := range l.Src {
		heads[i] = map[string]bool{}
		for _, w := range words(s.Head) {
			heads[i][w] = true
		}
		for w := range heads[i] {
			df[w]++
		}
	}
	var out []Cand
	for i, s := range l.Src {
		var sc float64
		for _, w := range qw {
			if heads[i][w] {
				sc += math.Log(1 + float64(len(l.Src))/float64(df[w]))
			}
		}
		if sc > 0 {
			out = append(out, Cand{s.ID, s.Dir, sc})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Score > out[j].Score })
	if len(out) > k {
		out = out[:k]
	}
	return out
}

func words(s string) []string {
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
