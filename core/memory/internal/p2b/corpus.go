package p2b

import (
	"encoding/gob"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// Dim is the embedding dimension of the corpus feed (the HashEmbedder of the emergent memory).
const Dim = 64

// Corpus is the unit set of a repository tree as the emergent memory builds it. Everything below is derived data of ONE feed; Save/Load cache it.
type Corpus struct {
	Root     string
	MaxMB    int
	Files    []string // repository-relative slash paths, in feed (= arrival) order
	NFiles   int
	Bytes    int64
	Tokens   int
	Words    []string // vocabulary (stream token id -> string)
	Toks     []uint32 // the token stream
	Start    []int32  // per unit: token range [Start, End)
	End      []int32
	Cent     []float32 // n x Dim, unit centroids (as the memory computes them)
	Rare     [][]uint32
	Src      []int32    // per unit: index into Files
	Text     []uint32   // per unit: text bytes (byte prefix of the token strings)
	Terms    [][]uint32 // per unit: distinct word ids of length >= 3 (BM25 terms)
	HierLab  [][]int32  // topic labels per level (the communities of the unit graph; W3.5: one level), used ONLY to draw the workload topics
	EmEdges  int        // adjacency entries of the emergent Dyn graph (validation)
	EmRows   [][]int32  // neighbour sets of the emergent Dyn graph (validation of the replay)
	FeedSecs float64
}

// N is the number of units.
func (c *Corpus) N() int { return len(c.Start) }

// Unit returns the word ids of unit i.
func (c *Corpus) Unit(i int) []uint32 { return c.Toks[c.Start[i]:c.End[i]] }

// CollectFiles lists the files pagebench_emergent feeds: .go/.md/.txt, 200 B < size < 300 kB, in sorted path order, skipping generated and quarantine dirs.
func CollectFiles(root string) []string {
	var files []string
	_ = filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if fi.IsDir() {
			switch fi.Name() {
			case ".git", ".cache", "node_modules", "_quarantine", "vendor", "ACCEPTANCE", "tmp_pagebench":
				return filepath.SkipDir
			}
			return nil
		}
		ext := strings.ToLower(filepath.Ext(p))
		if (ext == ".go" || ext == ".md" || ext == ".txt") && fi.Size() < 300000 && fi.Size() > 200 {
			files = append(files, p)
		}
		return nil
	})
	sort.Strings(files)
	return files
}

// LoadCorpus feeds the tree under root (up to maxMB of file bytes) into an emergent memory and extracts the units.
func LoadCorpus(root string, maxMB int) *Corpus {
	t0 := time.Now()
	files := CollectFiles(root)
	m := store.NewStructure(vec.NewHashEmbedder(Dim), store.DefaultStructConfig())
	pref := []int64{0}
	var total int64
	var fileStarts []int
	c := &Corpus{Root: root, MaxMB: maxMB}
	for _, f := range files {
		b, err := os.ReadFile(f) // #nosec G304 -- the evaluation reads the repository and files the user names
		if err != nil || total > int64(maxMB)<<20 {
			continue
		}
		total += int64(len(b))
		txt := string(b)
		rel, _ := filepath.Rel(root, f)
		c.Files = append(c.Files, filepath.ToSlash(rel))
		fileStarts = append(fileStarts, len(pref)-1)
		for _, sp := range store.TokenizeSpans(txt) {
			tok := txt[sp.Start:sp.End]
			m.AppendToken(tok)
			pref = append(pref, pref[len(pref)-1]+int64(len(tok))+1)
		}
		m.Flush()
	}
	n := m.NumUnits()
	c.NFiles, c.Bytes, c.Tokens = len(c.Files), total, m.Tokens()
	units := make([]*models.Unit, 0, n)
	m.EachUnit(func(u *models.Unit) bool { units = append(units, u); return true })
	for _, u := range units { // the units tile the stream: their words are the token stream
		c.Toks = append(c.Toks, u.Words...)
	}
	nw := 0
	for _, t := range c.Toks {
		if int(t) >= nw {
			nw = int(t) + 1
		}
	}
	c.Words = make([]string, nw)
	for i := range c.Words {
		c.Words[i] = m.Word(uint32(i))
	}
	c.Start, c.End = make([]int32, n), make([]int32, n)
	c.Cent = make([]float32, n*Dim)
	c.Rare = make([][]uint32, n)
	c.Src = make([]int32, n)
	c.Text = make([]uint32, n)
	c.Terms = make([][]uint32, n)
	for i, u := range units {
		c.Start[i], c.End[i] = intconv.To[int32](u.Start), intconv.To[int32](u.End)
		copy(c.Cent[i*Dim:], u.Cent)
		c.Rare[i] = append([]uint32(nil), u.Rare...)
		c.Src[i] = intconv.To[int32](sort.Search(len(fileStarts), func(k int) bool { return fileStarts[k] > u.Start }) - 1)
		if u.End > u.Start && u.End < len(pref) {
			c.Text[i] = intconv.To[uint32](pref[u.End] - pref[u.Start])
		} else {
			c.Text[i] = 200
		}
		seen := map[uint32]bool{}
		for _, t := range u.Words {
			if len(m.Word(t)) >= 3 && !seen[t] {
				seen[t] = true
				c.Terms[i] = append(c.Terms[i], t)
			}
		}
	}
	// topic labels: the communities of the unit graph (one level; they replace the hierarchy levels of V1/V2.W3)
	lab := make([]int32, n)
	base := intconv.To[int32](len(units))
	for i := range lab {
		lab[i] = base + int32(i)
	}
	for ci, ids := range m.Communities() {
		for _, id := range ids {
			lab[id] = int32(ci)
		}
	}
	c.HierLab = [][]int32{densify(lab)}
	c.EmRows = make([][]int32, n)
	for u := 0; u < n; u++ {
		for _, e := range m.Neighbors(int32(u)) {
			c.EmRows[u] = append(c.EmRows[u], e.To)
		}
		c.EmEdges += len(c.EmRows[u])
	}
	c.FeedSecs = time.Since(t0).Seconds()
	return c
}

// Save caches the corpus (gob).
func (c *Corpus) Save(path string) error {
	f, err := os.Create(path) // #nosec G304 -- the evaluation reads the repository and files the user names
	if err != nil {
		return err
	}
	defer f.Close()
	return gob.NewEncoder(f).Encode(c)
}

// LoadCached reads a cached corpus.
func LoadCached(path string) (*Corpus, error) {
	f, err := os.Open(path) // #nosec G304 -- the evaluation reads the repository and files the user names
	if err != nil {
		return nil, err
	}
	defer f.Close()
	c := &Corpus{}
	if err := gob.NewDecoder(f).Decode(c); err != nil {
		return nil, err
	}
	return c, nil
}

// Open returns the cached corpus when cache names an existing file for this root, else feeds the tree (and writes the cache when cache != "").
func Open(root string, maxMB int, cache string) *Corpus {
	if cache != "" {
		if c, err := LoadCached(cache); err == nil && c.Root == root && c.MaxMB == maxMB {
			fmt.Printf("corpus: cache %s (%d files, %d units)\n", cache, c.NFiles, c.N())
			return c
		}
	}
	c := LoadCorpus(root, maxMB)
	if cache != "" {
		if err := c.Save(cache); err != nil {
			fmt.Fprintln(os.Stderr, "cache write:", err)
		}
	}
	return c
}

func densify(l []int32) []int32 {
	m := map[int32]int32{}
	out := make([]int32, len(l))
	for i, x := range l {
		if _, ok := m[x]; !ok {
			m[x] = intconv.To[int32](len(m))
		}
		out[i] = m[x]
	}
	return out
}

// Topics groups nodes by the first hierarchy level whose mean group size is at least minSize (the workload's topic structure, as pagebench).
func Topics(h [][]int32, minSize int) [][]int32 {
	for _, lab := range h {
		mx := int32(0)
		for _, c := range lab {
			if c > mx {
				mx = c
			}
		}
		if len(lab)/int(mx+1) < minSize {
			continue
		}
		t := make([][]int32, mx+1)
		for v, c := range lab {
			t[c] = append(t[c], int32(v))
		}
		return t
	}
	return nil
}

// Nbr is a similarity neighbour.
type Nbr struct {
	ID int32
	S  float32
}

// KNN computes, for every unit, its k most similar EARLIER units with cosine >= minSim (the candidates of emergent.linkUnit, flat scan), in
// parallel. Row i is sorted by similarity, descending.
func (c *Corpus) KNN(k int, minSim float32) [][]Nbr {
	n := c.N()
	out := make([][]Nbr, n)
	var next int
	var mu sync.Mutex
	var wg sync.WaitGroup
	for w := 0; w < graph.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				lo := next
				next += 64
				mu.Unlock()
				if lo >= n {
					return
				}
				for i := lo; i < min(lo+64, n); i++ {
					out[i] = c.knnOne(i, k, minSim)
				}
			}
		}()
	}
	wg.Wait()
	return out
}

func (c *Corpus) knnOne(i, k int, minSim float32) []Nbr {
	a := c.Cent[i*Dim : (i+1)*Dim]
	best := make([]Nbr, 0, k+1)
	for o := 0; o < i; o++ {
		b := c.Cent[o*Dim : (o+1)*Dim]
		var s float32
		for j := 0; j < Dim; j++ {
			s += a[j] * b[j]
		}
		if s < minSim {
			continue
		}
		if len(best) == k && s <= best[k-1].S {
			continue
		}
		best = append(best, Nbr{int32(o), s})
		for p := len(best) - 1; p > 0 && best[p].S > best[p-1].S; p-- {
			best[p], best[p-1] = best[p-1], best[p]
		}
		if len(best) > k {
			best = best[:k]
		}
	}
	return best
}

// Seeds returns a page.SeedFn-compatible nearest-4 search by cosine over the centroids (parallel, deterministic). perm maps a (relabelled) node to
// its unit in the corpus (perm[new] = old; nil = identity); the result is in the relabelled ids again (invp[old] = new).
func (c *Corpus) Seeds(perm, invp []int32) func(t int32, rng *rand.Rand) []int32 {
	n := c.N()
	nv := make([]float32, len(c.Cent))
	for i := 0; i < n; i++ {
		var s float32
		for j := 0; j < Dim; j++ {
			s += c.Cent[i*Dim+j] * c.Cent[i*Dim+j]
		}
		if s > 0 {
			inv := float32(1 / math.Sqrt(float64(s)))
			for j := 0; j < Dim; j++ {
				nv[i*Dim+j] = c.Cent[i*Dim+j] * inv
			}
		}
	}
	return func(t int32, _ *rand.Rand) []int32 {
		old := t
		if perm != nil {
			old = perm[t]
		}
		tv := nv[int(old)*Dim : int(old)*Dim+Dim]
		chunks := graph.Workers
		res := make([][]Nbr, chunks)
		var wg sync.WaitGroup
		for ch := 0; ch < chunks; ch++ {
			wg.Add(1)
			go func(ch int) {
				defer wg.Done()
				lo, hi := n*ch/chunks, n*(ch+1)/chunks
				var best []Nbr
				for i := lo; i < hi; i++ {
					if intconv.To[int32](i) == old {
						continue
					}
					var s float32
					for j := 0; j < Dim; j++ {
						s += tv[j] * nv[i*Dim+j]
					}
					if len(best) == 4 && s <= best[3].S {
						continue
					}
					best = append(best, Nbr{intconv.To[int32](i), s})
					for p := len(best) - 1; p > 0 && best[p].S > best[p-1].S; p-- {
						best[p], best[p-1] = best[p-1], best[p]
					}
					if len(best) > 4 {
						best = best[:4]
					}
				}
				res[ch] = best
			}(ch)
		}
		wg.Wait()
		var all []Nbr
		for _, r := range res {
			all = append(all, r...)
		}
		sort.Slice(all, func(i, j int) bool { return all[i].S > all[j].S || (all[i].S == all[j].S && all[i].ID < all[j].ID) })
		out := []int32{t}
		for i := 0; i < 4 && i < len(all); i++ {
			if invp != nil {
				out = append(out, invp[all[i].ID])
			} else {
				out = append(out, all[i].ID)
			}
		}
		return out
	}
}
