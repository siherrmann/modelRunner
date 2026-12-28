package p2b

import (
	"fmt"
	"io"
	"math/rand"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// PageBytes is the page size of the layout experiments (64 KiB, design 3.5).
const PageBytes = 64 << 10

// Scenario is one arrival situation of the corpus: the order in which the units are written to the first (arrival) layout and the query workload
// drawn on the HAND-weight graph (the system's graph; layouts under test are judged on the queries the system really runs).
type Scenario struct {
	Name  string
	C     *Corpus
	Perm  []int32 // Perm[new] = old unit (nil = identity = sequential ingest)
	Inv   []int32 // Inv[old] = new
	Size  []uint32
	Text  []uint32
	WG    *graph.Graph // workload graph (relabelled)
	W     *page.Workload
	Query int
}

// NewScenario builds a scenario. interleave == 0: sequential arrival (one source after the other, the order of the feed). interleave > 0: that
// many sources are active at once and write bursts of ~6 units (a simulated multi-source / multi-user ingest, as pagebench -interleave).
func NewScenario(c *Corpus, hand *graph.Graph, interleave, queries int, seed int64) *Scenario {
	sc := &Scenario{C: c, Query: queries, Name: "sequential"}
	n := c.N()
	if interleave > 0 {
		sc.Name = fmt.Sprintf("interleaved-%d", interleave)
		sc.Perm = interleavePerm(c, interleave, seed)
		sc.Inv = make([]int32, n)
		for nw, old := range sc.Perm {
			sc.Inv[old] = int32(nw)
		}
	}
	sc.WG = sc.Relabel(hand)
	sc.Text = make([]uint32, n)
	sc.Size = make([]uint32, n)
	for v := 0; v < n; v++ {
		old := sc.old(int32(v))
		sc.Text[v] = c.Text[old]
		sc.Size[v] = 16 + intconv.To[uint32](sc.WG.Deg(int32(v)))*8 + c.Text[old]
	}
	wo := page.DefaultWorkload(queries)
	if interleave > 0 {
		wo.Seed = seed
	} else {
		wo.Seed = seed
	}
	// topics from the emergent hierarchy, in the (relabelled) node ids
	hier := make([][]int32, len(c.HierLab))
	for l, lab := range c.HierLab {
		hier[l] = make([]int32, n)
		for v := 0; v < n; v++ {
			hier[l][v] = lab[sc.old(int32(v))]
		}
	}
	wo.Topics = Topics(hier, 60)
	sc.W = page.GenWorkload(sc.WG, c.Seeds(sc.Perm, sc.Inv), sc.Text, wo)
	return sc
}

func (sc *Scenario) old(v int32) int32 {
	if sc.Perm == nil {
		return v
	}
	return sc.Perm[v]
}

// Relabel maps a graph on corpus ids to the scenario's arrival labels.
func (sc *Scenario) Relabel(g *graph.Graph) *graph.Graph {
	if sc.Perm == nil {
		return g
	}
	b := graph.NewBuilder(g.N())
	for u := 0; u < g.N(); u++ {
		to, w := g.Row(int32(u))
		for i, v := range to {
			if int32(u) < v {
				b.Add(sc.Inv[u], sc.Inv[v], w[i])
			}
		}
	}
	return b.Build()
}

// interleavePerm is pagebench_emergent.interleaveReal's arrival: k sources active at once, bursts of ~6 units.
func interleavePerm(c *Corpus, k int, seed int64) []int32 {
	n := c.N()
	rng := rand.New(rand.NewSource(seed + 99)) // #nosec G404 -- seeded so that a run can be repeated, not security
	byFile := map[int32][]int32{}
	var files []int32
	for v := 0; v < n; v++ {
		f := c.Src[v]
		if _, ok := byFile[f]; !ok {
			files = append(files, f)
		}
		byFile[f] = append(byFile[f], int32(v))
	}
	rng.Shuffle(len(files), func(i, j int) { files[i], files[j] = files[j], files[i] })
	next := 0
	var active []int32
	pos := map[int32]int{}
	for len(active) < k && next < len(files) {
		active = append(active, files[next])
		next++
	}
	perm := make([]int32, 0, n)
	for len(active) > 0 {
		ai := rng.Intn(len(active))
		f := active[ai]
		for b := 1 + int(rng.ExpFloat64()*6); b > 0 && pos[f] < len(byFile[f]); b-- {
			perm = append(perm, byFile[f][pos[f]])
			pos[f]++
		}
		if pos[f] >= len(byFile[f]) {
			if next < len(files) {
				active[ai] = files[next]
				next++
			} else {
				active[ai] = active[len(active)-1]
				active = active[:len(active)-1]
			}
		}
	}
	return perm
}

// Orders. Every function returns a node order in scenario labels; pack with Pack.

// Arrival is the identity order (today's layout).
func (sc *Scenario) Arrival() []int32 { return page.ArrivalOrder(sc.C.N()) }

// Random is the lower bound.
func (sc *Scenario) Random() []int32 { return page.RandomOrder(sc.C.N(), 1) }

// Provenance orders by (source file in feed order, position in the source): the exact provenance axis, ignoring the graph. Under a sequential ingest
// this IS the arrival order; under an interleaved ingest it is the layout a re-layout by source would write.
func (sc *Scenario) Provenance() []int32 {
	n := sc.C.N()
	o := make([]int32, n)
	for old := 0; old < n; old++ {
		if sc.Inv != nil {
			o[old] = sc.Inv[old]
		} else {
			o[old] = int32(old)
		}
	}
	return o
}

// Louvain orders by the Louvain dendrogram of g (g in scenario labels).
func (sc *Scenario) Louvain(g *graph.Graph) []int32 {
	return graph.DendrogramOrder(graph.Louvain(g, 1, 1), g.N())
}

// ProvLouvain keeps the provenance axis as the outer key and the affinity communities as the inner order: units are grouped by the first depth
// path segments of their source's directory (depth 0 = whole directory), groups in path order, and inside a group in the Louvain dendrogram
// order of the whole graph.
func (sc *Scenario) ProvLouvain(g *graph.Graph, depth int) []int32 {
	n := g.N()
	dend := sc.Louvain(g)
	pos := make([]int32, n)
	for i, v := range dend {
		pos[v] = int32(i)
	}
	key := make([]string, n)
	for v := 0; v < n; v++ {
		key[v] = groupKey(sc.C.Files[sc.C.Src[sc.old(int32(v))]], depth)
	}
	o := make([]int32, n)
	for i := range o {
		o[i] = int32(i)
	}
	sort.Slice(o, func(i, j int) bool {
		a, b := o[i], o[j]
		if key[a] != key[b] {
			return key[a] < key[b]
		}
		return pos[a] < pos[b]
	})
	return o
}

func groupKey(file string, depth int) string {
	dir := file
	if i := strings.LastIndexByte(file, '/'); i >= 0 {
		dir = file[:i]
	} else {
		dir = ""
	}
	if depth <= 0 {
		return dir
	}
	segs := strings.Split(dir, "/")
	if len(segs) > depth {
		segs = segs[:depth]
	}
	return strings.Join(segs, "/")
}

// Result is one measured layout.
type Result struct {
	Name           string
	Pages          int
	Mean, P50, P99 float64
	ReadAmp, Miss1 float64
	Cut, Cover8    float64
	Layout         page.Layout
}

// Pack lays an order out in 64 KiB pages and measures it on the scenario workload.
func (sc *Scenario) Pack(name string, order []int32) Result {
	l := page.PackOrder(order, sc.Size, PageBytes)
	r := page.Eval(l, sc.W, PageBytes, []float64{0.01}, page.NewWTinyLFU)
	_, top8 := page.PageLinkCover(sc.WG, l, 8)
	return Result{Name: name, Pages: l.NPages, Mean: r.PagesMean, P50: r.PagesP50, P99: r.PagesP99, ReadAmp: r.ReadAmp, Miss1: r.MissPerQ[0],
		Cut: page.EdgeCut(sc.WG, l), Cover8: top8, Layout: l}
}

// Table prints results as a markdown table.
func Table(w io.Writer, title string, rs []Result) {
	fmt.Fprintf(w, "\n%s\n\n| layout | pages | pages/q mean | p50 | p99 | read amp | miss/q @1%% | edge cut | top-8 page links |\n|---|---|---|---|---|---|---|---|---|\n", title)
	for _, r := range rs {
		fmt.Fprintf(w, "| %s | %d | %.2f | %.0f | %.0f | %.1f | %.2f | %.3f | %.2f |\n", r.Name, r.Pages, r.Mean, r.P50, r.P99, r.ReadAmp, r.Miss1, r.Cut, r.Cover8)
	}
}
