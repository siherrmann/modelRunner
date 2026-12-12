package p2b

import (
	"encoding/binary"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// miniCorpus feeds this package's own sources (a few dozen kB of Go) through the emergent memory.
func miniCorpus(t *testing.T) *Corpus {
	t.Helper()
	root, err := filepath.Abs(".")
	if err != nil {
		t.Fatal(err)
	}
	c := LoadCorpus(root, 1)
	if c.N() < 100 {
		t.Fatalf("mini corpus has only %d units", c.N())
	}
	return c
}

// TestReplayMatchesEmergent: the 4-channel replay reproduces the neighbour sets of the emergent Dyn graph (up to the random token visit order of the
// reference edges and float summation order).
func TestReplayMatchesEmergent(t *testing.T) {
	c := miniCorpus(t)
	spec := models.DefaultAffinity()
	g := BuildAffinity(c, spec, c.KNN(spec.KNN, spec.MinSim), AllChannels, nil)
	diff, rows, agree := NeighbourEquality(c, g.Snapshot())
	t.Logf("%d units: %d/%d rows differ, %.4f of the entries agree, edges %d vs %d", c.N(), diff, rows, agree, g.Edges(), c.EmEdges)
	if agree < 0.99 || float64(diff) > 0.05*float64(rows) {
		t.Fatalf("replay deviates from the emergent graph: %d/%d rows, agreement %.4f", diff, rows, agree)
	}
}

// TestStableIDsAcrossRelayout: a unit id resolves to the same record whichever layout wrote the pages (design 4.5 d). Records are written
// with page.WriteFile for the arrival layout and for the community layout and read back by id; provenance queries (units of a source) agree.
func TestStableIDsAcrossRelayout(t *testing.T) {
	c := miniCorpus(t)
	spec := models.DefaultAffinity()
	hand := BuildAffinity(c, spec, c.KNN(spec.KNN, spec.MinSim), AllChannels, nil).Snapshot().CSR()
	sc := NewScenario(c, hand, 8, 200, 1)
	g := sc.WG
	rec := func(v int32) []byte {
		old := sc.old(v)
		b := make([]byte, 12)
		binary.LittleEndian.PutUint32(b, uint32(old))
		binary.LittleEndian.PutUint32(b[4:], uint32(c.Src[old]))
		binary.LittleEndian.PutUint32(b[8:], uint32(c.Start[old]))
		return b
	}
	read := func(order []int32) map[int32][]byte {
		l := page.PackOrder(order, sc.Size, 8192)
		path := filepath.Join(t.TempDir(), "run")
		if err := page.WriteFile(path, l, 8192, 1024, rec); err != nil {
			t.Fatal(err)
		}
		f, err := page.OpenFile(path, false)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		out := map[int32][]byte{}
		buf := make([]byte, 8192)
		for v := int32(0); v < int32(c.N()); v++ {
			r, err := f.Get(v, buf)
			if err != nil {
				t.Fatalf("get %d: %v", v, err)
			}
			out[v] = append([]byte(nil), r...)
		}
		return out
	}
	a := read(sc.Arrival())
	b := read(sc.Louvain(g))
	for v, r := range a {
		if string(r) != string(b[v]) {
			t.Fatalf("unit %d differs between layouts", v)
		}
	}
	// provenance query: units of source 0
	count := func(m map[int32][]byte) (n int) {
		for _, r := range m {
			if binary.LittleEndian.Uint32(r[4:]) == 0 {
				n++
			}
		}
		return
	}
	if count(a) != count(b) || count(a) == 0 {
		t.Fatalf("provenance query differs: %d vs %d", count(a), count(b))
	}
}

// TestHeadsOfLayout: heads fit the budget, survive the codec and merge to the corpus head.
func TestHeadsOfLayout(t *testing.T) {
	c := miniCorpus(t)
	spec := models.DefaultAffinity()
	knn := c.KNN(spec.KNN, spec.MinSim)
	hand := BuildAffinity(c, spec, knn, AllChannels, nil).Snapshot().CSR()
	sc := NewScenario(c, hand, 0, 100, 1)
	hs := models.DefaultHeadSpec()
	l := page.PackOrder(sc.Louvain(sc.WG), sc.Size, 4096)
	r := MeasureHeads(sc, hs, l, sc.WG, knn)
	if r.Width > models.HeadBudget || !r.RoundTripOK || !r.MergeOK {
		t.Fatalf("heads: width %d, roundtrip %v, merge %v", r.Width, r.RoundTripOK, r.MergeOK)
	}
}

// TestOverviewExactParity: the head overview with exact summaries answers like the prototype.
func TestOverviewExactParity(t *testing.T) {
	docs := map[string]string{
		"a/x.go":   "package x\nimport \"b/y\"\nfunc Widget() { y.Gadget() }\n// see b/y and b/y again\n",
		"b/y/y.go": "package y\nfunc Gadget() {}\nfunc Gadget2() { Gadget() }\n",
		"a/doc.md": "# Widget notes\nthe Widget is used by a/x\n",
	}
	ids := []string{"a/doc.md", "a/x.go", "b/y/y.go"}
	pad := func(s string) string {
		for len(s) < 450 {
			s += "padding words so the head card is full. "
		}
		return s
	}
	for k, v := range docs {
		docs[k] = pad(v)
	}
	h := BuildOverview(ExactCfg, ids, docs)
	if d := h.WhereDefined("Gadget2", 1); len(d) != 1 || d[0].Dir != "b/y" {
		t.Fatalf("define: %+v", d)
	}
	if n, ok := h.GoFiles("b/y"); !ok || n != 1 {
		t.Fatalf("size: %d %v", n, ok)
	}
	if m := h.Mentions("Widget"); len(m) != 2 {
		t.Fatalf("mentions: %+v", m)
	}
	// the coded configuration keeps the same answers on this tiny input
	hc := BuildOverview(OverviewCfg{KTerms: 64, KRefs: 16, KDir: 64, BloomP: 0.01}, ids, docs)
	if d := hc.WhereDefined("Gadget2", 1); len(d) != 1 || d[0].Dir != "b/y" {
		t.Fatalf("coded define: %+v", d)
	}
}
