package p2b

import (
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// termKey is the Bloom/TopK key of a vocabulary id.
func termKey(id uint32) uint64 { return mix(uint64(id) + 1) }

func mix(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}

func hashStr(s string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(s))
	return h.Sum64()
}

// srcKind maps a source path to a histogram bucket: the first path segment hashed (the provenance axis at the coarsest level).
func srcKind(file string, buckets int) int {
	seg := file
	for i := 0; i < len(file); i++ {
		if file[i] == '/' {
			seg = file[:i]
			break
		}
	}
	return intconv.To[int](hashStr(seg) % intconv.To[uint64](buckets))
}

// BuildHeads aggregates the units of every page of a layout into page heads (models.HeadSpec) and quantises the neighbour-page counts from the
// edge weights of g (scenario labels). Heads are built from the units by AddUnit, i.e. as the filler would update them incrementally.
func BuildHeads(sc *Scenario, spec models.HeadSpec, l page.Layout, g *graph.Graph) []models.Head {
	c := sc.C
	hs := make([]models.Head, l.NPages)
	for p := range hs {
		hs[p] = spec.Identity()
	}
	for v := 0; v < c.N(); v++ {
		old := int(sc.old(int32(v)))
		keys := make([]uint64, len(c.Rare[old]))
		for i, t := range c.Rare[old] {
			keys[i] = termKey(t)
		}
		spec.AddUnit(&hs[l.Page[v]], int(c.End[old]-c.Start[old]), int64(old), c.Cent[old*Dim:(old+1)*Dim], srcKind(c.Files[c.Src[old]], spec.Hist), keys)
	}
	nb := make([]map[int32]float64, l.NPages)
	for u := 0; u < g.N(); u++ {
		pu := l.Page[u]
		to, w := g.Row(int32(u))
		for i, v := range to {
			if pv := l.Page[v]; pv != pu {
				if nb[pu] == nil {
					nb[pu] = map[int32]float64{}
				}
				nb[pu][pv] += float64(w[i])
			}
		}
	}
	for p, m := range nb {
		type pw struct {
			p int32
			w float64
		}
		var ws []pw
		for q, w := range m {
			ws = append(ws, pw{q, w})
		}
		sort.Slice(ws, func(i, j int) bool { return ws[i].w > ws[j].w || (ws[i].w == ws[j].w && ws[i].p < ws[j].p) })
		var h agg.Heavy = spec.NearAgg().Identity()
		for i := 0; i < len(ws) && i < spec.NearK; i++ {
			h.E = append(h.E, agg.Entry{Key: intconv.Wrap[uint64](ws[i].p), Count: uint64(math.Max(1, math.Round(ws[i].w)))})
		}
		if len(ws) > spec.NearK {
			h.D = uint64(math.Round(ws[spec.NearK].w))
		}
		sort.Slice(h.E, func(i, j int) bool {
			return h.E[i].Count > h.E[j].Count || (h.E[i].Count == h.E[j].Count && h.E[i].Key < h.E[j].Key)
		})
		hs[p].Near = h
	}
	return hs
}

// HeadReport is what RunHeads measures for one layout.
type HeadReport struct {
	Pages                         int
	Width                         int
	TotalBytes                    int
	BytesPerToken                 float64
	RoundTripOK, MergeOK          bool
	Cover8, InsidePlusTop8Exact   float64
	Saturated                     int
	Route                         map[int]float64 // r -> recall of the true similarity neighbours in the r best pages by head centroid
	BloomFill, BloomFPR, KeysPage float64
	WhatIfBytes1, WhatIfBytes10   float64
}

// MeasureHeads encodes, decodes and queries the page heads of a layout.
func MeasureHeads(sc *Scenario, spec models.HeadSpec, l page.Layout, g *graph.Graph, knn [][]Nbr) HeadReport {
	c := sc.C
	hs := BuildHeads(sc, spec, l, g)
	r := HeadReport{Pages: l.NPages, Width: spec.Width(), Route: map[int]float64{}}
	// encode -> decode round trip, and the merge of all pages vs the whole corpus
	dec := make([]models.Head, len(hs))
	r.RoundTripOK = true
	var buf []byte
	for p, h := range hs {
		buf = spec.Encode(buf[:0], h)
		r.TotalBytes += len(buf)
		d, used, err := spec.Decode(buf)
		if err != nil || used != len(buf) || d.Units() != h.Units() || d.Tokens != h.Tokens || d.Epochs != h.Epochs {
			r.RoundTripOK = false
		}
		dec[p] = d
	}
	r.BytesPerToken = float64(r.TotalBytes) / float64(c.Tokens)
	all := spec.Identity()
	for _, h := range hs {
		spec.Merge(&all, h)
	}
	var tok int64
	for v := 0; v < c.N(); v++ {
		tok += int64(c.End[v] - c.Start[v])
	}
	r.MergeOK = all.Units() == intconv.To[uint64](c.N()) && all.Tokens == tok && all.Epochs.Min == 0 && all.Epochs.Max == int64(c.N()-1)
	// neighbour cover from the decoded heads: share of the cross-page edge weight that the decoded top-K pages carry
	var cross, covered, inside, tot float64
	for u := 0; u < g.N(); u++ {
		to, w := g.Row(int32(u))
		for i, v := range to {
			tot += float64(w[i])
			if l.Page[v] == l.Page[u] {
				inside += float64(w[i])
			} else {
				cross += float64(w[i])
			}
		}
	}
	for _, d := range dec {
		for _, e := range d.Near.E {
			covered += float64(e.Count)
			if e.Count >= 65535 {
				r.Saturated++
			}
		}
	}
	if tot > 0 {
		r.Cover8 = (inside + covered) / tot
	}
	// centroid routing: the true similarity neighbours of 2000 sampled units; pages ranked by cosine to the head centroid
	means := make([][]float32, len(dec))
	for p, d := range dec {
		m := spec.CentAgg().Mean(nil, d.Cent)
		var nrm float64
		for _, x := range m {
			nrm += float64(x) * float64(x)
		}
		if nrm > 0 {
			nrm = 1 / math.Sqrt(nrm)
			for i := range m {
				m[i] *= float32(nrm)
			}
		}
		means[p] = m
	}
	var oldToNew []int32
	if sc.Perm != nil {
		oldToNew = sc.Inv
	}
	newOf := func(old int32) int32 {
		if oldToNew != nil {
			return oldToNew[old]
		}
		return old
	}
	rng := rand.New(rand.NewSource(7)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rs := []int{1, 4, 8, 16}
	hit := map[int]int{}
	tn := 0
	type ps struct {
		p int
		s float32
	}
	for s := 0; s < 2000; s++ {
		u := rng.Intn(c.N())
		if len(knn[u]) == 0 {
			continue
		}
		q := c.Cent[u*Dim : (u+1)*Dim]
		rank := make([]ps, len(means))
		for p, m := range means {
			var dsum float32
			for j := range m {
				dsum += m[j] * q[j]
			}
			rank[p] = ps{p, dsum}
		}
		sort.Slice(rank, func(i, j int) bool { return rank[i].s > rank[j].s })
		top := map[int32]int{}
		for i, x := range rank {
			top[intconv.To[int32](x.p)] = i
		}
		for _, nb := range knn[u] {
			tn++
			pg := l.Page[newOf(nb.ID)]
			for _, rr := range rs {
				if top[pg] < rr {
					hit[rr]++
				}
			}
		}
	}
	for _, rr := range rs {
		r.Route[rr] = float64(hit[rr]) / float64(max(tn, 1))
	}
	// Bloom: fill, false-positive rate on rare terms
	bl := spec.TermAgg()
	var fill, keys float64
	for _, d := range dec {
		fill += bl.Fill(d.Terms)
		_ = d
	}
	r.BloomFill = fill / float64(len(dec))
	distinct := make([]map[uint32]bool, l.NPages)
	for v := 0; v < c.N(); v++ {
		p := l.Page[v]
		if distinct[p] == nil {
			distinct[p] = map[uint32]bool{}
		}
		for _, t := range c.Rare[sc.old(int32(v))] {
			distinct[p][t] = true
		}
	}
	for _, m := range distinct {
		keys += float64(len(m))
	}
	r.KeysPage = keys / float64(len(dec))
	truth := map[uint32]map[int32]bool{} // rare term -> pages truly holding it
	for v := 0; v < c.N(); v++ {
		old := int(sc.old(int32(v)))
		for _, t := range c.Rare[old] {
			if truth[t] == nil {
				truth[t] = map[int32]bool{}
			}
			truth[t][l.Page[v]] = true
		}
	}
	var fp, neg int
	ids := make([]uint32, 0, len(truth))
	for t := range truth {
		ids = append(ids, t)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	for i, t := range ids {
		if i%5 != 0 {
			continue
		}
		for p, d := range dec {
			if truth[t][int32(p)] {
				continue
			}
			neg++
			if bl.Has(d.Terms, termKey(t)) {
				fp++
			}
		}
	}
	r.BloomFPR = float64(fp) / float64(max(neg, 1))
	r.WhatIfBytes1 = r.KeysPage * -math.Log(0.01) / (math.Ln2 * math.Ln2) / 8
	r.WhatIfBytes10 = r.KeysPage * -math.Log(0.10) / (math.Ln2 * math.Ln2) / 8
	return r
}

// RunHeads measures the page heads of the community layout and of the arrival layout, sequential and interleaved.
func RunHeads(w io.Writer, x *Context, queries, interleave int, seed int64) {
	spec := models.DefaultHeadSpec()
	fmt.Fprintf(w, "\n## Page heads (models.HeadSpec layout %d): %d B per page (budget %d), fields:", spec.Layout, spec.Width(), spec.Budget)
	for _, f := range spec.Fields() {
		fmt.Fprintf(w, " %s %d,", f.Name, f.Width)
	}
	fmt.Fprintf(w, " + 1 B layout version\n")
	fmt.Fprintf(w, "\n| arrival | layout | pages | head B | heads total | B/token | encode-decode ok | merge(all pages) = corpus | inside+top-8 page links | saturated counters | centroid routing recall r=1/4/8/16 (random: r/pages) | Bloom: keys/page, fill, FPR |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
	var last HeadReport
	for _, il := range []int{0, interleave} {
		sc := x.Scenario(il, queries, seed)
		g := sc.Relabel(x.HandCSR)
		for _, lay := range []struct {
			name  string
			order []int32
		}{{"arrival", sc.Arrival()}, {"communities", sc.Louvain(g)}} {
			l := page.PackOrder(lay.order, sc.Size, PageBytes)
			r := MeasureHeads(sc, spec, l, g, x.KNN)
			last = r
			fmt.Fprintf(w, "| %s | %s | %d | %d | %d | %.4f | %v | %v | %.2f | %d | %.2f / %.2f / %.2f / %.2f (%.3f / %.3f / %.3f / %.3f) | %.0f, %.2f, %.2f |\n",
				sc.Name, lay.name, r.Pages, r.Width, r.TotalBytes, r.BytesPerToken, r.RoundTripOK, r.MergeOK, r.Cover8, r.Saturated,
				r.Route[1], r.Route[4], r.Route[8], r.Route[16], 1/float64(r.Pages), 4/float64(r.Pages), 8/float64(r.Pages), 16/float64(r.Pages),
				r.KeysPage, r.BloomFill, r.BloomFPR)
		}
	}
	fmt.Fprintf(w, "\nBloom what-if (distinct rare-term keys per page above): a page Bloom filter needs about %.0f B for 1%% and %.0f B for 10%% false positives; the 32 B of the head budget are saturated on 64 KiB pages. Rare-term pruning therefore belongs in the per-term Bloom of the posting segment (design 3.5), not in the page head.\n", last.WhatIfBytes1, last.WhatIfBytes10)
}
