// blockeval compares block retrieval strategies on real corpora without a model: plain BM25 (what the endless runtime uses),
// the emergent BlockIndex (content-driven units, learned untyped edges, spreading activation), and their fusion. Blocks are fixed
// pieces of N emergent tokens (the stand-in for the 128-token blocks of the store). Ground truth comes from go/ast (code questions)
// and from the section structure of the markdown files (document questions); it is never given to the index.
package main

import (
	"flag"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"

	"github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

var (
	blockToks = flag.Int("block", 100, "emergent tokens per block")
	repo      = flag.String("repo", ".", "a directory inside the modelrunner repository: its core/memory is the code corpus, its documents the markdown corpus")
	idfPow    = flag.Float64("idfpow", 1, "exponent of the idf weight of a query term")
	maxFiles  = flag.Int("files", 0, "max Go files")
	perKind   = flag.Int("perkind", 8, "questions per kind")
	scanAll   = flag.Int("scanall", 0, "structure scan policy: unit pages (128 units each) scanned exactly (0 = default)")
	linkPages = flag.Int("linkpages", 0, "pages scanned for the similarity edges of a new unit beyond scanall (0 = default)")
	surCap    = flag.Int("surprisecap", 0, "bigram table capacity of the surprise model (0 = default)")
	qryPages  = flag.Int("querypages", 0, "pages scanned for the seeds of a question beyond scanall (0 = default)")
	showMap   = flag.Bool("map", false, "print the map of the emergent structure of every corpus")
	what      = flag.String("run", "code,docs", "code,docs")
)

type bm25 struct {
	post   map[string][]posting
	dl     []int
	avg    float64
	nBlock int
}
type posting struct{ b, tf int }

func newBM25(blocks [][]string) *bm25 {
	x := &bm25{post: map[string][]posting{}, nBlock: len(blocks)}
	tot := 0
	for i, bl := range blocks {
		tf := map[string]int{}
		for _, t := range bl {
			tf[strings.ToLower(t)]++
		}
		for t, c := range tf {
			x.post[t] = append(x.post[t], posting{i, c})
		}
		x.dl = append(x.dl, len(bl))
		tot += len(bl)
	}
	x.avg = float64(tot) / float64(len(blocks))
	return x
}

func (x *bm25) search(q string, k int) []int {
	acc := map[int]float64{}
	seen := map[string]bool{}
	for _, t := range store.Tokenize(q) {
		t = strings.ToLower(t)
		if seen[t] {
			continue
		}
		seen[t] = true
		ps := x.post[t]
		df := float64(len(ps))
		if df == 0 || (x.nBlock > 20 && df > 0.3*float64(x.nBlock)) {
			continue
		}
		idf := math.Log(1 + (float64(x.nBlock)-df+0.5)/(df+0.5))
		for _, p := range ps {
			tf := float64(p.tf)
			acc[p.b] += math.Pow(idf, *idfPow) * tf * 2.2 / (tf + 1.2*(0.25+0.75*float64(x.dl[p.b])/x.avg))
		}
	}
	type kv struct {
		b int
		s float64
	}
	var l []kv
	for b, s := range acc {
		l = append(l, kv{b, s})
	}
	sort.Slice(l, func(i, j int) bool { return l[i].s > l[j].s || l[i].s == l[j].s && l[i].b < l[j].b })
	var out []int
	for i := 0; i < len(l) && i < k; i++ {
		out = append(out, l[i].b)
	}
	return out
}

type corpus struct {
	name   string
	text   string
	spans  []models.Span
	qs     []eval.CodeQuestion
	blocks [][]string
}

func (c *corpus) blockOf(tok int) int { return tok / *blockToks }

func (c *corpus) build() {
	n := len(c.spans)
	for a := 0; a < n; a += *blockToks {
		b := min(a+*blockToks, n)
		var bl []string
		for _, sp := range c.spans[a:b] {
			bl = append(bl, c.text[sp.Start:sp.End])
		}
		c.blocks = append(c.blocks, bl)
	}
}

func (c *corpus) blockText(i int) string {
	a, b := i**blockToks, min((i+1)**blockToks, len(c.spans))
	return c.text[c.spans[a].Start:c.spans[b-1].End]
}

type agg struct{ any, all, cov float64 }

func main() {
	flag.Parse()
	root, err := eval.RepoRoot(*repo)
	if err != nil {
		panic(err)
	}
	if strings.Contains(*what, "diary") {
		diaryGroups()
	}
	var cs []*corpus
	if strings.Contains(*what, "code") {
		cp, err := eval.LoadGoRepo(filepath.Join(root, "core", "memory"), map[string]bool{"vendor": true, "testdata": true}, *maxFiles)
		if err != nil {
			panic(err)
		}
		cs = append(cs, &corpus{name: "code", text: cp.Text, spans: cp.Spans, qs: eval.CodeQuestions(cp, *perKind, 7)})
	}
	if strings.Contains(*what, "docs") {
		cs = append(cs, docsCorpus(root))
	}
	ks := []int{1, 3, 8}
	for _, c := range cs {
		c.build()
		t0 := time.Now()
		scfg := store.DefaultStructConfig()
		if *scanAll > 0 {
			scfg.ScanAll = *scanAll
		}
		if *linkPages > 0 {
			scfg.LinkPages = *linkPages
		}
		if *qryPages > 0 {
			scfg.QueryPages = *qryPages
		}
		if *surCap > 0 {
			scfg.Seg.SurpriseCap = *surCap
		}
		m := store.NewStructure(vec.NewHashEmbedder(64), scfg)
		pm := store.NewRAMMemory(m)
		w := pm.AcquireWriter()
		b := w.Begin(0)
		for i := range c.blocks {
			b.Block(models.Ref(i), c.blockText(i))
		}
		if _, err := b.Commit(); err != nil {
			panic(err)
		}
		w.Close()
		snap := pm.Snapshot(store.SnapOpts{Settle: true})
		if *showMap {
			printMap(c.name, pm)
		}
		fmt.Printf("== %s: %d tokens, %d blocks, %d questions; emergent: %d units, %d communities, built in %v\n", c.name, len(c.spans), len(c.blocks), len(c.qs),
			m.NumUnits(), len(m.Communities()), time.Since(t0).Round(time.Millisecond))
		lex := newBM25(c.blocks)
		methods := []string{"bm25", "emergent", "fusion"}
		res := map[string]map[string]*[3]agg{} // kind -> method -> agg per k
		count := map[string]int{}
		for _, q := range c.qs {
			count[q.Kind]++
			if res[q.Kind] == nil {
				res[q.Kind] = map[string]*[3]agg{}
			}
			var emHits []int
			for _, h := range snap.Query(q.Text, 32) {
				emHits = append(emHits, intconv.To[int](h.Key))
			}
			lx := lex.search(q.Text, 32)
			fu := rrf(lx, emHits, 10)
			for mi, lst := range [][]int{lx, emHits, fu} {
				a := res[q.Kind][methods[mi]]
				if a == nil {
					a = &[3]agg{}
					res[q.Kind][methods[mi]] = a
				}
				for ki, k := range ks {
					top := map[int]bool{}
					for i := 0; i < len(lst) && i < k; i++ {
						top[lst[i]] = true
					}
					got := 0 // target ranges (declarations, sections) with at least one retrieved block inside
					for _, r := range q.Targets {
						for b := c.blockOf(r.A); b <= c.blockOf(max(r.A, r.B-1)); b++ {
							if top[b] {
								got++
								break
							}
						}
					}
					if got > 0 {
						a[ki].any++
					}
					if got == len(q.Targets) {
						a[ki].all++
					}
					a[ki].cov += float64(got) / float64(len(q.Targets))
				}
			}
		}
		var kinds []string
		for k := range res {
			kinds = append(kinds, k)
		}
		sort.Strings(kinds)
		fmt.Printf("| kind (n) | method | any-hit@1/3/8 | all-hit@1/3/8 | range recall@1/3/8 |\n|---|---|---|---|---|\n")
		for _, kind := range kinds {
			n := float64(count[kind])
			for _, mth := range methods {
				a := res[kind][mth]
				fmt.Printf("| %s (%d) | %s | %.2f/%.2f/%.2f | %.2f/%.2f/%.2f | %.2f/%.2f/%.2f |\n", kind, count[kind], mth,
					a[0].any/n, a[1].any/n, a[2].any/n, a[0].all/n, a[1].all/n, a[2].all/n, a[0].cov/n, a[1].cov/n, a[2].cov/n)
			}
		}
	}
}

// rrf fuses two ranked lists by reciprocal rank (k damps the head).
func rrf(a, b []int, k float64) []int {
	sc := map[int]float64{}
	for i, x := range a {
		sc[x] += 1 / (k + float64(i))
	}
	for i, x := range b {
		sc[x] += 1 / (k + float64(i))
	}
	var out []int
	for x := range sc {
		out = append(out, x)
	}
	sort.Slice(out, func(i, j int) bool { return sc[out[i]] > sc[out[j]] || sc[out[i]] == sc[out[j]] && out[i] < out[j] })
	return out
}
