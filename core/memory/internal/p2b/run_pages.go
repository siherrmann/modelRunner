package p2b

import (
	"fmt"
	"io"
	"time"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Context bundles one corpus with the hand-weight graph and cached scenarios.
type Context struct {
	C       *Corpus
	Spec    models.AffinitySpec
	KNN     [][]Nbr
	Hand    *affinity.Graph // seq+sim+ref with the hand weights (use not recorded): the system graph
	HandCSR *graph.Graph
	scen    map[string]*Scenario
}

// NewContext builds the hand-weight graph of a corpus.
func NewContext(c *Corpus, spec models.AffinitySpec, knn [][]Nbr) *Context {
	h := BuildAffinity(c, spec, knn, AllChannels, nil)
	return &Context{C: c, Spec: spec, KNN: knn, Hand: h, HandCSR: h.Snapshot().CSR(), scen: map[string]*Scenario{}}
}

// Scenario returns (and caches) the sequential (interleave 0) or interleaved scenario.
func (x *Context) Scenario(interleave, queries int, seed int64) *Scenario {
	key := fmt.Sprintf("%d/%d/%d", interleave, queries, seed)
	if s, ok := x.scen[key]; ok {
		return s
	}
	t0 := time.Now()
	s := NewScenario(x.C, x.HandCSR, interleave, queries, seed)
	fmt.Printf("scenario %s: workload of %d queries in %.1fs\n", s.Name, queries, time.Since(t0).Seconds())
	x.scen[key] = s
	return s
}

// Variant builds the Louvain layout of a graph variant (channel subset with hand weights) on a scenario.
func (x *Context) Variant(sc *Scenario, name string, g *graph.Graph) Result {
	return sc.Pack(name, sc.Louvain(sc.Relabel(g)))
}

// RunPages measures the layouts of the hand-weight 4-channel affinity graph: arrival, provenance, communities, and the hybrids; sequential and
// interleaved. It evaluates acceptance (b) of design 4.5.
func RunPages(w io.Writer, x *Context, queries, interleave int, seed int64) {
	fmt.Fprintf(w, "\n## Pages per request, hand-weight affinity (seq 1, sim 0.6, ref 0.5, use 0; MaxDeg 32), 64 KiB pages\n")
	var seqRes, intRes []Result
	for _, il := range []int{0, interleave} {
		sc := x.Scenario(il, queries, seed)
		g := sc.Relabel(x.HandCSR)
		rs := []Result{
			sc.Pack("arrival", sc.Arrival()),
			sc.Pack("random", sc.Random()),
			sc.Pack("provenance (source, position)", sc.Provenance()),
			sc.Pack("communities (Louvain dendrogram), 4-channel hand", sc.Louvain(g)),
			sc.Pack("provenance(dir) + communities", sc.ProvLouvain(g, 0)),
			sc.Pack("provenance(2 segments) + communities", sc.ProvLouvain(g, 2)),
		}
		Table(w, fmt.Sprintf("### %s arrival (%d nodes, %d queries)", sc.Name, x.C.N(), queries), rs)
		if il == 0 {
			seqRes = rs
		} else {
			intRes = rs
		}
	}
	arrSeq, comSeq := seqRes[0], seqRes[3]
	arrInt, comInt := intRes[0], intRes[3]
	fmt.Fprintf(w, "\nAcceptance (b), this run: communities sequential %.2f pages/q (mean) vs 13.6 -> %s; interleaved %.2f vs 0.85 x arrival %.2f = %.2f -> %s\n",
		comSeq.Mean, passFail(comSeq.Mean <= 13.6), comInt.Mean, arrInt.Mean, 0.85*arrInt.Mean, passFail(comInt.Mean <= 0.85*arrInt.Mean))
	fmt.Fprintf(w, "Same-corpus reference: arrival sequential %.2f (communities %+.1f%%), arrival interleaved %.2f (communities %+.1f%%)\n",
		arrSeq.Mean, 100*(comSeq.Mean/arrSeq.Mean-1), arrInt.Mean, 100*(comInt.Mean/arrInt.Mean-1))
}

func passFail(ok bool) string {
	if ok {
		return "PASS"
	}
	return "FAIL"
}
