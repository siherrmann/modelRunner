package p2b

import (
	"fmt"
	"io"
	"math"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func (x *Context) variantGraph(ch Channels, use []Pair, w *affinity.Weights) *graph.Graph {
	g := BuildAffinity(x.C, x.Spec, x.KNN, ch, use)
	if w != nil {
		g.SetWeights(*w)
	}
	return g.Snapshot().CSR()
}

// splitLog divides the pseudo log in two disjoint halves: A builds the use channel, B supplies the labels of the combiner fit.
func splitLog(log []CoRetrieval) (a, b []CoRetrieval) {
	for i, cr := range log {
		if i%2 == 0 {
			a = append(a, cr)
		} else {
			b = append(b, cr)
		}
	}
	return
}

// RunAblate measures one-channel-at-a-time ablations (single channel, leave one out) of the hand-weight graph, provenance-only vs provenance+affinity,
// and the use channel from the pseudo log with a fixed hand weight (smoke test).
func RunAblate(w io.Writer, x *Context, fix string, queries, interleave int, seed int64) {
	fmt.Fprintf(w, "\n## Channel ablations (Louvain dendrogram layout of the graph built from the listed channels, hand weights; workload = full hand graph)\n")
	type variant struct {
		name string
		ch   Channels
	}
	vs := []variant{
		{"seq+sim+ref (all three recorded channels)", Channels{true, true, true, false}},
		{"seq only", Channels{true, false, false, false}},
		{"sim only", Channels{false, true, false, false}},
		{"ref only", Channels{false, false, true, false}},
		{"sim+ref (no seq)", Channels{false, true, true, false}},
		{"seq+ref (no sim)", Channels{true, false, true, false}},
		{"seq+sim (no ref)", Channels{true, true, false, false}},
	}
	for _, il := range []int{0, interleave} {
		sc := x.Scenario(il, queries, seed)
		var rs []Result
		rs = append(rs, sc.Pack("arrival", sc.Arrival()), sc.Pack("provenance (source, position)", sc.Provenance()))
		for _, v := range vs {
			rs = append(rs, x.Variant(sc, "communities: "+v.name, x.variantGraph(v.ch, nil, nil)))
		}
		g := sc.Relabel(x.HandCSR)
		rs = append(rs, sc.Pack("provenance(dir) + communities(all)", sc.ProvLouvain(g, 0)))
		Table(w, fmt.Sprintf("### %s arrival", sc.Name), rs)
	}

	qs, err := LoadQuestions(fix)
	if err != nil {
		fmt.Fprintf(w, "\nuse channel: fixture unreadable: %v\n", err)
		return
	}
	log := PseudoUseLog(x.C, qs, 8)
	la, _ := splitLog(log)
	grounded := 0
	for _, cr := range log {
		if cr.Grounded {
			grounded++
		}
	}
	pa := Pairs(la)
	fmt.Fprintf(w, "\n### use channel, SMOKE TEST on a pseudo log (NOT usage data): %d of %d fixture questions give a co-retrieval of 8 units (lexical retriever), %d grounded; half A (%d questions, %d unit pairs) builds the use channel\n", len(log), len(qs), grounded, len(la), len(pa))
	wUse := affinity.Weights{Names: x.Spec.Names, W: []float64{x.Spec.Hand[0], x.Spec.Hand[1], x.Spec.Hand[2], 0.5}}
	allUse := Channels{true, true, true, true}
	for _, il := range []int{0, interleave} {
		sc := x.Scenario(il, queries, seed)
		rs := []Result{
			x.Variant(sc, "communities: seq+sim+ref (w_use 0, today)", x.variantGraph(AllChannels, nil, nil)),
			x.Variant(sc, "communities: seq+sim+ref+use, w_use 0.5 hand", x.variantGraph(allUse, pa, &wUse)),
			x.Variant(sc, "communities: use only (w_use 1)", x.variantGraph(Channels{false, false, false, true}, pa, &affinity.Weights{Names: x.Spec.Names, W: []float64{0, 0, 0, 1}})),
		}
		Table(w, fmt.Sprintf("#### %s arrival", sc.Name), rs)
	}
	fmt.Fprintf(w, "\nCaveat: the workload is drawn on the hand graph WITHOUT use edges, so a use channel can only cost or tie here; the real benefit of use is co-retrieval locality of the real query log (W6), which this pseudo log does not represent.\n")
}

// RunLearn calibrates the combiner (L2, lr) and compares learned with hand weights as a measured value.
func RunLearn(w io.Writer, x *Context, fix string, queries, interleave int, seed int64) {
	fmt.Fprintf(w, "\n## Combiner calibration and learned vs hand weights (affinity.Combiner, prior = hand weights (1, 0.6, 0.5, 0))\n")
	qs, err := LoadQuestions(fix)
	if err != nil {
		fmt.Fprintf(w, "fixture unreadable: %v\n", err)
		return
	}
	log := PseudoUseLog(x.C, qs, 8)
	la, lb := splitLog(log)
	allUse := Channels{true, true, true, true}
	gu := BuildAffinity(x.C, x.Spec, x.KNN, allUse, Pairs(la))
	view := gu.Snapshot()
	train := Samples(view, lb, seed)
	fmt.Fprintf(w, "samples from half B: %d (balanced positives = co-retrieved grounded pairs, negatives = sampled graph edges); X from the graph with the use channel of half A\n", len(train))

	// no-signal batches: the same X, labels independent of X (a fair coin from a hash of the sample index)
	noSig := make([]affinity.Sample, len(train))
	for i, s := range train {
		noSig[i] = affinity.Sample{X: s.X, Y: float32((uint32(i) * 2654435761 >> 13) & 1)}
	}
	fmt.Fprintf(w, "\n| L2 | lr | no-signal max drift (60 passes x batches of 64) | signal: final log loss (train) | signal: max drift | learned W (seq, sim, ref, use) |\n|---|---|---|---|---|---|\n")
	type cell struct {
		l2, lr, drift, loss, sdrift float64
		w                           []float64
	}
	var cells []cell
	for _, l2 := range []float64{0, 0.05, 0.3, 1, 3} {
		for _, lr := range []float64{0.02, 0.05, 0.1} {
			c0 := affinity.NewCombiner(x.Spec.Names, x.Spec.Hand, l2)
			fit(c0, noSig, lr, 60)
			c1 := affinity.NewCombiner(x.Spec.Names, x.Spec.Hand, l2)
			loss := fit(c1, train, lr, 60)
			cells = append(cells, cell{l2, lr, maxDrift(c0), loss, maxDrift(c1), append([]float64(nil), c1.W...)})
			fmt.Fprintf(w, "| %.2f | %.2f | %.3f | %.4f | %.3f | %.2f, %.2f, %.2f, %.2f |\n", l2, lr, maxDrift(c0), loss, maxDrift(c1), c1.W[0], c1.W[1], c1.W[2], c1.W[3])
		}
	}
	// pick: the smallest no-signal drift <= 0.2 with the lowest loss
	best := -1
	for i, c := range cells {
		if c.drift <= 0.2 && (best < 0 || c.loss < cells[best].loss) {
			best = i
		}
	}
	if best < 0 {
		fmt.Fprintf(w, "\nNo (L2, lr) of the grid keeps the no-signal drift <= 0.2.\n")
		return
	}
	c := cells[best]
	fmt.Fprintf(w, "\nSelected: L2 %.2f, lr %.2f (no-signal drift %.3f <= 0.2, lowest loss %.4f among those). Default in models.DefaultAffinity: L2 %.2f, lr %.2f.\n", c.l2, c.lr, c.drift, c.loss, x.Spec.L2, x.Spec.LR)

	cm := affinity.NewCombiner(x.Spec.Names, x.Spec.Hand, x.Spec.L2)
	fit(cm, train, x.Spec.LR, 60)
	lw := cm.Weights()
	fmt.Fprintf(w, "Learned weights with the defaults: W = (%.3f, %.3f, %.3f, %.3f), B %.3f, version %d\n", cm.W[0], cm.W[1], cm.W[2], cm.W[3], cm.B, lw.Version)
	for _, il := range []int{0, interleave} {
		sc := x.Scenario(il, queries, seed)
		rs := []Result{
			x.Variant(sc, "communities: hand weights (1, 0.6, 0.5, 0)", x.variantGraph(allUse, Pairs(la), &affinity.Weights{Names: x.Spec.Names, W: x.Spec.Hand})),
			x.Variant(sc, fmt.Sprintf("communities: learned (%.2f, %.2f, %.2f, %.2f)", cm.W[0], cm.W[1], cm.W[2], cm.W[3]), x.variantGraph(allUse, Pairs(la), &lw)),
		}
		Table(w, fmt.Sprintf("### %s arrival, learned vs hand (pseudo log: smoke test only)", sc.Name), rs)
	}
	fmt.Fprintf(w, "\nThe learned-over-hand gain is a measured value, not a requirement (design 3B.6 b). With a pseudo log it carries no claim about real usage.\n")
}

func fit(c *affinity.Combiner, s []affinity.Sample, lr float64, passes int) float64 {
	var loss float64
	for p := 0; p < passes; p++ {
		var sum float64
		var n int
		for i := 0; i < len(s); i += 64 {
			b := s[i:min(i+64, len(s))]
			sum += c.Fit(b, lr) * float64(len(b))
			n += len(b)
		}
		loss = sum / float64(max(n, 1))
	}
	return loss
}

func maxDrift(c *affinity.Combiner) float64 {
	var d float64
	for k := range c.W {
		d = math.Max(d, math.Abs(c.W[k]-c.Prior[k]))
	}
	return d
}

var _ = models.AffSeq
