// p2b is the offline harness of memory V2 W3.3 (see package p2b): hand-weight 4-channel affinity, communities -> pages, page heads, source heads and
// the answerability of the R2 fixture questions. CPU only, no model. Modes: pages, ablate, heads, answer, learn, all.
package main

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"time"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/modelrunner/core/memory/internal/p2b"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func main() {
	mode := flag.String("mode", "all", "pages|ablate|heads|answer|learn|all")
	root := flag.String("root", ".", "tree fed into the memory (pages/heads/ablate/learn)")
	maxMB := flag.Int("max-mb", 6, "corpus byte cap in MB")
	cache := flag.String("cache", "", "corpus cache file (gob)")
	queries := flag.Int("queries", 5000, "workload queries")
	inter := flag.Int("interleave", 40, "active sources of the interleaved scenario")
	procs := flag.Int("procs", 12, "GOMAXPROCS")
	fix := flag.String("fixture", "", "question fixture (required for answer, ablate, learn and all)")
	ansRoot := flag.String("answer-root", ".", "a directory inside the modelrunner repository, the answerability corpus (structlayer sources)")
	seed := flag.Int64("seed", 1, "seed")
	est := flag.Int("est", 0, "ranking of Bloom-only candidates: 0 constant 0.5, 1 D/2, 2 D")
	flag.Parse()
	if *fix == "" && *mode != "pages" && *mode != "heads" {
		fmt.Fprintln(os.Stderr, "p2b: -fixture is required for mode", *mode)
		os.Exit(2)
	}
	p2b.EstMode = *est
	runtime.GOMAXPROCS(*procs)
	graph.Workers = *procs
	out := os.Stdout
	t0 := time.Now()
	if *mode == "answer" || *mode == "all" {
		p2b.RunAnswer(out, *ansRoot, *fix, *seed)
		if *mode == "answer" {
			return
		}
	}
	c := p2b.Open(*root, *maxMB, *cache)
	fmt.Fprintf(out, "corpus: root %s, %d files, %.1f MB, %d tokens, %d units, feed %.1fs\n", c.Root, c.NFiles, float64(c.Bytes)/(1<<20), c.Tokens, c.N(), c.FeedSecs)
	spec := models.DefaultAffinity()
	knn := c.KNN(spec.KNN, spec.MinSim)
	fmt.Fprintf(out, "knn done %.1fs\n", time.Since(t0).Seconds())
	ctx := p2b.NewContext(c, spec, knn)
	d, rows, agree := p2b.NeighbourEquality(c, ctx.Hand.Snapshot())
	fmt.Fprintf(out, "replay vs emergent Dyn graph: %d of %d rows differ in their neighbour set, %.4f of the directed entries agree (emergent %d entries, replay %d)\n", d, rows, agree, c.EmEdges, ctx.Hand.Edges())
	switch *mode {
	case "pages":
		p2b.RunPages(out, ctx, *queries, *inter, *seed)
	case "ablate":
		p2b.RunAblate(out, ctx, *fix, *queries, *inter, *seed)
	case "heads":
		p2b.RunHeads(out, ctx, *queries, *inter, *seed)
	case "learn":
		p2b.RunLearn(out, ctx, *fix, *queries, *inter, *seed)
	case "all":
		p2b.RunPages(out, ctx, *queries, *inter, *seed)
		p2b.RunAblate(out, ctx, *fix, *queries, *inter, *seed)
		p2b.RunHeads(out, ctx, *queries, *inter, *seed)
		p2b.RunLearn(out, ctx, *fix, *queries, *inter, *seed)
	}
	fmt.Fprintf(out, "\nelapsed %.1fs\n", time.Since(t0).Seconds())
}
