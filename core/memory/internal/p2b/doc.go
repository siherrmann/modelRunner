// Package p2b is the offline harness of phase P2b / memory V2 W3.3 (CPU, no model, nothing wired into the product): it measures the unified
// structure mathematics against the prototypes it is meant to replace.
//
//   - corpus.go    feeds a repository tree into the emergent memory once (units, centroids, rare terms) and caches the result
//   - affgraph.go  replays the linking of emergent.Memory.linkUnit into a 4-channel affinity.Graph (seq, sim, ref, use)
//   - pages.go     community layouts (Louvain) vs arrival vs provenance on the page simulator, sequential and interleaved
//   - heads.go     page heads (models.HeadSpec) of a layout: size, neighbour cover, centroid routing, Bloom
//   - overview.go  source heads from gpuer/core/agg monoids and the answerability of the 150 fixture questions (vs layer, the structure prototype)
//   - uselog.go    pseudo use log from the fixture questions and the learned combiner (SMOKE TEST only)
//
// Imports: standard library, gpuer, models, store (corpus feed only), the sibling prototype layer and eval/accept (fixture truth).
package p2b
