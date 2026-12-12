package llm

import gengine "github.com/siherrmann/gpuer/core/engine"

// streamPlan maps the pieces of a layered forward pass onto the weights they read and onto the staging ring that
// brings those weights in. For most architectures a piece IS a layer and the plan is the identity; a looped stack
// (Inkling 2) visits a layer once per pass, so several pieces read the same weights and the cold pieces are not a
// contiguous tail of the pass. Everything the streamer indexes comes from here:
//
//	layer   the weights a piece reads -- what the cold store is read by and the residency decided from
//	cold    whether those weights have to be staged for this call at all
//	rank    how many cold pieces come before this one -- the staging slot and the read-ahead distance
//	cache   which per-call VRAM buffer holds the piece's weights, keyed by LAYER so the second and third
//	        visit of a looped layer reuse the copy the first visit left behind
type streamPlan struct {
	layerOf  []int // piece -> weight layer
	rankOf   []int // piece -> rank among the cold pieces, -1 when the layer is resident
	cacheOf  []int // piece -> index into the call's cold-layer cache, -1 when resident
	coldSeq  []int // the cold pieces, in pass order
	resident int   // layers [0, resident) are in VRAM for the whole call
}

// newStreamPlan reads the plan off a layered build: numResident is the residence plan's resident layer count.
func newStreamPlan(lp gengine.LayeredPrograms, numResident int) streamPlan {
	n := len(lp.Layers)
	p := streamPlan{
		layerOf:  make([]int, n),
		rankOf:   make([]int, n),
		cacheOf:  make([]int, n),
		resident: numResident,
	}
	for i := 0; i < n; i++ {
		wl := lp.WeightLayer(i)
		p.layerOf[i] = wl
		if wl < numResident {
			p.rankOf[i], p.cacheOf[i] = -1, -1
			continue
		}
		p.rankOf[i] = len(p.coldSeq)
		p.cacheOf[i] = wl - numResident
		p.coldSeq = append(p.coldSeq, i)
	}
	return p
}

// layer is the weight layer piece i reads.
func (p streamPlan) layer(i int) int { return p.layerOf[i] }

// cold reports whether piece i's weights have to be staged.
func (p streamPlan) cold(i int) bool { return p.rankOf[i] >= 0 }

// rank is piece i's position among the cold pieces, or -1.
func (p streamPlan) rank(i int) int { return p.rankOf[i] }

// cache is the index of piece i's buffer in the call's cold-layer cache, or -1.
func (p streamPlan) cache(i int) int { return p.cacheOf[i] }

// coldAt is the piece of cold rank r, or -1 past the end: what the read-ahead stages next.
func (p streamPlan) coldAt(r int) int {
	if r < 0 || r >= len(p.coldSeq) {
		return -1
	}
	return p.coldSeq[r]
}

// numCold is how many pieces of the pass have to be staged.
func (p streamPlan) numCold() int { return len(p.coldSeq) }
