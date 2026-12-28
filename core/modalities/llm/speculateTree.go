package llm

// Tree verification for speculative decoding: a proposer that can offer a draft
// TREE (several continuations at once, sharing prefixes) instead of one chain.
//
// A verify tile for a tree has slot 0 = the row's confirmed last token and slot
// i+1 = tree node i (parent before child, see gpuer/core/spec/tree). Attention for
// slot s sees the whole cached prefix plus exactly its ancestors in the tile; the
// RoPE position of a node is base+depth; each node's K/V lands in its own scratch
// slot base+1+i and the accepted path is compacted into base+1.. afterwards. The
// runner uses the tree only when the call and the driver support it
// (treeVerifyOK); every other case uses the chain draft().

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/spec/draftindex"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// treeProposer is implemented by proposers that can draft a tree.
type treeProposer interface {
	proposer
	// draftTree returns a draft tree of at most maxNodes nodes (the confirmed
	// last token is the implicit root), or nil when it has nothing to offer.
	draftTree(last int32, maxNodes int) *tree.Tree
}

// treeNodeCap is the most draft nodes a verify tile carries (slot 0 is the root); the
// ancestor mask of a slot is two 32-bit words.
const treeNodeCap = 31

// treeFlatRows is how many activation rows the small-batch matrix-unit GEMV kernels
// (gemvw) take in one pass: a verify tile of up to this many rows costs about as much
// as one token, a wider one falls back to a ~4x slower path.
const treeFlatRows = 16

// treeCapFor is the widest tree (in nodes) a batch of B rows verifies: B rows x tile
// stays within treeFlatRows. 0 = no trees (fewer than 3 nodes would not pay).
func treeCapFor(B int) int {
	if B < 1 {
		return 0
	}
	c := min(treeNodeCap, treeFlatRows/B-1)
	if c < 3 {
		return 0
	}
	return c
}

// treeTileNodes rounds a node count up to one of a few tile widths (each width is a
// separate compiled program, so the set is kept small), never beyond cap.
func treeTileNodes(maxNodes, cap int) int {
	for _, w := range [...]int{2, 4, 8, 15, 23, 31} {
		if maxNodes <= w {
			return min(w, cap)
		}
	}
	return cap
}

// chainTree wraps a chain draft as a tree.
func chainTree(d []int32) *tree.Tree {
	t := &tree.Tree{Nodes: make([]tree.Node, len(d))}
	for i, tok := range d {
		t.Nodes[i] = tree.Node{Token: tok, Parent: int32(i - 1), Weight: 1}
	}
	return t
}

// isChain reports whether every node's parent is the node before it.
func isChain(t *tree.Tree) bool {
	for i, nd := range t.Nodes {
		if nd.Parent != int32(i-1) {
			return false
		}
	}
	return true
}

// treeTileLayout is the per-row-position input of a tree verify tile: the arrays the
// tree-aware attention and KV-store kernels read from the sequence-position buffer,
// five consecutive blocks of cnt int32: position (RoPE), KV slot, ancestor mask of
// the tile slots 0..31, mask of slots 32..63 and the tile's first slot.
type treeTileLayout []int32

// fillRow writes the T tile positions of one row: the confirmed token last at
// position base (slot 0), then t's nodes (slot i+1 = node i, position base+depth, KV
// slot base+i+1), then padding slots that repeat the root. It also fills tok.
func (l treeTileLayout) fillRow(cnt, row, T int, base int32, last int32, t *tree.Tree, tok []int32) {
	depth := make([]int32, T)
	lo := make([]uint32, T)
	hi := make([]uint32, T)
	set := func(r, c int) {
		if c < 32 {
			lo[r] |= 1 << uint(c)
		} else {
			hi[r] |= 1 << uint(c-32)
		}
	}
	set(0, 0)
	n := min(t.Len(), T-1)
	for i := 0; i < n; i++ {
		r := i + 1
		p := int(t.Nodes[i].Parent) + 1
		depth[r] = depth[p] + 1
		lo[r], hi[r] = lo[p], hi[p]
		set(r, r)
	}
	for k := 0; k < T; k++ {
		i := row*T + k
		switch {
		case k == 0:
			tok[i] = last
		case k <= n:
			tok[i] = t.Nodes[k-1].Token
		default: // padding: the root again, which rewrites its own K/V
			tok[i] = last
			depth[k], lo[k], hi[k] = 0, 1, 0
		}
		slot := base + int32(k)
		if k > n {
			slot = base
		}
		l[i] = base + depth[k]
		l[cnt+i] = slot
		l[2*cnt+i] = intconv.Wrap[int32](lo[k])
		l[3*cnt+i] = intconv.Wrap[int32](hi[k])
		l[4*cnt+i] = base
	}
}

// kvRegion is one K or V plane of one layer in a sequence's KV block, as
// kv_tree_compact_kernel addresses it.
type kvRegion struct{ off, nKV, hd, slots, ring int64 }

// treeKVRegions lists every KV plane of a layout (K then V of each layer that has KV).
// shape gives a layer's real KV head count and head dim as the graph addresses it (the
// layout may reserve more room than a layer uses).
func treeKVRegions(l kvlayout.Layout, shape func(layer int) (nKV, hd int)) []kvRegion {
	var out []kvRegion
	for j := range l.KOffsets {
		if !l.Has(j) {
			continue
		}
		nKV, hd := l.HeadsOf[j], l.DimOf[j]
		if shape != nil {
			nKV, hd = shape(j)
		}
		for _, off := range [2]uint64{l.KOffsets[j], l.TotalKFloats + l.KOffsets[j]} {
			out = append(out, kvRegion{intconv.To[int64](off), int64(nKV), int64(hd), int64(l.SlotsOf[j]), int64(l.RingOf(j))})
		}
	}
	return out
}

// treePathMoves appends to dst (one row of kv_tree_compact_kernel's move list: count,
// then (src slot, dst slot) pairs) the moves that bring the accepted path's K/V
// from their scratch slots base+1+node to base+1+j. dst is reused.
func treePathMoves(dst []int32, base int32, accepted []int) []int32 {
	dst = append(dst[:0], 0)
	cnt := int32(0)
	for j, nd := range accepted {
		if src, d := base+1+intconv.To[int32](nd), base+1+int32(j); src != d {
			dst = append(dst, src, d)
			cnt++
		}
	}
	dst[0] = cnt
	return dst
}

// treeAcceptGreedy verifies t against the model's argmax choice per slot
// (choice[0] after the root, choice[i+1] after node i). It returns the accepted node
// indices in path order and the bonus token.
func treeAcceptGreedy(t *tree.Tree, choice []int32) (accepted []int, bonus int32) {
	return t.AcceptGreedy(choice)
}

// treeCompactor is the math-engine capability that moves an accepted tree path to
// contiguous KV slots (gpuer/platform/gpubase MathEngineBase.KVTreeCompact).
type treeCompactor interface {
	KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error
}

// treeTokens lists a tree's node tokens in node order.
func treeTokens(t *tree.Tree) []int32 {
	out := make([]int32, t.Len())
	for i := range t.Nodes {
		out[i] = t.Nodes[i].Token
	}
	return out
}

// scoreTree re-weights a count-weighted draft tree with the estimated chance that each
// node's whole path is accepted: rel for the first token times its share of its
// siblings' weight, then deep times the share for every further level. Scores only fall
// along a path. The result has the same shape as t.
func scoreTree(t *tree.Tree, rel, deep float64) *tree.Tree {
	out := &tree.Tree{Nodes: make([]tree.Node, t.Len())}
	if t.Len() == 0 {
		return out
	}
	sib := make([]float64, t.Len()+1)
	for _, nd := range t.Nodes {
		sib[nd.Parent+1] += float64(nd.Weight)
	}
	p := make([]float64, t.Len())
	for i, nd := range t.Nodes {
		share := 1.0
		if s := sib[nd.Parent+1]; s > 0 {
			share = float64(nd.Weight) / s
		}
		pp, f := 1.0, deep
		if nd.Parent >= 0 {
			pp = p[nd.Parent]
		} else {
			f = rel
		}
		p[i] = pp * share * f
		out.Nodes[i] = tree.Node{Token: nd.Token, Parent: nd.Parent, Weight: float32(p[i])}
	}
	return out
}

// selectTree keeps the best budget nodes of a scored tree whose score is at least minP
// (their ancestors always qualify, scores only fall along a path). The expected number
// of accepted tokens is the sum of the scores; a verify tile is assumed to cost ~1.4 single-token
// passes, so a draft not expected to gain minGain tokens is not worth running (empty). What a tile really costs on this
// model and context is kept by the specLedger (speculateCost.go), which stops widths that do not pay.
func selectTree(t *tree.Tree, minP float64, budget int) *tree.Tree {
	out := &tree.Tree{}
	remap := make([]int32, t.Len())
	for i, nd := range t.Nodes {
		remap[i] = -1
		if float64(nd.Weight) < minP || (nd.Parent >= 0 && remap[nd.Parent] < 0) {
			continue
		}
		par := int32(-1)
		if nd.Parent >= 0 {
			par = remap[nd.Parent]
		}
		remap[i] = intconv.To[int32](len(out.Nodes))
		out.Nodes = append(out.Nodes, tree.Node{Token: nd.Token, Parent: par, Weight: nd.Weight})
	}
	out = out.Prune(budget)
	var gain float64
	for _, nd := range out.Nodes {
		gain += float64(nd.Weight)
	}
	if gain < treeTune.minGain {
		return &tree.Tree{}
	}
	return out
}

// pathProbTree is scoreTree followed by selectTree.
func pathProbTree(t *tree.Tree, rel, deep, minP float64, budget int) *tree.Tree {
	if t.Len() == 0 || budget <= 0 {
		return &tree.Tree{}
	}
	return selectTree(scoreTree(t, rel, deep), minP, budget)
}

// mergeScored unites scored trees (node weights are acceptance probabilities): a node
// reached by several sources is accepted if any of them is right, so its score is the
// noisy-or of theirs.
func mergeScored(trees ...*tree.Tree) *tree.Tree {
	type key struct{ parent, tok int32 }
	idx := map[key]int32{}
	out := &tree.Tree{}
	for _, s := range trees {
		if s == nil {
			continue
		}
		m := make([]int32, len(s.Nodes))
		for i, nd := range s.Nodes {
			p := int32(-1)
			if nd.Parent >= 0 {
				p = m[nd.Parent]
			}
			j, ok := idx[key{p, nd.Token}]
			if !ok {
				j = intconv.To[int32](len(out.Nodes))
				out.Nodes = append(out.Nodes, tree.Node{Token: nd.Token, Parent: p})
				idx[key{p, nd.Token}] = j
				out.Nodes[j].Weight = nd.Weight
			} else {
				a := float64(out.Nodes[j].Weight)
				out.Nodes[j].Weight = float32(1 - (1-a)*(1-float64(nd.Weight)))
			}
			m[i] = j
		}
	}
	return out
}

// treeSizer sizes a row's draft trees from how much of its recent drafts were accepted.
type treeSizer struct {
	acc          float64 // moving mean accepted tokens per drafted round
	seen         bool
	hits, misses float64 // moving counts of accepted tokens and of rounds that ended in a rejection
}

func (z *treeSizer) nodes(capN int) int {
	return capN
}

// deep is the estimated chance that a drafted token is accepted given its parent was
// (the geometric survival rate per level, learned from the row's own rounds).
func (z *treeSizer) deep() float64 {
	h, m := z.hits+treeTune.priorHits, z.misses+treeTune.priorMiss
	return max(0.5, min(0.98, h/(h+m)))
}

// update records a drafted round that accepted `accepted` tokens of a draft of `depth`.
func (z *treeSizer) update(accepted, depth int) {
	if !z.seen {
		z.acc, z.seen = float64(accepted), true
	} else {
		z.acc = 0.8*z.acc + 0.2*float64(accepted)
	}
	miss := 0.0
	if accepted < depth {
		miss = 1
	}
	z.hits = 0.92*z.hits + float64(accepted)
	z.misses = 0.92*z.misses + miss
}

// ngramDraftTree finds the earlier occurrences of the longest matching suffix of seq
// (ngramMax down to ngramMin tokens; shorter suffixes only while fewer than maxPaths
// continuations were found) and merges what followed them into a tree. Each
// continuation is weighted by the length of its match. It returns the tree and the
// longest match length, nil when nothing matched.
func ngramDraftTree(seq []int32, maxNodes, ngramMin, ngramMax, maxPaths int) (*tree.Tree, int) {
	const scanLimit = 16384
	if len(seq) < ngramMin+1 || maxNodes < 1 {
		return nil, 0
	}
	lo := max(0, len(seq)-scanLimit)
	b := tree.NewBuilder()
	paths, best := 0, 0
	used := map[int]bool{} // start positions already taken at a longer match
	for m := ngramMax; m >= ngramMin && paths < maxPaths; m-- {
		if len(seq) < m+1 {
			continue
		}
		needle := seq[len(seq)-m:]
	scan:
		for i := len(seq) - m - 1; i >= lo && paths < maxPaths; i-- {
			for j := 0; j < m; j++ {
				if seq[i+j] != needle[j] {
					continue scan
				}
			}
			start := i + m
			end := min(start+maxNodes, len(seq))
			if start >= end || used[start] {
				continue
			}
			used[start] = true
			b.Add(seq[start:end], float32(math.Pow(float64(m), treeTune.matchPower)))
			paths++
			best = max(best, m)
		}
	}
	if paths == 0 {
		return nil, 0
	}
	return b.Build(4 * maxNodes), best
}

// treeTune holds the drafting policy knobs (package variables, tunable in tests)
var treeTune = struct {
	minP       float64 // estimated chance that a drafted path is accepted below which its node is not worth a tile slot
	maxPaths   int     // n-gram continuations merged into one tree
	priorHits  float64 // prior of the per-level survival estimate (hits, misses)
	priorMiss  float64
	matchPower float64 // an n-gram continuation is weighted matchLen^matchPower
	minGain    float64 // a draft must be expected to accept this many tokens
}{minP: 0.03, maxPaths: 3, priorHits: 12, priorMiss: 1, matchPower: 3, minGain: 0.5}

// scored returns the n-gram proposer's draft tree with every node scored by its estimated
// acceptance chance (see scoreTree), unselected.
func (p *ngramProposer) scored(n int) *tree.Tree {
	t, m := ngramDraftTree(p.seq, n, p.ngramMin, p.ngramMax, treeTune.maxPaths)
	if t.Len() == 0 {
		return nil
	}
	return scoreTree(t, draftindex.Reliability(m), p.sz.deep())
}

// A tree tile's scratch KV slots (at most treeNodeCap+1 past the row's position) must fit
// in the slack a sliding-window layer's ring keeps beyond its window.
const _ = uint(kvlayout.RING_SLACK_SLOTS - treeNodeCap - 1)
