package llm

import (
	"github.com/siherrmann/gpuer/core/spec/draftindex"
	"github.com/siherrmann/gpuer/core/spec/tree"
)

// speculate_brain.go: `--speculative brain`. The proposer drafts from the endless memory (the "Brain"): the token streams the memory stores for the
// active user and for the global scope (their continuations of the row's recent tokens, via the memory's draft index) plus the row's own prompt
// (n-gram lookup; the recalled excerpts and the hot turns are in the prompt, so quoting them is drafted as well). Verification is the engine's,
// unchanged: greedy output is token-identical to plain decoding. It is a treeProposer, so the engine's cost-aware gating (draft width by tree
// attention support, the MoE expert cost model of Flint) applies to it like to the other proposers.

// BrainDrafter is what the memory offers a proposer.
type BrainDrafter interface {
	// DraftMatch returns the count-weighted continuation tree of the context's suffix (nil if none) and the length of the matched suffix.
	DraftMatch(ctx []int32, budget int) (*tree.Tree, int)
}

// AttachBrain makes b the source of `--speculative brain` drafts.
func (mr *ModelRunner) AttachBrain(b BrainDrafter) { mr.brain = b }

type brainProposer struct {
	br      BrainDrafter
	ng      *ngramProposer
	tail    []int32
	maxTail int
	sz      treeSizer
	drafted int
}

func newBrainProposer(br BrainDrafter, prompt []int32) *brainProposer {
	p := &brainProposer{br: br, ng: newNgramProposer(prompt), maxTail: 32}
	p.setTail(prompt)
	return p
}

func (p *brainProposer) setTail(toks []int32) {
	if len(toks) > p.maxTail {
		toks = toks[len(toks)-p.maxTail:]
	}
	p.tail = append(p.tail[:0], toks...)
}

func (p *brainProposer) push(toks []int32) {
	p.tail = append(p.tail, toks...)
	if len(p.tail) > 2*p.maxTail {
		p.tail = append(p.tail[:0], p.tail[len(p.tail)-p.maxTail:]...)
	}
}

func (p *brainProposer) scored(last int32, n int) *tree.Tree {
	if k := len(p.tail); k == 0 || p.tail[k-1] != last {
		p.tail = append(p.tail, last)
	}
	tr, m := p.br.DraftMatch(p.tail, 4*n)
	if tr == nil || tr.Len() == 0 {
		return nil
	}
	return scoreTree(tr, draftindex.Reliability(m), p.sz.deep())
}

func (p *brainProposer) draftTree(last int32, maxNodes int) *tree.Tree {
	p.drafted = 0
	n := p.sz.nodes(maxNodes)
	t := selectTree(mergeScored(p.scored(last, n), p.ng.scored(n)), treeTune.minP, n)
	if t.Len() == 0 {
		return nil
	}
	p.drafted = t.MaxDepth()
	return t
}

func (p *brainProposer) draft(last int32, W int) []int32 {
	t := p.draftTree(last, max(W, 2)*2)
	if t == nil {
		return nil
	}
	return t.Linear(W)
}

func (p *brainProposer) advance(c []int32, n int, emitted []int32, iters, totalEmitted int) bool {
	p.ng.lastDepth = p.drafted
	p.ng.advance(c, n, emitted, iters, totalEmitted)
	p.sz.update(n, p.drafted)
	p.push(emitted)
	return false
}

func (p *brainProposer) observe(emitted []int32) {
	p.ng.observe(emitted)
	p.push(emitted)
}
