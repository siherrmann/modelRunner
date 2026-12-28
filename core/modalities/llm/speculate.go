package llm

// Speculative decoding for a batch: the brain draft (speculate_brain.go), the draft head
// of the model (mtp.go) and Jacobi (self-speculative) windows.
//
// Every row of a batch drafts for itself. A round feeds each row its confirmed
// last token followed by up to W guessed ones, as T = W+1 consecutive positions of
// that row (the same shape a prefill tile has: n rows x T positions, one position
// per row slot), reads the model's own choice at every position, and keeps the
// leading run of guesses that agree with it plus one corrected token. A guess is
// only confirmed when it equals the token the model would have chosen after the
// guesses before it, so greedy output is exactly what plain decoding gives; under
// sampling each guess is accepted with the probability the model gives it (see
// acceptDraftFromTopK), which reproduces the sampling distribution exactly.
//
// Rows whose guesses are not paying off stop guessing and decode plainly, and a
// round in which no row has a guess is an ordinary one-token decode step.

// proposer supplies one row with guesses and decides when to stop guessing.
type proposer interface {
	// draft returns up to W guessed tokens for what follows last (the row's
	// confirmed last token), possibly none.
	draft(last int32, W int) []int32
	// advance is called after a round in which the row had a draft: c is the model's
	// own choice at each of the row's W+1 positions, n how many guesses were
	// accepted, emitted the n+1 confirmed tokens, iters how many rounds the row has
	// drafted in and totalEmitted how many tokens those produced. It returns true
	// once guessing has stopped paying off and the row should decode plainly.
	advance(c []int32, n int, emitted []int32, iters, totalEmitted int) (handOff bool)
	// observe tells the proposer about tokens confirmed in a round it did not draft in.
	observe(emitted []int32)
}

// brainOn reports whether the brain draft (`--speculative brain`) is switched on and a drafter is attached.
func (mr *ModelRunner) brainOn() bool { return mr.SpeculativeBrain && mr.brain != nil }

// newProposer builds the proposer the runner is configured for, for a row whose
// prompt is prompt.
func (mr *ModelRunner) newProposer(prompt []int32) proposer {
	if mr.brainOn() {
		return newBrainProposer(mr.brain, prompt)
	}
	if mr.mtpOn() {
		return &mtpProposer{}
	}
	return &jacobiProposer{solo: true}
}

// jacobiProposer's draft is the previous round's own choices, slid left: the fixed
// point iteration of the model against itself. It always has a full window.
type jacobiProposer struct {
	w    []int32
	solo bool // on its own, not as the fallback of another proposer
}

func (p *jacobiProposer) draft(last int32, W int) []int32 {
	if len(p.w) != W {
		p.w = make([]int32, W)
		for i := range p.w {
			p.w[i] = last
		}
	}
	return p.w
}

func (p *jacobiProposer) advance(c []int32, n int, _ []int32, iters, totalEmitted int) bool {
	W := len(p.w)
	next := make([]int32, W)
	for k := 0; k < W; k++ {
		next[k] = c[min(n+1+k, W)]
	}
	p.w = next
	return p.solo && iters >= 6 && float64(totalEmitted)/float64(iters) < 1.15
}

func (p *jacobiProposer) observe([]int32) {}

// ngramProposer finds the row's recent tokens earlier in its own context and offers what followed them as scored
// continuations. It is not a proposer of its own any more: the brain draft (speculate_brain.go) merges its tree with the
// memory's (the recalled excerpts and the hot turns sit in the prompt, so quoting them is drafted as well).
type ngramProposer struct {
	seq                []int32
	accepted           int
	sz                 treeSizer // sizes draft trees
	lastDepth          int       // depth of the last drafted tree
	ngramMin, ngramMax int
}

func newNgramProposer(prompt []int32) *ngramProposer {
	return &ngramProposer{seq: append([]int32(nil), prompt...), ngramMin: 2, ngramMax: 8}
}

func (p *ngramProposer) advance(_ []int32, n int, emitted []int32, iters, totalEmitted int) bool {
	p.sz.update(n, p.lastDepth)
	p.seq = append(p.seq, emitted...)
	p.accepted += n
	tpi := float64(totalEmitted) / float64(iters)
	return (iters >= 3 && p.accepted == 0) || (iters >= 10 && tpi < 2.3)
}

func (p *ngramProposer) observe(emitted []int32) { p.seq = append(p.seq, emitted...) }

// specInputs is what decides whether a call can speculate, and how widely.
type specInputs struct {
	Speculative bool // a draft of any kind is switched on
	NativeOK    bool // the model has a batched graph
	Streaming   bool // the model is streamed layer by layer and keeps its one-token programs
	Grammar     bool // rows carry a grammar, which advances one token at a time
	Hybrid      bool // recurrent layers: a rejected guess has to be taken back from the state
	PadRowSkip  bool // the driver leaves a padded position alone, which taking a guess back needs
	Brain       bool // the brain draft is on and attached
	DraftTokens int
	Head        bool // the model's own draft head is on
	Jacobi      bool
	JacobiWin   int
}

// specWindow is the draft window W of a call (guesses per row per round), 0 when
// the call decodes plainly.
func specWindow(in specInputs) int {
	if !in.Speculative || !in.NativeOK || in.Streaming || in.Grammar || (in.Hybrid && !in.PadRowSkip) {
		return 0
	}
	w := 0
	if in.Jacobi && in.JacobiWin > 1 {
		w = in.JacobiWin
	}
	if in.Brain && in.DraftTokens > 1 && in.DraftTokens > w {
		w = in.DraftTokens
	}
	if in.Head {
		w = mtpWindow
	}
	if w <= 1 {
		return 0
	}
	return min(w, 15)
}

// specTile is the number of draft positions a verify tile carries for a longest
// draft of maxDraft, rounded up to one of a few widths (each width is a separate
// compiled program, so the set is kept small) and never beyond the window W.
func specTile(maxDraft, W int) int {
	for _, w := range [...]int{2, 4, 8, 15} {
		if maxDraft <= w {
			return min(w, W)
		}
	}
	return W
}
