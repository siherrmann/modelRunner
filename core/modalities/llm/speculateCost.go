package llm

import (
	"sync"
	"time"

	"github.com/siherrmann/gpuer/core/spec/tree"
)

// speculateCost.go: a verify tile has to earn its cost, measured.
//
// A verify tile of T positions is not free: the weights are read once for all positions, but attention reads the row's
// whole KV once per position, so on a long context (or a small, attention-bound model) a 16-position tile can cost 2-10
// plain steps instead of the ~1.4 the draft policy was tuned with. What the policy hopes a draft is worth (the node
// scores) and what it costs are both estimates; what a round really earned is not: it emitted e tokens in dt, a plain
// step emits one in p. specLedger keeps, per draft width, a moving mean of that net result in plain steps
// (e - dt/p) and stops offering a width whose mean is negative, for a while, so a draft width that does not pay on
// this model, context and text is replaced by a narrower one (or by plain decoding) instead of silently slowing the
// call down. After the cool-down the width is tried again, since the text may have changed; a single losing round stops
// it again, and every consecutive stop doubles the cool-down, so a width that never pays costs next to nothing in the
// long run. The books live on the runner, across calls. Quote-heavy text, where the wide drafts pay, never trips it and
// drafts exactly as before.

const (
	ledgerAlpha     = 0.4  // weight of the newest round in a width's moving mean
	ledgerMinRounds = 3    // measured rounds before a width can be stopped
	ledgerMargin    = 0.25 // a width is stopped when its mean net result falls below -margin plain steps per round
	ledgerCooldown  = 24   // decode steps a width stays off after its first stop (doubled for every further consecutive stop)
	ledgerMaxDouble = 5    // cap of that doubling
)

// ledgerClasses are the draft widths (nodes per tile) the ledger keeps books for, the widths treeTileNodes rounds to.
var ledgerClasses = [...]int{2, 4, 8, 15, 23, 31}

// A draft's confidence decides how much a wide tile can earn, so the books are kept per confidence bucket: a width that
// loses on hesitant drafts (a weak n-gram match) still pays on confident ones (a long quoted passage). The bucket is the
// draft's expected gain, the sum of its node scores (the proposers' own estimate of accepted tokens).
const (
	gainLow  = iota // expected gain below 1.5 tokens
	gainMid         // 1.5 to 4
	gainHigh        // above 4
	gainBuckets
)

func gainBucket(g float64) int {
	switch {
	case g < 1.5:
		return gainLow
	case g < 4:
		return gainMid
	}
	return gainHigh
}

// treeGain is the summed node scores of a scored draft tree.
func treeGain(t *tree.Tree) float64 {
	var g float64
	for _, nd := range t.Nodes {
		g += float64(nd.Weight)
	}
	return g
}

type widthKey struct{ width, bucket int }

type widthBook struct {
	net      float64 // moving mean of (tokens emitted - tile step time / plain step time) per round
	rounds   int     // measured rounds
	offUntil int     // decode step (ledger clock) until which the width is not offered
	strikes  int     // consecutive stops without the width paying in between
	probe    bool    // the width was stopped and is being tried again: one losing round stops it at once
}

// specLedger is shared by a runner's speculative calls.
type specLedger struct {
	mu       sync.Mutex
	clock    int
	plain    map[int]float64 // active rows -> seconds of a plain step (moving mean)
	plainRan map[int]bool    // the first plain step of a row count compiles its program and is not measured
	ran      map[[2]int]bool // (rows, positions) shapes that have run once: the first run compiles the program
	book     map[widthKey]*widthBook
}

func newSpecLedger() *specLedger {
	return &specLedger{plain: map[int]float64{}, plainRan: map[int]bool{}, ran: map[[2]int]bool{}, book: map[widthKey]*widthBook{}}
}

func classOf(nodes int) int {
	for _, w := range ledgerClasses {
		if nodes <= w {
			return w
		}
	}
	return ledgerClasses[len(ledgerClasses)-1]
}

// knowsPlain reports whether a plain step of n rows was measured, which every draft is compared with.
func (l *specLedger) knowsPlain(n int) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.plain[n] > 0
}

// allow returns the most draft nodes, up to maxNodes, whose width is not stopped (a width that loses stops every wider one
// as well, they cost more for the same acceptance); 0 when even the narrowest is stopped.
func (l *specLedger) allow(maxNodes, bucket int) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	best := 0
	for _, w := range ledgerClasses {
		if b := l.book[widthKey{w, bucket}]; b != nil && b.offUntil > l.clock {
			break
		}
		best = w
	}
	if best == 0 {
		return 0
	}
	return min(maxNodes, best)
}

// observe records one decode step of n active rows that ran a tile of T positions (1 = plain step) in dt and emitted
// emitted tokens in all, drafts of the given confidence bucket.
func (l *specLedger) observe(n, T, emitted int, dt time.Duration, bucket int) {
	if n < 1 || T < 1 || dt <= 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.clock++
	sec := dt.Seconds()
	if T == 1 {
		if !l.plainRan[n] {
			l.plainRan[n] = true
			return
		}
		if p, ok := l.plain[n]; ok {
			l.plain[n] = 0.7*p + 0.3*sec
		} else {
			l.plain[n] = sec
		}
		return
	}
	k := [2]int{n, T}
	if !l.ran[k] {
		l.ran[k] = true
		return
	}
	p, ok := l.plain[n]
	if !ok || p <= 0 {
		return
	}
	key := widthKey{classOf(T - 1), bucket}
	b := l.book[key]
	if b == nil {
		b = &widthBook{}
		l.book[key] = b
	}
	// n rows in a plain step give n tokens in p; this round gave `emitted` tokens in dt.
	net := float64(emitted)/float64(n) - sec/p
	if b.rounds == 0 {
		b.net = net
	} else {
		b.net = (1-ledgerAlpha)*b.net + ledgerAlpha*net
	}
	b.rounds++
	if (b.probe || b.rounds >= ledgerMinRounds) && b.net < -ledgerMargin {
		b.offUntil = l.clock + ledgerCooldown<<min(b.strikes, ledgerMaxDouble)
		b.strikes++
		b.rounds, b.net, b.probe = 0, 0, true
		return
	}
	b.probe = false
	if b.net > 0 {
		b.strikes = 0
	}
}
