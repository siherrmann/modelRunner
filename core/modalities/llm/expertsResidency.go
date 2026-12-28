package llm

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/membytes"
)

// expertResidency keeps the most used experts of every layer in VRAM, and the next ones in host memory. The router counts on the device how often it
// picks each expert; every few decode steps refresh reads the counters and lets often used experts outside VRAM change places with rarely used ones
// inside. The programs never notice: they find an expert through the pointer table.
//
// The numbers below come from replaying the recorded routing of four chat turns of Qwen 4 (two of them with prompts of 3000 and 5000 tokens).
type expertResidency struct {
	store *expertStore
	score []float32 // per (layer, expert): uses, older ones count less
	prev  []uint32  // the counters at the last refresh
	cur   []uint32

	hits, misses             uint64 // uses of experts in and outside VRAM
	decodeHits, decodeMisses uint64 // the same since the decode began
	moved                    uint64 // experts moved into VRAM
	fetched, decodeFetched   uint64 // cold experts read from the file, all in all and before the decode began
}

const (
	expertRefreshSteps = 4    // decode steps between two refreshes
	expertScoreDecay   = 0.94 // what an earlier use still counts after a refresh
	// A prompt routes hundreds of rows at once and differently from its answer: all of it counts as much as this many decode steps.
	expertPromptRows = 8
	// expertStepMoves and expertPromptMoves limit the swaps of one refresh, after decode steps and after a prompt.
	expertStepMoves, expertPromptMoves = 64, 400
	// expertSwapGain is how much more often an expert has to be used than the one it replaces.
	expertSwapGain = 1.25
)

// newExpertResidency starts with the experts where the store has put them.
func newExpertResidency(s *expertStore) *expertResidency {
	n := s.layers * s.experts
	return &expertResidency{store: s, score: make([]float32, n), prev: make([]uint32, n), cur: make([]uint32, n)}
}

// expertSwap exchanges two experts of a layer.
type expertSwap struct {
	layer, out, in int
	gain           float32
}

// refresh reads the counters and swaps experts. Nothing on the device may be using the experts.
func (r *expertResidency) refresh() error {
	s := r.store
	if err := s.driver.SynchronizeDevice(); err != nil {
		return fmt.Errorf("expert residency: %w", err)
	}
	if err := s.driver.MemcpyD2H(membytes.Of(r.cur), s.usage); err != nil {
		return fmt.Errorf("expert residency: reading the counters: %w", err)
	}
	rows := r.count()
	if rows == 0 {
		return nil
	}
	limit := expertStepMoves
	if rows > expertPromptRows {
		limit = expertPromptMoves
	}
	// Cold experts first: one that is used a lot can then go on to VRAM at once.
	admitted := r.swaps(limit, func(y *expertLayer, p int32) bool { return int(p) >= y.hot }, func(_ *expertLayer, p int32) bool { return p == coldExpert })
	if err := s.admit(admitted); err != nil {
		return err
	}
	swaps := r.swaps(limit, inVRAM, func(y *expertLayer, p int32) bool { return int(p) >= y.hot })
	for _, w := range swaps {
		if err := s.swap(w.layer, w.out, w.in); err != nil {
			return err
		}
	}
	r.moved += uint64(len(swaps))
	if len(admitted)+len(swaps) == 0 {
		return nil
	}
	return s.uploadTable()
}

// count adds the uses since the last refresh to the scores and returns how many rows were routed.
func (r *expertResidency) count() int {
	s, uses := r.store, uint64(0)
	for l, y := range s.places {
		if y == nil {
			continue
		}
		for e, place := range y.place {
			i := l*s.experts + e
			n := uint64(r.cur[i] - r.prev[i])
			uses += n
			if inVRAM(y, place) {
				r.hits += n
				r.decodeHits += n
			} else {
				r.misses += n
				r.decodeMisses += n
			}
		}
	}
	rows := intconv.To[int](uses / intconv.To[uint64](s.visits*s.topK))
	weight := min(1, expertPromptRows/float32(max(1, rows)))
	for i, n := range r.cur {
		r.score[i] = r.score[i]*expertScoreDecay + weight*float32(n-r.prev[i])
	}
	copy(r.prev, r.cur)
	return rows
}

// inVRAM reports whether a place of y is there.
func inVRAM(y *expertLayer, place int32) bool { return place != coldExpert && int(place) < y.hot }

// swaps pairs the most used experts at the worse places (outside) with the least used ones at the better places (inside), layer by layer, and returns
// the most useful pairs.
func (r *expertResidency) swaps(limit int, inside, outside func(y *expertLayer, place int32) bool) []expertSwap {
	s := r.store
	var out []expertSwap
	for l, y := range s.places {
		if y == nil {
			continue
		}
		first := slices.IndexFunc(y.place, func(p int32) bool { return inside(y, p) })
		if first < 0 {
			continue
		}
		score := r.score[l*s.experts:][:s.experts]
		coldest := score[first]
		for e, p := range y.place {
			if inside(y, p) {
				coldest = min(coldest, score[e])
			}
		}
		var hot, cold []int // candidates only: most experts are far from changing sides
		hottest := float32(0)
		for e, p := range y.place {
			if outside(y, p) && score[e] > expertSwapGain*coldest {
				cold = append(cold, e)
				hottest = max(hottest, score[e])
			}
		}
		for e, p := range y.place {
			if inside(y, p) && hottest > expertSwapGain*score[e] {
				hot = append(hot, e)
			}
		}
		slices.SortFunc(cold, func(a, b int) int { return cmp.Or(cmp.Compare(score[b], score[a]), a-b) })
		slices.SortFunc(hot, func(a, b int) int { return cmp.Or(cmp.Compare(score[a], score[b]), a-b) })
		for i := range min(len(cold), len(hot)) {
			if score[cold[i]] < expertSwapGain*score[hot[i]]+1 {
				break
			}
			out = append(out, expertSwap{l, hot[i], cold[i], score[cold[i]] - score[hot[i]]})
		}
	}
	slices.SortStableFunc(out, func(a, b expertSwap) int { return cmp.Compare(b.gain, a.gain) })
	return out[:min(len(out), limit)]
}

// beginDecode restarts the statistics of the decode.
func (r *expertResidency) beginDecode() {
	r.decodeHits, r.decodeMisses, r.decodeFetched = 0, 0, r.fetched
}

// ExpertStats tells where the routed experts of a model are and how often they were found in VRAM.
type ExpertStats struct {
	Layers, Experts          int   // routed layers x experts per layer
	InVRAM                   int   // experts of all layers in VRAM
	VRAMBytes, HostBytes     int64 // what the experts take there and in host memory
	Hits, Misses             uint64
	DecodeHits, DecodeMisses uint64 // the same since the last decode began
	DecodeHostBytes          int64  // what that decode read from host memory
	Moved                    uint64 // experts moved into VRAM
	InFile                   int    // experts of all layers that are neither in VRAM nor in host memory
	DecodeFileBytes          int64  // what that decode read from the file or the page cache
}

// HitRate is the share of uses that found the expert in VRAM.
func (e ExpertStats) HitRate() float64 {
	if e.Hits+e.Misses == 0 {
		return 0
	}
	return float64(e.Hits) / float64(e.Hits+e.Misses)
}

// ExpertStats reports the state of the routed experts; ok is false for a model without them.
func (mr *ModelRunner) ExpertStats() (ExpertStats, bool) {
	s := mr.experts
	if s == nil {
		return ExpertStats{}, false
	}
	r := s.residency
	st := ExpertStats{Experts: s.experts, Hits: r.hits, Misses: r.misses, DecodeHits: r.decodeHits, DecodeMisses: r.decodeMisses, Moved: r.moved}
	for _, y := range s.places {
		if y != nil {
			st.Layers++
			st.InVRAM += y.hot
			st.VRAMBytes += int64(y.hot) * y.unit
			st.InFile += s.experts - y.hot - y.warm
			if y.host != nil {
				st.HostBytes += int64(len(y.host.bytes))
			}
		}
	}
	if s.stage != nil {
		st.HostBytes += int64(len(s.stage.host.bytes))
	}
	st.DecodeFileBytes = intconv.To[int64](r.fetched-r.decodeFetched) * s.meanUnitBytes()
	st.DecodeHostBytes = intconv.To[int64](r.decodeMisses) * s.meanUnitBytes()
	return st, true
}

// decodeStep has to be called before every decode step. Every few steps, first right after the prompt, it moves the experts that are used most to the
// better places.
func (s *expertStore) decodeStep(step int) error {
	if s == nil || step%expertRefreshSteps != 0 {
		return nil
	}
	if err := s.residency.refresh(); err != nil {
		return err
	}
	if step == 0 {
		s.residency.beginDecode()
	}
	return nil
}
