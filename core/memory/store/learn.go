package store

import (
	"math"
	"math/rand"
	"os"
	"sort"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// learn.go (W6, P5b): learning the affinity from use. It replaces the Hebbian feedback of W2-W5 (a scalar edge from the seeds of a question to the useful
// units, applied inside the turn). The input now is the outcome log (outcomes.go): the worker reads the recall records after its watermark, turns them
// into co-retrieval events (models.CoRetrieval: the blocks one answer was built on together, grounded or not) and hands them to ApplyCoRetrieval:
//
//  1. every pair of units of the blocks the answer USED is a positive sample for the channel combiner, a used block paired with a block that was shown but
//     not used is a negative one (as are the shown pairs of an answer that used nothing); the features are the channel values (seq, sim, ref, use) of the pair's edge BEFORE this call changes anything (no label leaks
//     into its own feature), and as many sampled graph edges that were not co-used serve as further negatives;
//  2. the combiner (affinity.Combiner: logistic regression on the channels, L2 towards the hand weights, Adagrad) takes Passes passes over the samples
//     and the graph is re-scored with the new weights at once (Lazy.SetWeights; rows hold channel values only);
//  3. the pairs of used blocks gain UseGain on the use channel (saturating at UseCap): the evidence "these were useful together".
//
// The combiner state is a side file (affinity.bin) so the weights survive a restart and continue exactly; the use edges are ordinary structure ops in the
// WAL. Application is at-least-once (the worker advances its watermark after the call): a replayed event adds its use gain again up to UseCap and takes
// one more combiner step. A rollback that removes outcome records undoes ALL of it (ResetLearning: weights back to the hand weights, use channel zero)
// and the worker re-learns from the surviving log.

// LearnOpts are the knobs of ApplyCoRetrieval; zero fields take the defaults.
type LearnOpts struct {
	UseGain    float32 // use-channel value added to a pair of a grounded event (0.5)
	UseCap     float32 // saturation of the use channel (2)
	MaxUnits   int     // units of an event that form pairs (12: at most 66 pairs per event)
	Passes     int     // passes of the combiner over the samples of one call (4)
	Batch      int     // samples per combiner step (64)
	MaxSamples int     // samples per call; more are thinned deterministically (4096)
	NegPerPos  float64 // sampled graph-edge negatives per positive pair (1)
	LR         float64 // combiner step (0 = the spec's)
}

// DefaultLearnOpts returns the defaults.
func DefaultLearnOpts() LearnOpts {
	return LearnOpts{UseGain: 0.5, UseCap: 2, MaxUnits: 12, Passes: 4, Batch: 64, MaxSamples: 4096, NegPerPos: 1}
}

func (o LearnOpts) fill() LearnOpts {
	d := DefaultLearnOpts()
	if o.UseGain <= 0 {
		o.UseGain = d.UseGain
	}
	if o.UseCap <= 0 {
		o.UseCap = d.UseCap
	}
	if o.MaxUnits < 2 {
		o.MaxUnits = d.MaxUnits
	}
	if o.Passes <= 0 {
		o.Passes = d.Passes
	}
	if o.Batch <= 0 {
		o.Batch = d.Batch
	}
	if o.MaxSamples <= 0 {
		o.MaxSamples = d.MaxSamples
	}
	if o.NegPerPos <= 0 {
		o.NegPerPos = d.NegPerPos
	}
	return o
}

// LearnReport says what one call did.
type LearnReport struct {
	Events     int       // events with at least two units
	Grounded   int       // of them grounded
	Samples    int       // combiner samples (labelled pairs + sampled graph-edge negatives)
	UseEdges   int       // use-channel additions
	LossBefore float64   // mean log loss of the first step
	LossAfter  float64   // mean log loss of the last step
	Version    uint64    // combiner version afterwards
	Weights    []float64 // channel weights afterwards (seq, sim, ref, use)
	Moved      float64   // largest |weight - hand weight|
}

// combiner returns the index's combiner, created from the structure's affinity specification (hand weights = prior).
func (x *index) combiner() *affinity.Combiner {
	if x.comb == nil {
		x.comb = x.bi.M.cfg.Aff.NewCombiner()
	}
	return x.comb
}

type unitPair struct{ a, b int32 }

func mkPair(u, v int32) unitPair {
	if u > v {
		u, v = v, u
	}
	return unitPair{u, v}
}

// coRetrieve is the learning step proper; the caller holds the index's write lock.
func (x *index) coRetrieve(events []models.CoRetrieval, o LearnOpts) (LearnReport, bool) {
	o = o.fill()
	m := x.bi.M
	g := m.G
	comb := x.combiner()
	var rep LearnReport
	chans := func(p unitPair) []float32 {
		v := make([]float32, models.AffChannels)
		copy(v, g.Channels(p.a, p.b))
		return v
	}
	var samples []affinity.Sample
	var seed int64 = 1
	pos := map[unitPair]int{} // pairs of used units -> times co-used in this call
	var order []unitPair
	for _, e := range events {
		if seed == 1 {
			seed = intconv.Wrap[int64](e.Seq)
		}
		used := x.bi.units(e.Used)
		if len(used) > o.MaxUnits {
			used = used[:o.MaxUnits]
		}
		inUsed := map[int32]bool{}
		for _, u := range used {
			inUsed[u] = true
		}
		var rest []int32 // shown, not used
		for _, u := range x.bi.units(e.Blocks) {
			if !inUsed[u] && len(rest) < o.MaxUnits {
				rest = append(rest, u)
			}
		}
		n0 := len(samples)
		for i := 0; i < len(used); i++ {
			for j := i + 1; j < len(used); j++ { // used together: the positives
				p := mkPair(used[i], used[j])
				samples = append(samples, affinity.Sample{X: chans(p), Y: 1})
				if pos[p] == 0 {
					order = append(order, p)
				}
				pos[p]++
			}
			for _, r := range rest { // used, but shown with something that was not: counter-examples
				samples = append(samples, affinity.Sample{X: chans(mkPair(used[i], r)), Y: 0})
			}
		}
		if len(used) == 0 { // the answer used nothing it was shown: those pairs were not useful together
			for i := 0; i < len(rest) && i < 4; i++ {
				for j := i + 1; j < len(rest) && j < 4; j++ {
					samples = append(samples, affinity.Sample{X: chans(mkPair(rest[i], rest[j])), Y: 0})
				}
			}
		}
		if len(samples) > n0 {
			rep.Events++
			if len(used) >= 2 {
				rep.Grounded++
			}
		}
	}
	if len(samples) == 0 {
		return rep, false
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	// negatives: edges of the graph around the positives that nobody co-retrieved
	if len(order) > 0 {
		want := int(math.Ceil(o.NegPerPos * float64(len(order))))
		for tries := 0; want > 0 && tries < 8*want+16; tries++ {
			u := order[rng.Intn(len(order))].a
			if rng.Intn(2) == 1 {
				u = order[rng.Intn(len(order))].b
			}
			r := g.Row(u)
			if r.Len() == 0 {
				continue
			}
			v := r.To[rng.Intn(r.Len())]
			if _, isPos := pos[mkPair(u, v)]; isPos {
				continue
			}
			samples = append(samples, affinity.Sample{X: chans(mkPair(u, v)), Y: 0})
			want--
		}
	}
	rng.Shuffle(len(samples), func(i, j int) { samples[i], samples[j] = samples[j], samples[i] })
	if len(samples) > o.MaxSamples {
		samples = samples[:o.MaxSamples]
	}
	rep.Samples = len(samples)
	lr := o.LR
	if lr <= 0 {
		lr = m.cfg.Aff.LR
	}
	first := true
	for pass := 0; pass < o.Passes; pass++ {
		var sum float64
		for i := 0; i < len(samples); i += o.Batch {
			b := samples[i:min(i+o.Batch, len(samples))]
			l := comb.Fit(b, lr)
			sum += l * float64(len(b))
		}
		l := sum / float64(len(samples))
		if first {
			rep.LossBefore, first = l, false
		}
		rep.LossAfter = l
	}
	// the use channel: the evidence of the grounded answers (after the samples were taken)
	for _, p := range order {
		cur := float32(0)
		if ch := g.Channels(p.a, p.b); ch != nil {
			cur = ch[models.AffUse]
		}
		add := o.UseGain * float32(pos[p])
		if add > o.UseCap-cur {
			add = o.UseCap - cur
		}
		if add > 0 {
			g.Add(p.a, p.b, models.AffUse, add)
			rep.UseEdges++
		}
	}
	g.SetWeights(comb.Weights())
	rep.Version = comb.Version
	rep.Weights = append([]float64(nil), comb.W...)
	for k := range comb.W {
		rep.Moved = math.Max(rep.Moved, math.Abs(comb.W[k]-comb.Prior[k]))
	}
	x.bi.bumpGen()
	return rep, true
}

// ApplyCoRetrieval applies co-retrieval events (see the file comment) to the principal's structure and saves the combiner state. It is a no-op for a
// principal without a structure index.
func (mt *Maintenance) ApplyCoRetrieval(events []models.CoRetrieval, o LearnOpts) (LearnReport, error) {
	if mt.pm == nil || mt.pm.idx == nil || len(events) == 0 {
		return LearnReport{}, nil
	}
	mt.pm.Snapshot(SnapOpts{Settle: true}).Close() // settle once so freshly fed blocks have their units; the snapshot is closed before the write (design R4)
	x := mt.pm.idx
	x.lockW()
	defer x.unlockW()
	rep, changed := x.coRetrieve(events, o)
	if !changed {
		return rep, nil
	}
	x.maint.Add(1)
	if err := x.persistLocked(); err != nil {
		return rep, err
	}
	return rep, mt.pm.saveCombiner(x)
}

// Affinity returns the channel weights the principal's graph is scored with (hand weights until the first learning step).
func (s *Snapshot) Affinity() affinity.Weights {
	b := s.lock()
	if b == nil {
		return affinity.Weights{}
	}
	defer s.unlock()
	return b.M.G.Weights()
}

// ResetLearning undoes everything learned from use: the combiner goes back to the hand weights and the use channel is cleared on every edge. The
// outcome log is not touched (the worker re-learns from it).
func (mt *Maintenance) ResetLearning() error {
	if mt.pm == nil {
		return nil
	}
	if mt.pm.idx == nil {
		return markLearnReset(mt.pm) // applied when the structure is attached
	}
	x := mt.pm.idx
	x.lockW()
	defer x.unlockW()
	x.comb = nil
	c := x.combiner()
	m := x.bi.M
	m.G.SetWeights(c.Weights())
	for u := 0; u < m.nUnits; u++ {
		r := m.G.Row(int32(u))
		for i, to := range r.To {
			if v := r.Channels(i)[models.AffUse]; v > 0 {
				m.G.Add(int32(u), to, models.AffUse, -v)
			}
		}
	}
	x.maint.Add(1)
	x.bi.bumpGen()
	if err := x.persistLocked(); err != nil {
		return err
	}
	if mt.pm.Dir != "" {
		_ = os.Remove(mt.pm.File("affinity.bin"))
		_ = os.Remove(mt.pm.File("learn-reset"))
		mt.pm.OutcomeLog().ClearWatermark(WatermarkAffinity)
	}
	return nil
}

func markLearnReset(pm *Memory) error {
	if pm.Dir == "" {
		return nil
	}
	return os.WriteFile(pm.File("learn-reset"), []byte("reset\n"), 0o600)
}

// saveCombiner writes the combiner state atomically.
func (pm *Memory) saveCombiner(x *index) error {
	if pm.Dir == "" || x.comb == nil {
		return nil
	}
	p := pm.File("affinity.bin")
	if err := os.WriteFile(p+".tmp", x.comb.Marshal(), 0o600); err != nil {
		return err
	}
	return os.Rename(p+".tmp", p)
}

// loadLearning restores the learned state when the structure is attached: a pending reset (a rollback removed outcome records while the structure was
// not loaded) wins over the saved combiner; otherwise the combiner continues from its file and the graph is scored with its weights.
func (pm *Memory) loadLearning() {
	x := pm.idx
	if x == nil || pm.Dir == "" {
		return
	}
	if _, err := os.Stat(pm.File("learn-reset")); err == nil {
		_ = pm.Maintenance().ResetLearning()
		return
	}
	b, err := os.ReadFile(pm.File("affinity.bin"))
	if err != nil {
		return
	}
	c, err := affinity.UnmarshalCombiner(b)
	if err != nil || len(c.W) != models.AffChannels {
		return
	}
	x.mu.Lock()
	x.comb = c
	x.bi.M.G.SetWeights(c.Weights())
	x.bi.bumpGen()
	x.mu.Unlock()
}

// loadedMemory returns the cached Memory of a principal id (nil when none is loaded).
func (ms *Memories) loadedMemory(pid string) *Memory {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if pid == "" || pid == "global" {
		return ms.global
	}
	if g := ms.groups[pid]; g != nil {
		return g
	}
	if _, name, err := SplitPrincipal(pid); err == nil {
		return ms.persons[name]
	}
	return nil
}

// applyLearnReset performs a pending reset on a loaded structure (after a rollback).
func (pm *Memory) applyLearnReset() {
	if pm == nil || pm.idx == nil {
		return
	}
	if _, err := os.Stat(pm.File("learn-reset")); err == nil {
		_ = pm.Maintenance().ResetLearning()
	}
}

// LearnedUse counts the directed use-channel edges of the structure and their total value (reports and tests).
func (s *Snapshot) LearnedUse() (edges int, total float64) {
	b := s.lock()
	if b == nil {
		return 0, 0
	}
	defer s.unlock()
	m := b.M
	ids := make([]int, 0)
	for u := 0; u < m.nUnits; u++ {
		ids = append(ids, u)
	}
	sort.Ints(ids)
	for _, u := range ids {
		r := m.G.Row(intconv.To[int32](u))
		for i := range r.To {
			if v := r.Channels(i)[models.AffUse]; v > 0 {
				edges++
				total += float64(v)
			}
		}
	}
	return
}

// dropLearning forgets the learned state of a structure that was rebuilt: the combiner file, a pending reset and the learning watermark.
func (pm *Memory) dropLearning() {
	if pm.Dir == "" {
		return
	}
	_ = os.Remove(pm.File("affinity.bin"))
	_ = os.Remove(pm.File("learn-reset"))
	pm.OutcomeLog().ClearWatermark(WatermarkAffinity)
}
