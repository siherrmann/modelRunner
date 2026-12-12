package store

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// learn_offline_test.go (W6): the effect of learning from the outcome log, measured offline on the committed corpus fixture (baseline/endless-corpus.txt, the
// "global" corpus of the recall suite of memory eval; no model). The USAGE is simulated and deterministic (nothing here is evidence about real usage):
//
//   - plain usage: the fixture's needle questions are asked, the retrieval answers, and the answer counts as grounded when the gold block is among the hits;
//     learning from half of them must not make the other half worse (recall not worse),
//   - coupled usage: a user keeps using two distant blocks A and B together (grounded answers that show both). Later a question names only what A is about but
//     the answer lives in B (the multi-hop shape of the R3 knowledge tasks). Without learning B is not found; with the learned use channel it is. Pairs the
//     user never used together are the control: they must not get worse.

type recallRow struct{ r1, r3, r8, n int }

func (r recallRow) String() string {
	return fmt.Sprintf("@1 %d @3 %d @8 %d of %d", r.r1, r.r3, r.r8, r.n)
}

func rankOfGold(hits []models.BlockHit, gold uint64) int {
	for i, h := range hits {
		if h.Key == gold {
			return i
		}
	}
	return -1
}

func measure(pm *Memory, qs []goldQ) recallRow {
	sn := settled(pm)
	defer sn.Close()
	var r recallRow
	for _, q := range qs {
		k := rankOfGold(sn.Query(q.Q, 8), q.Gold)
		r.n++
		if k == 0 {
			r.r1++
		}
		if k >= 0 && k < 3 {
			r.r3++
		}
		if k >= 0 {
			r.r8++
		}
	}
	return r
}

func corpusMem(t testing.TB) (pm *Memory, keys []uint64, texts []string) {
	keys, texts = corpusBlocks(t)
	if keys == nil {
		t.Skip("no corpus fixture")
	}
	pm = ramMem()
	w := pm.AcquireWriter()
	b := w.Begin(0)
	for i := range keys {
		b.Block(models.Ref(keys[i]), texts[i])
	}
	b.Commit()
	w.Close()
	return
}

// rareQuestion builds a question from up to five rare words (document frequency <= 2 blocks) of block bi; the gold of the question is set by the caller.
func rareQuestion(rng *rand.Rand, texts []string, df map[string]int, bi int) (string, bool) {
	var rare []string
	seen := map[string]bool{}
	for _, w := range Tokenize(texts[bi]) {
		if len(w) >= 6 && df[w] <= 2 && !seen[w] {
			ok := true
			for i := 0; i < len(w); i++ {
				c := w[i]
				if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c >= '0' && c <= '9') {
					ok = false
				}
			}
			if ok {
				seen[w] = true
				rare = append(rare, w)
			}
		}
	}
	if len(rare) < 3 {
		return "", false
	}
	rng.Shuffle(len(rare), func(i, j int) { rare[i], rare[j] = rare[j], rare[i] })
	if len(rare) > 5 {
		rare = rare[:5]
	}
	return strings.Join(rare, " "), true
}

func docFreq(texts []string) map[string]int {
	df := map[string]int{}
	for _, tx := range texts {
		seen := map[string]bool{}
		for _, w := range Tokenize(tx) {
			if !seen[w] {
				seen[w] = true
				df[w]++
			}
		}
	}
	return df
}

func TestLearningFromPlainUsageDoesNotHurtRecall(t *testing.T) {
	pm, keys, texts := corpusMem(t)
	qs := equivQuestions("corpus", keys, texts, 160, 7)
	train, test := qs[:80], qs[80:]
	before := measure(pm, test)
	// the usage: ask the training questions; the answer repeats the gold block, so the shown blocks it shares rare words with count as used (the
	// model-free test of the caller: Snapshot.Grounded); the log holds only what was shown and what was used
	byKey := map[uint64]string{}
	for i, k := range keys {
		byKey[k] = texts[i]
	}
	sn := settled(pm)
	var ev []models.CoRetrieval
	for i, q := range train {
		e := models.CoRetrieval{Seq: uint64(i + 1)}
		inHits := false
		for _, h := range sn.Query(q.Q, 6) {
			e.Blocks = append(e.Blocks, h.Key)
			if h.Key == q.Gold {
				inHits = true
			}
		}
		if inHits {
			for _, k := range e.Blocks {
				if sn.Grounded(k, byKey[q.Gold]) {
					e.Used = append(e.Used, k)
				}
			}
		}
		ev = append(ev, e)
	}
	sn.Close()
	t0 := time.Now()
	rep, err := pm.Maintenance().ApplyCoRetrieval(ev, LearnOpts{})
	if err != nil {
		t.Fatal(err)
	}
	took := time.Since(t0)
	after := measure(pm, test)
	t.Logf("plain usage (%d events, %d with two used blocks, %d samples, %d use edges, weights %.3f %.3f %.3f %.3f, applied in %v): held-out recall before %s | after %s",
		rep.Events, rep.Grounded, rep.Samples, rep.UseEdges, rep.Weights[0], rep.Weights[1], rep.Weights[2], rep.Weights[3], took.Round(time.Millisecond), before, after)
	if after.r1 < before.r1-1 || after.r3 < before.r3-1 || after.r8 < before.r8-1 { // one question of 80 is noise (the equivalence test of W3.5 allows the same at @1)
		t.Errorf("learning from plain usage made the held-out recall worse: %s -> %s", before, after)
	}
}

func TestLearningFromCoupledUsageFindsTheCoupledBlock(t *testing.T) {
	pm, keys, texts := corpusMem(t)
	df := docFreq(texts)
	rng := rand.New(rand.NewSource(21))
	type pair struct{ a, b int }
	var used, unused []pair
	taken := map[int]bool{}
	pick := func() (pair, bool) {
		for tries := 0; tries < 200; tries++ {
			a, b := rng.Intn(len(texts)), rng.Intn(len(texts))
			if a == b || taken[a] || taken[b] || (a-b < 20 && b-a < 20) {
				continue
			}
			if _, ok := rareQuestion(rand.New(rand.NewSource(1)), texts, df, a); !ok {
				continue
			}
			if _, ok := rareQuestion(rand.New(rand.NewSource(1)), texts, df, b); !ok {
				continue
			}
			taken[a], taken[b] = true, true
			return pair{a, b}, true
		}
		return pair{}, false
	}
	for len(used) < 30 {
		p, ok := pick()
		if !ok {
			break
		}
		used = append(used, p)
	}
	for len(unused) < 30 {
		p, ok := pick()
		if !ok {
			break
		}
		unused = append(unused, p)
	}
	if len(used) < 20 || len(unused) < 20 {
		t.Skipf("fixture too small for the experiment: %d / %d pairs", len(used), len(unused))
	}
	bridge := func(ps []pair) []goldQ {
		var out []goldQ
		for _, p := range ps {
			q, _ := rareQuestion(rng, texts, df, p.a) // names what A is about ...
			out = append(out, goldQ{Set: "bridge", Kind: "bridge", Q: q, Gold: keys[p.b]})
		}
		return out
	}
	usedQ, unusedQ := bridge(used), bridge(unused)
	usedBefore, unusedBefore := measure(pm, usedQ), measure(pm, unusedQ)
	// the simulated usage: five sessions per used pair in which A and B were shown together (and two random distractors), every answer grounded
	var ev []models.CoRetrieval
	seq := uint64(1)
	for _, p := range used {
		for s := 0; s < 5; s++ {
			blocks := []uint64{keys[p.a], keys[p.b], keys[rng.Intn(len(keys))], keys[rng.Intn(len(keys))]}
			ev = append(ev, models.CoRetrieval{Seq: seq, Blocks: blocks, Used: blocks[:2]})
			seq++
		}
	}
	// ... and some ungrounded noise: answers that used none of what was shown
	for i := 0; i < 40; i++ {
		ev = append(ev, models.CoRetrieval{Seq: seq, Blocks: []uint64{keys[rng.Intn(len(keys))], keys[rng.Intn(len(keys))], keys[rng.Intn(len(keys))]}})
		seq++
	}
	t0 := time.Now()
	rep, err := pm.Maintenance().ApplyCoRetrieval(ev, LearnOpts{})
	if err != nil {
		t.Fatal(err)
	}
	took := time.Since(t0)
	usedAfter, unusedAfter := measure(pm, usedQ), measure(pm, unusedQ)
	t.Logf("coupled usage (%d events, %d with two used blocks, %d samples, %d use edges, learned weights seq %.3f sim %.3f ref %.3f use %.3f, applied in %v)", rep.Events, rep.Grounded, rep.Samples, rep.UseEdges,
		rep.Weights[0], rep.Weights[1], rep.Weights[2], rep.Weights[3], took.Round(time.Millisecond))
	t.Logf("pairs used together:   bridge recall before %s | after %s", usedBefore, usedAfter)
	t.Logf("pairs never used:      bridge recall before %s | after %s (control)", unusedBefore, unusedAfter)
	if usedAfter.r8 < usedBefore.r8+usedBefore.n/4 {
		t.Errorf("learning did not find the coupled block: %s -> %s", usedBefore, usedAfter)
	}
	if unusedAfter.r8 < unusedBefore.r8-1 || unusedAfter.r1 < unusedBefore.r1-1 {
		t.Errorf("pairs that were never used got worse: %s -> %s", unusedBefore, unusedAfter)
	}
	// the control arm "learning off": the same memory without ApplyCoRetrieval answers as before
	pm2, _, _ := corpusMem(t)
	if got := measure(pm2, usedQ); got != usedBefore {
		t.Errorf("a memory that did not learn changed its answers: %s vs %s", got, usedBefore)
	}
}
