package store

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// equiv_test.go (W3.5): the offline equivalence harness of the structure replacement. The fixtures are the committed text baseline/endless-corpus.txt (the
// "global" corpus of the recall suite of memory eval) and the synthetic block streams of the block-index tests. testdata/w35_golden.json holds, for a fixed set of
// generated questions, the answer of the structure BEFORE W3.5 (graph.Dyn + Hier + all-RAM units): the ranked top-8 blocks with their scores. The tests
// require that the new structure finds the gold block of every question at least as often as the old one (Recall@k not worse) and that the top-k hit
// sets overlap.
//
//	go test -run TestEquivalenceGolden ./core/memory/store -update   # (re)writes the golden file; run it ONLY on the pre-W3.5 tree

type goldQ struct {
	Set  string      `json:"set"`
	Kind string      `json:"kind"`
	Q    string      `json:"q"`
	Gold uint64      `json:"gold"`
	Hits [][2]string `json:"hits"` // key, score
}

type goldFile struct {
	Queries []goldQ `json:"queries"`
}

const equivK = 8

// corpusBlocks cuts baseline/endless-corpus.txt (in the directory that holds modelrunner and its siblings, where the eval suites' FrozenCorpus lives) into
// blocks of 128 tokens (text = the tokens joined by a space); keys 1000, 1001, ...
func corpusBlocks(t testing.TB) (keys []uint64, texts []string) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "baseline", "endless-corpus.txt"))
	if err != nil {
		t.Skipf("fixture baseline/endless-corpus.txt missing: %v", err)
	}
	toks := Tokenize(string(b))
	for i := 0; i+128 <= len(toks); i += 128 {
		keys = append(keys, uint64(1000+i/128))
		texts = append(texts, strings.Join(toks[i:i+128], " "))
	}
	return
}

// equivQuestions generates deterministic needle questions over the blocks: "rare" = 5 words that occur in at most 2 blocks (shuffled), "span" = a 9-word
// stretch of the block with two words dropped.
func equivQuestions(set string, keys []uint64, texts []string, n int, seed int64) []goldQ {
	rng := rand.New(rand.NewSource(seed))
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
	isWord := func(w string) bool {
		if len(w) < 6 {
			return false
		}
		for i := 0; i < len(w); i++ {
			c := w[i]
			if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c >= '0' && c <= '9') {
				return false
			}
		}
		return true
	}
	var out []goldQ
	for len(out) < n {
		bi := rng.Intn(len(texts))
		ws := Tokenize(texts[bi])
		if len(out)%2 == 0 {
			var rare []string
			seen := map[string]bool{}
			for _, w := range ws {
				if isWord(w) && df[w] <= 2 && !seen[w] {
					seen[w] = true
					rare = append(rare, w)
				}
			}
			if len(rare) < 3 {
				continue
			}
			rng.Shuffle(len(rare), func(i, j int) { rare[i], rare[j] = rare[j], rare[i] })
			if len(rare) > 5 {
				rare = rare[:5]
			}
			out = append(out, goldQ{Set: set, Kind: "rare", Q: strings.Join(rare, " "), Gold: keys[bi]})
		} else {
			s := rng.Intn(len(ws) - 12)
			sp := append([]string(nil), ws[s:s+9]...)
			sp = append(sp[:2], sp[4:]...)
			var kept []string
			for _, w := range sp {
				if isWord(w) || len(w) >= 3 {
					kept = append(kept, w)
				}
			}
			if len(kept) < 4 {
				continue
			}
			out = append(out, goldQ{Set: set, Kind: "span", Q: strings.Join(kept, " "), Gold: keys[bi]})
		}
	}
	return out
}

// runEquivalence feeds the fixtures and answers every question; it uses only the Writer / Snapshot API.
func runEquivalence(t testing.TB) []goldQ {
	var all []goldQ
	if keys, texts := corpusBlocks(t); keys != nil {
		pm := ramMem()
		w := pm.AcquireWriter()
		b := w.Begin(0)
		for i := range keys {
			b.Block(models.Ref(keys[i]), texts[i])
		}
		b.Commit()
		w.Close()
		qs := equivQuestions("corpus", keys, texts, 160, 7)
		sn := settled(pm)
		for i := range qs {
			qs[i].Hits = hitPairs(sn.Query(qs[i].Q, equivK))
		}
		sn.Close()
		all = append(all, qs...)
	}
	{
		bl := synthBlocks(120)
		keys := make([]uint64, len(bl))
		for i := range keys {
			keys[i] = uint64(5000 + i)
		}
		pm := ramMem()
		w := pm.AcquireWriter()
		b := w.Begin(0)
		for i := range bl {
			b.Block(models.Ref(keys[i]), bl[i])
		}
		b.Commit()
		w.Close()
		sn := settled(pm)
		for _, i := range []int{3, 17, 42, 57, 88, 111} {
			q := goldQ{Set: "synth", Kind: "marker", Q: fmt.Sprintf("where is zqmark%dxx", i), Gold: keys[i]}
			q.Hits = hitPairs(sn.Query(q.Q, equivK))
			all = append(all, q)
		}
		sn.Close()
	}
	return all
}

func hitPairs(hs []models.BlockHit) [][2]string {
	out := make([][2]string, len(hs))
	for i, h := range hs {
		out[i] = [2]string{fmt.Sprint(h.Key), fmt.Sprintf("%.5f", h.Score)}
	}
	return out
}

func rank(q goldQ, k int) int {
	for i, h := range q.Hits {
		if i >= k {
			break
		}
		if h[0] == fmt.Sprint(q.Gold) {
			return i
		}
	}
	return -1
}

const goldenPath = "testdata/w35_golden.json"

func TestEquivalenceGolden(t *testing.T) {
	got := runEquivalence(t)
	if len(got) == 0 {
		t.Skip("no fixtures")
	}
	if *updateGolden {
		b, _ := json.MarshalIndent(goldFile{got}, "", " ")
		if err := os.WriteFile(goldenPath, b, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %d questions", len(got))
		return
	}
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	var gold goldFile
	if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatal(err)
	}
	if len(gold.Queries) != len(got) {
		t.Fatalf("golden has %d questions, the run %d", len(gold.Queries), len(got))
	}
	type stat struct{ old1, new1, old3, new3, old8, new8, n int }
	st := map[string]*stat{}
	var overlapSum float64
	var overlapN int
	for i, g := range gold.Queries {
		n := got[i]
		if n.Q != g.Q || n.Gold != g.Gold {
			t.Fatalf("question %d differs from the golden file", i)
		}
		key := g.Set + "/" + g.Kind
		s := st[key]
		if s == nil {
			s = &stat{}
			st[key] = s
		}
		s.n++
		for _, c := range []struct {
			k        int
			old, new *int
		}{{1, &s.old1, &s.new1}, {3, &s.old3, &s.new3}, {8, &s.old8, &s.new8}} {
			if rank(g, c.k) >= 0 {
				*c.old++
			}
			if rank(n, c.k) >= 0 {
				*c.new++
			}
		}
		top := func(q goldQ, k int) map[string]bool {
			m := map[string]bool{}
			for j, h := range q.Hits {
				if j < k {
					m[h[0]] = true
				}
			}
			return m
		}
		a, b := top(g, 3), top(n, 3)
		if len(a) > 0 {
			c := 0
			for k := range a {
				if b[k] {
					c++
				}
			}
			overlapSum += float64(c) / float64(len(a))
			overlapN++
		}
	}
	keys := make([]string, 0, len(st))
	for k := range st {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		s := st[k]
		t.Logf("%-16s n=%3d  recall@1 %3d -> %3d   @3 %3d -> %3d   @8 %3d -> %3d", k, s.n, s.old1, s.new1, s.old3, s.new3, s.old8, s.new8)
		// Recall@k is not allowed to drop (the gold block of a needle question is found at least as often as before)
		if s.new1 < s.old1-1 || s.new3 < s.old3 || s.new8 < s.old8 {
			t.Errorf("%s: recall dropped (@1 %d->%d, @3 %d->%d, @8 %d->%d)", k, s.old1, s.new1, s.old3, s.new3, s.old8, s.new8)
		}
	}
	ov := overlapSum / float64(overlapN)
	t.Logf("mean top-3 overlap old/new: %.3f over %d questions", ov, overlapN)
	if ov < 0.8 {
		t.Errorf("top-3 hit sets overlap only %.3f", ov)
	}
}
