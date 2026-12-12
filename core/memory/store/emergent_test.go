package store

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// synthetic stream: topics with their own vocabularies, each "paragraph"
// uses one topic; rare per-paragraph identifiers appear in the paragraph and
// again in a later "caller" paragraph (a reference).
func makeStream(seed int64, paras int) (text string, starts []int, topicOf []int, refs map[int]int) {
	r := rand.New(rand.NewSource(seed))
	const topics = 6
	var vocab [topics][]string
	for t := 0; t < topics; t++ {
		for i := 0; i < 40; i++ {
			vocab[t] = append(vocab[t], fmt.Sprintf("w%d_%d", t, i))
		}
	}
	var sb strings.Builder
	refs = map[int]int{}
	tokens := 0
	for p := 0; p < paras; p++ {
		t := r.Intn(topics)
		starts = append(starts, tokens)
		topicOf = append(topicOf, t)
		n := 60 + r.Intn(40)
		id := fmt.Sprintf("ident%d", p)
		for i := 0; i < n; i++ {
			sb.WriteString(vocab[t][r.Intn(len(vocab[t]))])
			sb.WriteByte(' ')
			tokens++
			if i == 5 {
				sb.WriteString(id + " ")
				tokens++
			}
			if i == 30 && p > 3 && r.Intn(2) == 0 { // reference to an earlier paragraph's identifier
				q := r.Intn(p - 1)
				sb.WriteString(fmt.Sprintf("ident%d ", q))
				tokens++
				refs[p] = q
			}
		}
		sb.WriteString("\n\n")
		tokens += 2
	}
	return sb.String(), starts, topicOf, refs
}

func newTestMem() *Structure {
	cfg := DefaultStructConfig()
	cfg.Seg.BlankPrior = 3
	cfg.Seg.Gamma = 1.5
	cfg.Seg.MinUnit = 20
	return NewStructure(vec.NewHashEmbedder(32), cfg)
}

func TestBoundariesFollowContent(t *testing.T) {
	text, starts, _, _ := makeStream(1, 60)
	m := newTestMem()
	m.Append(text)
	m.Flush()
	if m.NumUnits() < 20 {
		t.Fatalf("too few units %d", m.NumUnits())
	}
	// units tile the stream without gaps or overlaps
	end := 0
	var pred []int
	m.EachUnit(func(u *models.Unit) bool {
		if u.Start < 0 {
			return true
		}
		if u.Start != end {
			t.Fatalf("gap/overlap at %d (unit starts %d)", end, u.Start)
		}
		if len(u.Words) != u.End-u.Start {
			t.Fatalf("unit %d holds %d words for the range [%d,%d)", u.ID, len(u.Words), u.Start, u.End)
		}
		end = u.End
		pred = append(pred, u.Start)
		return true
	})
	if end != m.Tokens() {
		t.Fatalf("tiling ends %d of %d", end, m.Tokens())
	}
	// boundary F1 against the paragraph starts clearly beats fixed blocks
	hit := 0
	for _, s := range starts {
		for _, p := range pred {
			if p >= s-12 && p <= s+12 {
				hit++
				break
			}
		}
	}
	if float64(hit)/float64(len(starts)) < 0.6 {
		t.Fatalf("only %d of %d paragraph starts found", hit, len(starts))
	}
}

// TestGraphInvariants: symmetric-capable rows without self loops within the degree cap; the communities partition the real units (W3.5: the hierarchy of
// the former TestGraphAndHierarchyInvariants is replaced by the Louvain communities of the unit graph).
func TestGraphInvariants(t *testing.T) {
	text, _, _, _ := makeStream(2, 80)
	m := newTestMem()
	m.Append(text)
	m.Flush()
	for u := 0; u < m.NumUnits(); u++ {
		nb := m.Neighbors(int32(u))
		if len(nb) > m.cfg.Aff.MaxDeg {
			t.Fatalf("degree cap broken: %d", len(nb))
		}
		for _, e := range nb {
			if int(e.To) == u {
				t.Fatal("self loop")
			}
			if e.W <= 0 {
				t.Fatalf("edge %d-%d has weight %v", u, e.To, e.W)
			}
		}
	}
	b := newBlockIndex(m)
	c := b.communities()
	seen := map[int32]bool{}
	for _, cm := range c.comms {
		if len(cm.Units) == 0 || !sort.SliceIsSorted(cm.Units, func(i, j int) bool { return cm.Units[i] < cm.Units[j] }) {
			t.Fatalf("community %d: bad unit list", cm.ID)
		}
		inside := false
		for _, u := range cm.Units {
			if seen[u] {
				t.Fatalf("unit %d in two communities", u)
			}
			seen[u] = true
			if c.label[u] != cm.ID {
				t.Fatalf("label of unit %d is %d, community %d", u, c.label[u], cm.ID)
			}
			inside = inside || u == cm.Central
		}
		if !inside {
			t.Fatalf("community %d: central unit %d is not a member", cm.ID, cm.Central)
		}
	}
	if len(seen) != m.NumUnits() {
		t.Fatalf("communities cover %d of %d units", len(seen), m.NumUnits())
	}
	if len(c.comms) < 2 || len(c.comms) >= m.NumUnits() {
		t.Fatalf("degenerate partition: %d communities for %d units", len(c.comms), m.NumUnits())
	}
}

func TestReferenceEdgesAndSpreading(t *testing.T) {
	text, _, _, refs := makeStream(3, 100)
	m := newTestMem()
	m.Append(text)
	m.Flush()
	if len(refs) == 0 {
		t.Skip("no refs")
	}
	// the unit holding the reference should have a path to the unit holding the identifier
	unitWith := func(tok string) []int32 {
		id, ok := m.voc.lookup(tok)
		if !ok {
			return nil
		}
		return m.rareUnits(id)
	}
	linked, total := 0, 0
	for p, q := range refs {
		src := unitWith(fmt.Sprintf("ident%d", p))
		dst := unitWith(fmt.Sprintf("ident%d", q))
		if len(src) == 0 || len(dst) == 0 {
			continue
		}
		total++
		for _, a := range src {
			for _, b := range dst {
				if m.G.Weight(a, b) > 0 {
					linked++
					goto next
				}
			}
		}
	next:
	}
	if total == 0 || float64(linked)/float64(total) < 0.5 {
		t.Fatalf("reference edges recovered %d/%d", linked, total)
	}
	// spreading: activation of a seed reaches its strongest neighbour and decays
	var seed int32 = 5
	nb := m.Neighbors(seed)
	if len(nb) == 0 {
		t.Skip("isolated")
	}
	act := m.G.Spread(map[int32]float32{seed: 1}, 2, 0.5, 64)
	if act[seed] < 1 {
		t.Fatal("seed lost activation")
	}
	for _, e := range nb {
		if act[e.To] <= 0 {
			t.Fatal("neighbour not activated")
		}
	}
	// keep bound respected
	act = m.G.Spread(map[int32]float32{seed: 1}, 3, 0.5, 4)
	if len(act) > 1+3*4 {
		t.Fatalf("activation set too large: %d", len(act))
	}
}

type mockSum struct{ calls int }

func (s *mockSum) Summarize(parts []string) (string, error) {
	s.calls++
	// extractive: the first 6 words of the first part
	return strings.Join(strings.Fields(parts[0])[:6], " "), nil
}

func TestSummariesAndMap(t *testing.T) {
	text, _, _, _ := makeStream(5, 120)
	m := newTestMem()
	m.Append(text)
	m.Flush()
	b := newBlockIndex(m)
	if len(b.pending()) == 0 {
		t.Fatal("no community is ready for a summary")
	}
	s := &mockSum{}
	recs, err := b.runSummaries(s, 1000)
	if err != nil || len(recs) == 0 {
		t.Fatalf("no summaries written: %v %d", err, len(recs))
	}
	if again, _ := b.runSummaries(s, 1000); len(again) != 0 {
		t.Fatalf("summaries not idempotent: %d new", len(again))
	}
	if len(m.sumUnits) != len(recs) {
		t.Fatalf("%d summary units for %d records", len(m.sumUnits), len(recs))
	}
	for _, id := range m.sumUnits {
		if len(m.Neighbors(id)) == 0 {
			t.Fatal("summary unit not linked to its members")
		}
		if len(m.Neighbors(id)) > m.cfg.MaxGroup {
			t.Fatalf("a summary covers %d units, the cap is %d", len(m.Neighbors(id)), m.cfg.MaxGroup)
		}
	}
	mp := b.orientation(120, 12)
	if len(mp) == 0 {
		t.Fatal("empty map")
	}
	words, withSum := 0, 0
	for _, e := range mp {
		words += len(strings.Fields(e.Text))
		if e.Kind != models.MapTopic {
			t.Fatalf("entry kind %q", e.Kind)
		}
		if u, _ := m.Unit(e.Unit); u != nil && u.Start < 0 {
			withSum++
		}
	}
	if words > 120 {
		t.Fatalf("map exceeds budget: %d words", words)
	}
	if withSum == 0 {
		t.Fatal("no map line comes from a summary")
	}
}

func BenchmarkAppendToken(b *testing.B) {
	text, _, _, _ := makeStream(9, 400)
	toks := Tokenize(text)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m := newTestMem()
		for _, t := range toks {
			m.AppendToken(t)
		}
		m.Flush()
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(len(toks)), "ns/token")
}
