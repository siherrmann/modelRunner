package p2b

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/gpuer/core/intconv"
	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// LoadQuestions reads the R2 fixture.
func LoadQuestions(path string) ([]ev.Q, error) {
	b, err := os.ReadFile(path) // #nosec G304 -- the evaluation reads the repository and files the user names
	if err != nil {
		return nil, err
	}
	var qs []ev.Q
	return qs, json.Unmarshal(b, &qs)
}

// CoRetrieval is one pseudo outcome: the units a question retrieves together and whether the answer was grounded.
type CoRetrieval struct {
	Q        int
	Units    []int32
	Grounded bool
}

// PseudoUseLog builds a SYNTHETIC use log from the fixture questions: every question retrieves its k best units by idf-weighted overlap of the
// question words with the unit terms (a lexical retriever, no model), and the answer counts as grounded when one retrieved unit belongs to a file named in
// q.Need or the retrieved texts contain the gold answer (q.Score). It stands in for the outcome log of the real system (W6) and is meant ONLY as a smoke test of the use channel and of the combiner: it
// is not usage data and the numbers derived from it are not evidence about real usage.
func PseudoUseLog(c *Corpus, qs []ev.Q, k int) []CoRetrieval {
	n := c.N()
	post := map[uint32][]int32{}
	for i := 0; i < n; i++ {
		for _, t := range c.Terms[i] {
			post[t] = append(post[t], int32(i))
		}
	}
	lc := map[string][]uint32{}
	for id, w := range c.Words {
		if len(w) >= 3 {
			lc[strings.ToLower(w)] = append(lc[strings.ToLower(w)], uint32(id))
		}
	}
	fileIdx := map[string]int32{}
	for i, f := range c.Files {
		fileIdx[f] = int32(i)
	}
	var out []CoRetrieval
	for qi, q := range qs {
		score := map[int32]float64{}
		for _, w := range splitWords(q.Text) {
			for _, id := range lc[w] {
				p := post[id]
				if len(p) == 0 || len(p) > n/20 {
					continue
				}
				idf := math.Log(float64(n) / float64(len(p)))
				for _, u := range p {
					score[u] += idf
				}
			}
		}
		type su struct {
			u int32
			s float64
		}
		var all []su
		for u, s := range score {
			all = append(all, su{u, s})
		}
		sort.Slice(all, func(i, j int) bool { return all[i].s > all[j].s || (all[i].s == all[j].s && all[i].u < all[j].u) })
		cr := CoRetrieval{Q: qi}
		for i := 0; i < len(all) && i < k; i++ {
			cr.Units = append(cr.Units, all[i].u)
		}
		for _, u := range cr.Units {
			for _, nd := range q.Need {
				if fi, ok := fileIdx[nd]; ok && c.Src[u] == fi {
					cr.Grounded = true
				}
			}
		}
		if !cr.Grounded && len(cr.Units) > 0 { // otherwise: a retrieved unit text already contains the gold answer
			var sb strings.Builder
			for _, u := range cr.Units {
				for _, t := range c.Unit(int(u)) {
					sb.WriteString(c.Words[t])
					sb.WriteByte(' ')
				}
			}
			cr.Grounded = q.Score(sb.String()) == 1
		}
		if len(cr.Units) >= 2 {
			out = append(out, cr)
		}
	}
	return out
}

func splitWords(s string) []string {
	var out []string
	st := -1
	for i := 0; i <= len(s); i++ {
		w := i < len(s) && (s[i] == '_' || s[i] >= '0' && s[i] <= '9' || s[i] >= 'a' && s[i] <= 'z' || s[i] >= 'A' && s[i] <= 'Z')
		if w && st < 0 {
			st = i
		}
		if !w && st >= 0 {
			if i-st >= 3 {
				out = append(out, strings.ToLower(s[st:i]))
			}
			st = -1
		}
	}
	return out
}

// Pairs expands the grounded co-retrievals into unit pairs (the Add calls of the use channel).
func Pairs(log []CoRetrieval) []Pair {
	var ps []Pair
	for _, cr := range log {
		if !cr.Grounded {
			continue
		}
		for i := 0; i < len(cr.Units); i++ {
			for j := i + 1; j < len(cr.Units); j++ {
				ps = append(ps, Pair{cr.Units[i], cr.Units[j]})
			}
		}
	}
	return ps
}

// hasOther reports whether the graph has an edge that is not in pos.
func hasOther(view *affinity.View, pos map[Pair]bool) bool {
	for u := range intconv.To[int32](view.N()) {
		for _, e := range view.Neighbors(u) {
			if !pos[Pair{min(u, e.To), max(u, e.To)}] {
				return true
			}
		}
	}
	return false
}

// Samples builds combiner training samples over a graph view: positives are the co-retrieved grounded pairs of log (label 1), negatives equally many
// pairs sampled from the graph's own edges that were NOT co-retrieved (label 0). X are the channel values of the edge in view (zeros when there is
// no edge). A graph whose edges were all co-retrieved gives no negatives. Deterministic for a seed.
func Samples(view *affinity.View, log []CoRetrieval, seed int64) []affinity.Sample {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	pos := map[Pair]bool{}
	var out []affinity.Sample
	xs := func(u, v int32) []float32 {
		if ch := view.Channels(u, v); ch != nil {
			return append([]float32(nil), ch...)
		}
		return make([]float32, models.AffChannels)
	}
	for _, p := range Pairs(log) {
		a, b := min(p.U, p.V), max(p.U, p.V)
		pos[Pair{a, b}] = true
	}
	var plist []Pair
	for p := range pos {
		plist = append(plist, p)
	}
	sort.Slice(plist, func(i, j int) bool {
		return plist[i].U < plist[j].U || (plist[i].U == plist[j].U && plist[i].V < plist[j].V)
	})
	for _, p := range plist {
		out = append(out, affinity.Sample{X: xs(p.U, p.V), Y: 1})
	}
	n := view.N()
	negatives := len(plist)
	if !hasOther(view, pos) {
		negatives = 0
	}
	for neg := 0; neg < negatives; {
		u := intconv.To[int32](rng.Intn(n))
		nb := view.Neighbors(u)
		if len(nb) == 0 {
			continue
		}
		v := nb[rng.Intn(len(nb))].To
		if pos[Pair{min(u, v), max(u, v)}] {
			continue
		}
		out = append(out, affinity.Sample{X: xs(u, v), Y: 0})
		neg++
	}
	rng.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}
