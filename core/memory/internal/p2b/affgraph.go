package p2b

import (
	"math"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Pair is one co-retrieval of two units (the unit of the use channel).
type Pair struct{ U, V int32 }

// Channels selects which affinity channels a graph variant records.
type Channels [models.AffChannels]bool

// AllChannels is seq+sim+ref (use needs a log and is added explicitly).
var AllChannels = Channels{true, true, true, false}

// Name renders a channel set ("seq+sim+ref").
func (ch Channels) Name() string {
	names := []string{"seq", "sim", "ref", "use"}
	s := ""
	for i, on := range ch {
		if on {
			if s != "" {
				s += "+"
			}
			s += names[i]
		}
	}
	return s
}

func isWord(w string) bool {
	if len(w) <= 2 {
		return false
	}
	c := w[0]
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// BuildAffinity replays emergent.Memory.linkUnit unit by unit into a fresh affinity graph with the hand weights of spec, recording channel
// VALUES (seq 1, sim cos, ref idf/log(n+2)); the score is the weighted sum, as the emergent Dyn graph's single scalar. knn is Corpus.KNN(spec.KNN,
// spec.MinSim). Channels not selected are not recorded at all (the graph is built from the selected channels only, eviction included). use pairs
// (co-retrievals) are appended after the replay with value 1 when ch[AffUse].
func BuildAffinity(c *Corpus, spec models.AffinitySpec, knn [][]Nbr, ch Channels, use []Pair) *affinity.Graph {
	g := spec.NewGraph()
	n := c.N()
	g.Grow(n)
	df := make([]int32, len(c.Words))
	post := make([][]int32, len(c.Words))
	seen := make([]int32, len(c.Words)) // unit+1 of the last visit
	for i := 0; i < n; i++ {
		u := int32(i)
		if ch[models.AffSeq] && i > 0 {
			g.Add(u-1, u, models.AffSeq, 1)
		}
		if ch[models.AffSim] {
			for _, nb := range knn[i] {
				g.Add(u, nb.ID, models.AffSim, nb.S)
			}
		}
		nn := float64(i + 1) // len(Units) after the append, as in linkUnit
		for _, id := range c.Unit(i) {
			if seen[id] == u+1 {
				continue
			}
			seen[id] = u + 1
			df[id]++
			if !isWord(c.Words[id]) || int(df[id]) > spec.RareDF {
				continue
			}
			if ch[models.AffRef] {
				idf := float32(math.Log((nn + 1) / float64(df[id])))
				p := post[id]
				if len(p) > spec.PostCap {
					p = p[len(p)-spec.PostCap:]
				}
				x := idf / float32(math.Log(nn+2))
				for _, o := range p {
					g.Add(u, o, models.AffRef, x)
				}
			}
			post[id] = append(post[id], u)
		}
	}
	if ch[models.AffUse] {
		for _, p := range use {
			g.Add(p.U, p.V, models.AffUse, 1)
		}
	}
	return g
}

// NeighbourEquality compares the neighbour SETS of an affinity graph with the emergent Dyn graph recorded in the corpus: it returns the number of
// rows with a different set, the total number of rows, and the fraction of directed entries that agree. The replay differs from the memory only in
// the (random) visit order of the tokens of a unit and in float summation order, so a tiny deviation is expected.
func NeighbourEquality(c *Corpus, v *affinity.View) (diffRows, rows int, agree float64) {
	var same, tot int
	for u := 0; u < c.N(); u++ {
		want := map[int32]bool{}
		for _, t := range c.EmRows[u] {
			want[t] = true
		}
		got := map[int32]bool{}
		for _, e := range v.Neighbors(int32(u)) {
			got[e.To] = true
		}
		eq := len(want) == len(got)
		for t := range want {
			if got[t] {
				same++
			} else {
				eq = false
			}
		}
		tot += max(len(want), len(got))
		if !eq {
			diffRows++
		}
	}
	return diffRows, c.N(), float64(same) / float64(max(tot, 1))
}
