package p2b

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	ev "github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadQuestions(t *testing.T) {
	t.Run("reads the questions of a fixture", func(t *testing.T) {
		want := []ev.Q{{ID: "1", Kind: "size", Text: "How many?", Gold: []string{"2"}, Mode: "num", Need: []string{"a.go"}}}
		got, err := LoadQuestions(writeQuestions(t, want))
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})
	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := LoadQuestions(filepath.Join(t.TempDir(), "none.json"))
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})
	t.Run("a damaged file is an error", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "q.json")
		require.NoError(t, os.WriteFile(p, []byte(`[{"id":`), 0o600))
		_, err := LoadQuestions(p)
		assert.Error(t, err)
	})
}

func TestPseudoUseLog(t *testing.T) {
	// 60 units: unit i has the word common, a word of its own and one it shares with its neighbour; a word may occur in 3 units at most
	var units [][]string
	var src []int32
	for i := 0; i < 60; i++ {
		units = append(units, []string{"common", "Own" + coin(i), "pair" + coin(i/2)})
		src = append(src, int32(i/30))
	}
	c := wordCorpus([]string{"one.go", "two.go"}, src, units...)
	ask := func(k int, q ev.Q) []CoRetrieval { return PseudoUseLog(c, []ev.Q{q}, k) }
	t.Run("the units with the best overlap are retrieved, best first", func(t *testing.T) {
		log := ask(8, ev.Q{Text: "Where is own" + coin(5) + " near pair" + coin(2) + "?", Mode: "any", Gold: []string{"nothing"}})
		assert.Equal(t, []CoRetrieval{{Q: 0, Units: []int32{5, 4}}}, log)
	})
	t.Run("at most k units are retrieved", func(t *testing.T) {
		log := ask(3, ev.Q{Text: fmt.Sprintf("pair%s pair%s pair%s", coin(1), coin(2), coin(3))})
		require.Len(t, log, 1)
		assert.Equal(t, []int32{2, 3, 4}, log[0].Units)
	})
	t.Run("words of many units do not retrieve", func(t *testing.T) {
		assert.Empty(t, ask(8, ev.Q{Text: "common"}))
	})
	t.Run("a question with a single unit is no co-retrieval", func(t *testing.T) {
		assert.Empty(t, ask(8, ev.Q{Text: "own" + coin(7)}))
	})
	t.Run("a unit of a needed file grounds the answer", func(t *testing.T) {
		q := ev.Q{Text: "pair" + coin(4), Gold: []string{"nothing"}, Need: []string{"one.go"}}
		assert.True(t, ask(8, q)[0].Grounded)
		q.Need = []string{"two.go", "unknown.go"}
		assert.False(t, ask(8, q)[0].Grounded)
	})
	t.Run("the gold answer in the retrieved text grounds the answer", func(t *testing.T) {
		assert.True(t, ask(8, ev.Q{Text: "pair" + coin(4), Gold: []string{"own" + coin(9)}})[0].Grounded)
	})
	t.Run("the log names the index of the question", func(t *testing.T) {
		log := PseudoUseLog(c, []ev.Q{{Text: "nothing here"}, {Text: "pair" + coin(4)}}, 8)
		require.Len(t, log, 1)
		assert.Equal(t, 1, log[0].Q)
	})
}

func Test_splitWords(t *testing.T) {
	t.Run("lower case identifier runs of at least three characters", func(t *testing.T) {
		assert.Equal(t, []string{"open_store", "err2", "end"}, splitWords("Open_Store(a, err2) -- of END"))
	})
	t.Run("no word", func(t *testing.T) {
		assert.Empty(t, splitWords("a - bc ?"))
		assert.Empty(t, splitWords(""))
	})
}

func TestPairs(t *testing.T) {
	t.Run("every pair of the units of a grounded retrieval", func(t *testing.T) {
		assert.Equal(t, []Pair{{4, 2}, {4, 9}, {2, 9}}, Pairs([]CoRetrieval{{Units: []int32{4, 2, 9}, Grounded: true}}))
	})
	t.Run("ungrounded retrievals give none", func(t *testing.T) {
		assert.Empty(t, Pairs([]CoRetrieval{{Units: []int32{1, 2}}}))
	})
}

func TestSamples(t *testing.T) {
	g := models.DefaultAffinity().NewGraph()
	g.Grow(6)
	for u := int32(1); u < 6; u++ {
		g.Add(u-1, u, models.AffSeq, 1)
	}
	g.Add(0, 3, models.AffSim, 0.5)
	view := g.Snapshot()
	log := []CoRetrieval{{Units: []int32{3, 0}, Grounded: true}, {Units: []int32{0, 3}, Grounded: true}, {Units: []int32{5, 0}, Grounded: true}, {Units: []int32{1, 2}}}
	t.Run("one positive per distinct pair and as many negatives", func(t *testing.T) {
		var pos, neg []affinity.Sample
		for _, s := range Samples(view, log, 1) {
			if s.Y == 1 {
				pos = append(pos, s)
			} else {
				neg = append(neg, s)
			}
		}
		assert.ElementsMatch(t, []affinity.Sample{{X: []float32{0, 0.5, 0, 0}, Y: 1}, {X: []float32{0, 0, 0, 0}, Y: 1}}, pos, "a pair without an edge has zero channels")
		require.Len(t, neg, 2)
		for _, s := range neg {
			assert.Equal(t, []float32{1, 0, 0, 0}, s.X, "negatives are graph edges that were not retrieved together")
		}
	})
	t.Run("the same seed gives the same samples", func(t *testing.T) {
		assert.Equal(t, Samples(view, log, 5), Samples(view, log, 5))
	})
	t.Run("a graph whose edges were all retrieved together gives no negatives", func(t *testing.T) {
		g := models.DefaultAffinity().NewGraph()
		g.Grow(2)
		g.Add(0, 1, models.AffSeq, 1)
		got := Samples(g.Snapshot(), []CoRetrieval{{Units: []int32{0, 1}, Grounded: true}}, 1)
		assert.Equal(t, []affinity.Sample{{X: []float32{1, 0, 0, 0}, Y: 1}}, got)
	})
	t.Run("a log without grounded retrievals gives no samples", func(t *testing.T) {
		assert.Empty(t, Samples(view, log[3:], 1))
	})
}
