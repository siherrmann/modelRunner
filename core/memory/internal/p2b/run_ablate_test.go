package p2b

import (
	"bytes"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestContext_variantGraph(t *testing.T) {
	c := wordCorpus([]string{"a"}, []int32{0, 0, 0}, []string{"alpha"}, []string{"beta"}, []string{"gamma"})
	x := NewContext(c, models.DefaultAffinity(), make([][]Nbr, 3))
	t.Run("hand weights score the selected channels", func(t *testing.T) {
		g := x.variantGraph(AllChannels, nil, nil)
		to, w := g.Row(0)
		assert.Equal(t, []int32{1}, to)
		assert.Equal(t, []float32{float32(x.Spec.Hand[0])}, w)
	})
	t.Run("given weights replace them", func(t *testing.T) {
		g := x.variantGraph(Channels{true, false, false, true}, []Pair{{0, 2}}, &affinity.Weights{Names: x.Spec.Names, W: []float64{0.25, 0, 0, 2}})
		to, w := g.Row(0)
		got := map[int32]float32{}
		for i := range to {
			got[to[i]] = w[i]
		}
		assert.Equal(t, map[int32]float32{1: 0.25, 2: 2}, got)
	})
}

func Test_splitLog(t *testing.T) {
	t.Run("alternating disjoint halves", func(t *testing.T) {
		a, b := splitLog([]CoRetrieval{{Q: 0}, {Q: 1}, {Q: 2}})
		assert.Equal(t, []CoRetrieval{{Q: 0}, {Q: 2}}, a)
		assert.Equal(t, []CoRetrieval{{Q: 1}}, b)
	})
	t.Run("an empty log", func(t *testing.T) {
		a, b := splitLog(nil)
		assert.Empty(t, a)
		assert.Empty(t, b)
	})
}

func TestRunAblate(t *testing.T) {
	x := topicContext(t)
	t.Run("measures every channel set and the use channel on both arrivals", func(t *testing.T) {
		var b bytes.Buffer
		RunAblate(&b, x, writeQuestions(t, topicQuestions()), 60, 4, 1)
		out := b.String()
		for _, l := range []string{"arrival", "provenance (source, position)", "communities: seq only", "communities: sim only", "communities: ref only", "communities: sim+ref (no seq)",
			"communities: seq+ref (no sim)", "communities: seq+sim (no ref)", "provenance(dir) + communities(all)", "communities: seq+sim+ref+use, w_use 0.5 hand", "communities: use only (w_use 1)"} {
			assert.Len(t, tableRows(out, l), 2, l)
		}
		assert.Contains(t, out, "12 of 12 fixture questions give a co-retrieval of 8 units (lexical retriever), 12 grounded; half A (6 questions,")
		all, today := tableRows(out, "communities: seq+sim+ref (all three recorded channels)"), tableRows(out, "communities: seq+sim+ref (w_use 0, today)")
		require.Len(t, all, 2)
		require.Len(t, today, 2)
		for i := range all {
			assert.Equal(t, all[i][1:], today[i][1:], "the same graph on the same scenario measures the same")
		}
	})
	t.Run("an unreadable fixture leaves the channel ablations and says so", func(t *testing.T) {
		var b bytes.Buffer
		RunAblate(&b, x, filepath.Join(t.TempDir(), "none.json"), 60, 4, 1)
		assert.Len(t, tableRows(b.String(), "communities: seq only"), 2)
		assert.Contains(t, b.String(), "use channel: fixture unreadable")
		assert.NotContains(t, b.String(), "SMOKE TEST")
	})
}

func TestRunLearn(t *testing.T) {
	x := topicContext(t)
	t.Run("calibrates over the grid and compares learned with hand weights", func(t *testing.T) {
		var b bytes.Buffer
		RunLearn(&b, x, writeQuestions(t, topicQuestions()), 60, 4, 1)
		out := b.String()
		grid := 0
		best, bestLoss := "", 0.0
		for _, l2 := range []string{"0.00", "0.05", "0.30", "1.00", "3.00"} {
			for _, r := range tableRows(out, l2) {
				grid++
				drift, err := strconv.ParseFloat(r[2], 64)
				require.NoError(t, err)
				loss, err := strconv.ParseFloat(r[3], 64)
				require.NoError(t, err)
				if drift <= 0.2 && (best == "" || loss < bestLoss) {
					best, bestLoss = "Selected: L2 "+l2+", lr "+r[1], loss
				}
			}
		}
		assert.Equal(t, 15, grid)
		require.NotEmpty(t, best, "a strong regularisation keeps the weights at the prior when the labels are noise")
		assert.Contains(t, out, best)
		assert.Len(t, tableRows(out, "communities: hand weights (1, 0.6, 0.5, 0)"), 2)
		assert.Contains(t, out, "### interleaved-4 arrival, learned vs hand")
	})
	t.Run("an unreadable fixture trains nothing", func(t *testing.T) {
		var b bytes.Buffer
		RunLearn(&b, x, filepath.Join(t.TempDir(), "none.json"), 60, 4, 1)
		assert.Contains(t, b.String(), "fixture unreadable")
		assert.NotContains(t, b.String(), "| L2 |")
	})
}

func Test_fit(t *testing.T) {
	names, prior := []string{"a", "b"}, []float64{0.5, 0.5}
	var s []affinity.Sample
	for i := 0; i < 100; i++ {
		s = append(s, affinity.Sample{X: []float32{float32(i % 2), 1}, Y: float32(i % 2)})
	}
	t.Run("more passes lower the loss and raise the weight of the signal", func(t *testing.T) {
		one, many := affinity.NewCombiner(names, prior, 0), affinity.NewCombiner(names, prior, 0)
		l1, l60 := fit(one, s, 0.1, 1), fit(many, s, 0.1, 60)
		assert.Less(t, l60, l1)
		assert.Greater(t, many.W[0], many.W[1])
	})
	t.Run("no samples leave the prior", func(t *testing.T) {
		c := affinity.NewCombiner(names, prior, 0)
		assert.Zero(t, fit(c, nil, 0.1, 3))
		assert.Equal(t, prior, c.W)
	})
}

func Test_maxDrift(t *testing.T) {
	c := affinity.NewCombiner([]string{"a", "b"}, []float64{1, 0.5}, 0)
	t.Run("a new combiner has not moved", func(t *testing.T) { assert.Zero(t, maxDrift(c)) })
	t.Run("the largest distance from the prior in either direction", func(t *testing.T) {
		c.W = []float64{0.25, 0.75}
		assert.InDelta(t, 0.75, maxDrift(c), 1e-12)
	})
}
