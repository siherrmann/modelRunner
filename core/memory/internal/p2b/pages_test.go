package p2b

import (
	"bytes"
	"slices"
	"testing"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// sortedCopy is o in ascending order.
func sortedCopy(o []int32) []int32 {
	s := slices.Clone(o)
	slices.Sort(s)
	return s
}

func TestNewScenario(t *testing.T) {
	x := topicContext(t)
	n := x.C.N()
	t.Run("sequential arrival keeps the corpus order", func(t *testing.T) {
		sc := NewScenario(x.C, x.HandCSR, 0, 50, 1)
		assert.Equal(t, "sequential", sc.Name)
		assert.Nil(t, sc.Perm)
		assert.Same(t, x.HandCSR, sc.WG)
		assert.Equal(t, x.C.Text, sc.Text)
		assert.Equal(t, 50, sc.W.Q())
		for v := 0; v < n; v++ {
			assert.Equal(t, 16+uint32(x.HandCSR.Deg(int32(v)))*8+x.C.Text[v], sc.Size[v])
		}
	})
	t.Run("interleaved arrival relabels units, texts and graph", func(t *testing.T) {
		sc := NewScenario(x.C, x.HandCSR, 4, 50, 1)
		assert.Equal(t, "interleaved-4", sc.Name)
		require.Len(t, sc.Perm, n)
		assert.NotEqual(t, page.ArrivalOrder(n), sc.Perm)
		for v := int32(0); v < int32(n); v++ {
			old := sc.Perm[v]
			assert.Equal(t, v, sc.Inv[old])
			assert.Equal(t, x.C.Text[old], sc.Text[v])
			assert.Equal(t, x.HandCSR.Deg(old), sc.WG.Deg(v))
		}
	})
}

func TestScenario_old(t *testing.T) {
	t.Run("identity without a permutation", func(t *testing.T) { assert.Equal(t, int32(3), (&Scenario{}).old(3)) })
	t.Run("the corpus unit of an arrival label", func(t *testing.T) {
		assert.Equal(t, int32(7), (&Scenario{Perm: []int32{5, 7}}).old(1))
	})
}

func TestScenario_Relabel(t *testing.T) {
	b := graph.NewBuilder(3)
	b.Add(0, 1, 2)
	g := b.Build()
	t.Run("sequential arrival keeps the graph", func(t *testing.T) { assert.Same(t, g, (&Scenario{}).Relabel(g)) })
	t.Run("edges move to the new labels with their weight", func(t *testing.T) {
		r := (&Scenario{Perm: []int32{2, 0, 1}, Inv: []int32{1, 2, 0}}).Relabel(g)
		to, w := r.Row(1)
		assert.Equal(t, []int32{2}, to)
		assert.Equal(t, []float32{2}, w)
		assert.Zero(t, r.Deg(0))
	})
}

func Test_interleavePerm(t *testing.T) {
	c := &Corpus{Start: make([]int32, 40), Src: make([]int32, 40)}
	for i := range c.Src {
		c.Src[i] = int32(i / 10)
	}
	t.Run("a permutation that keeps the order inside every source", func(t *testing.T) {
		p := interleavePerm(c, 2, 3)
		assert.Equal(t, page.ArrivalOrder(40), sortedCopy(p))
		last := map[int32]int32{}
		for _, v := range p {
			if prev, ok := last[c.Src[v]]; ok {
				assert.Greater(t, v, prev)
			}
			last[c.Src[v]] = v
		}
	})
	t.Run("one active source is written without interruption", func(t *testing.T) {
		p := interleavePerm(c, 1, 3)
		for i := 0; i < 40; i += 10 {
			for j := 1; j < 10; j++ {
				assert.Equal(t, p[i]+int32(j), p[i+j])
			}
		}
	})
	t.Run("the same seed gives the same arrival", func(t *testing.T) {
		assert.Equal(t, interleavePerm(c, 3, 9), interleavePerm(c, 3, 9))
	})
}

func TestScenario_Arrival(t *testing.T) {
	t.Run("the labels in order", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 2}, (&Scenario{C: &Corpus{Start: make([]int32, 3)}}).Arrival())
	})
}

func TestScenario_Random(t *testing.T) {
	t.Run("a repeatable permutation that is not the arrival order", func(t *testing.T) {
		sc := &Scenario{C: &Corpus{Start: make([]int32, 50)}}
		o := sc.Random()
		assert.Equal(t, o, sc.Random())
		assert.NotEqual(t, sc.Arrival(), o)
		assert.Equal(t, sc.Arrival(), sortedCopy(o))
	})
}

func TestScenario_Provenance(t *testing.T) {
	c := &Corpus{Start: make([]int32, 3)}
	t.Run("sequential arrival is the provenance order", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 2}, (&Scenario{C: c}).Provenance())
	})
	t.Run("interleaved arrival lists the labels in feed order", func(t *testing.T) {
		assert.Equal(t, []int32{1, 2, 0}, (&Scenario{C: c, Perm: []int32{2, 0, 1}, Inv: []int32{1, 2, 0}}).Provenance())
	})
}

// twoCliques are the communities {0, 2, 4} and {1, 3, 5}.
func twoCliques() *graph.Graph {
	b := graph.NewBuilder(6)
	for u := int32(0); u < 6; u++ {
		for v := u + 2; v < 6; v += 2 {
			b.Add(u, v, 1)
		}
	}
	return b.Build()
}

func TestScenario_Louvain(t *testing.T) {
	t.Run("communities are contiguous", func(t *testing.T) {
		o := (&Scenario{}).Louvain(twoCliques())
		require.Len(t, o, 6)
		for _, half := range [][]int32{o[:3], o[3:]} {
			assert.Equal(t, half[0]%2, half[1]%2)
			assert.Equal(t, half[0]%2, half[2]%2)
		}
		assert.Equal(t, []int32{0, 1, 2, 3, 4, 5}, sortedCopy(o))
	})
}

func TestScenario_ProvLouvain(t *testing.T) {
	c := &Corpus{Start: make([]int32, 6), Files: []string{"b/x/1.go", "a/y/2.go", "a/z/3.go"}, Src: []int32{0, 0, 1, 1, 2, 2}}
	t.Run("whole directories in path order", func(t *testing.T) {
		o := (&Scenario{C: c}).ProvLouvain(twoCliques(), 0)
		assert.Equal(t, []int32{2, 3}, sortedCopy(o[:2]))
		assert.Equal(t, []int32{4, 5}, sortedCopy(o[2:4]))
		assert.Equal(t, []int32{0, 1}, sortedCopy(o[4:]))
	})
	t.Run("communities order the units inside a path prefix", func(t *testing.T) {
		o := (&Scenario{C: c}).ProvLouvain(twoCliques(), 1)
		assert.Equal(t, []int32{2, 3, 4, 5}, sortedCopy(o[:4]))
		assert.Equal(t, o[0]%2, o[1]%2, "the units of a community stay together")
		assert.Equal(t, o[2]%2, o[3]%2)
	})
	t.Run("arrival labels are mapped to their source", func(t *testing.T) {
		sc := &Scenario{C: c, Perm: []int32{5, 4, 3, 2, 1, 0}, Inv: []int32{5, 4, 3, 2, 1, 0}}
		assert.Equal(t, []int32{4, 5}, sortedCopy(sc.ProvLouvain(twoCliques(), 0)[4:]))
	})
}

func Test_groupKey(t *testing.T) {
	for _, c := range []struct {
		name, file string
		depth      int
		want       string
	}{
		{"depth 0 is the whole directory", "a/b/c/x.go", 0, "a/b/c"},
		{"the first segments", "a/b/c/x.go", 2, "a/b"},
		{"a directory that is less deep", "a/x.go", 2, "a"},
		{"a file at the root", "x.go", 0, ""},
		{"a file at the root with a depth", "x.go", 2, ""},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, groupKey(c.file, c.depth)) })
	}
}

func TestScenario_Pack(t *testing.T) {
	x := topicContext(t)
	sc := x.Scenario(4, 80, 1)
	t.Run("every unit gets a page and the measures are in range", func(t *testing.T) {
		r := sc.Pack("arrival", sc.Arrival())
		assert.Equal(t, "arrival", r.Name)
		var bytes uint32
		for _, s := range sc.Size {
			bytes += s
		}
		assert.GreaterOrEqual(t, r.Pages, int(bytes/PageBytes))
		assert.Len(t, r.Layout.Page, x.C.N())
		assert.GreaterOrEqual(t, r.Mean, 1.0)
		assert.LessOrEqual(t, r.P50, r.P99)
		assert.LessOrEqual(t, r.P99, float64(r.Pages))
		assert.GreaterOrEqual(t, r.Cut, 0.0)
		assert.LessOrEqual(t, r.Cut, 1.0)
	})
	t.Run("a layout by source cuts fewer edges than a random one", func(t *testing.T) {
		assert.Less(t, sc.Pack("provenance", sc.Provenance()).Cut, sc.Pack("random", sc.Random()).Cut)
	})
}

func TestTable(t *testing.T) {
	t.Run("a title, a header and a row per layout", func(t *testing.T) {
		var b bytes.Buffer
		Table(&b, "### title", []Result{{Name: "one", Pages: 3, Mean: 1.234, P50: 1, P99: 2, ReadAmp: 4.56, Miss1: 0.5, Cut: 0.1234, Cover8: 0.75}, {Name: "two"}})
		assert.Contains(t, b.String(), "\n### title\n\n| layout | pages |")
		assert.Equal(t, [][]string{{"one", "3", "1.23", "1", "2", "4.6", "0.50", "0.123", "0.75"}}, tableRows(b.String(), "one"))
		assert.Len(t, tableRows(b.String(), "two"), 1)
	})
}
