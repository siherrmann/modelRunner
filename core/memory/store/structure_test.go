package store

import (
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// centIDs lists the units eachCentroid offers for v, ascending.
func centIDs(m *Structure, v []float32, pages, scanAll int) []int32 {
	var ids []int32
	m.eachCentroid(v, pages, scanAll, func(id int32, _ byte, cent []float32) { ids = append(ids, id) })
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

func TestStructure_eachCentroid(t *testing.T) {
	t.Run("beyond the limit only the closest pages and the newest one are scanned", func(t *testing.T) {
		m := layeredEnv(t).pm.idx.bi.M
		u, ok := m.Unit(0)
		require.True(t, ok)
		all := centIDs(m, u.Cent, 1, 1000)
		assert.Len(t, all, m.nUnits)
		assert.Equal(t, all, centIDs(m, u.Cent, 1000, 1), "enough pages: every unit")
		scores := m.disk.pageScores(u.Cent)
		best := scores[0]
		for _, s := range scores {
			if s.s > best.s {
				best = s
			}
		}
		var want []int32
		m.disk.eachCent(map[pageRef]struct{}{best.ref: {}}, func(id int32, _ byte, _ []float32) { want = append(want, id) })
		for _, x := range m.tail {
			want = append(want, x.ID)
		}
		assert.Equal(t, want, centIDs(m, u.Cent, 1, 1))
		assert.Contains(t, want, int32(0))
		assert.Less(t, len(want), len(all))
	})
	t.Run("without a tail the newest sealed page is scanned", func(t *testing.T) {
		e := layeredEnv(t)
		require.NoError(t, e.m.Global().Flush())
		m := e.pm.idx.bi.M
		require.Empty(t, m.tail)
		ids := centIDs(m, make([]float32, 64), 0, 1)
		require.NotEmpty(t, ids)
		assert.Equal(t, int32(m.nUnits-1), ids[len(ids)-1])
		assert.Less(t, len(ids), m.nUnits)
	})
	t.Run("a long tail is routed by its pages", func(t *testing.T) {
		pm := ramMem()
		m := pm.idx.bi.M
		one := func(k int) []float32 { v := make([]float32, m.emb.Dim()); v[k] = 1; return v }
		for i := range 3 * tailPageUnits {
			m.install(&models.Unit{ID: int32(i), Cent: one(i / tailPageUnits)})
		}
		ids := centIDs(m, one(0), 1, 1)
		assert.Len(t, ids, 2*tailPageUnits)
		assert.Equal(t, int32(0), ids[0])
		assert.Equal(t, int32(2*tailPageUnits), ids[tailPageUnits], "the second page is left out")
	})
	t.Run("removed units are no candidates", func(t *testing.T) {
		m := layeredEnv(t).pm.idx.bi.M
		m.deadU[0] = struct{}{}
		assert.NotContains(t, centIDs(m, make([]float32, 64), 1, 1000), int32(0))
	})
}

func TestStructure_refine(t *testing.T) {
	t.Run("switched off the boundary stays", func(t *testing.T) {
		cfg := DefaultStructConfig()
		cfg.Seg.RefineR = 0
		assert.Equal(t, 42, NewStructure(vec.NewHashEmbedder(16), cfg).refine(0, 42))
	})
}

func TestStructure_Unit(t *testing.T) {
	m := layeredEnv(t).pm.idx.bi.M
	t.Run("sealed and tail units", func(t *testing.T) {
		for _, id := range []int32{0, int32(m.nUnits - 1)} {
			u, ok := m.Unit(id)
			require.True(t, ok)
			assert.Equal(t, id, u.ID)
			assert.NotEmpty(t, m.UnitText(id))
		}
	})
	t.Run("unknown and removed units", func(t *testing.T) {
		m.deadU[1] = struct{}{}
		for _, id := range []int32{-1, 1, int32(m.nUnits)} {
			_, ok := m.Unit(id)
			assert.False(t, ok)
			assert.Empty(t, m.UnitText(id))
		}
	})
	t.Run("a sealed unit without its files", func(t *testing.T) {
		r := &Structure{nUnits: 3, sealed: 3}
		_, ok := r.Unit(1)
		assert.False(t, ok)
	})
}

func TestStructure_EachUnit(t *testing.T) {
	m := layeredEnv(t).pm.idx.bi.M
	visit := func(stop int) (ids []int32) {
		m.EachUnit(func(u *models.Unit) bool { ids = append(ids, u.ID); return len(ids) != stop })
		return ids
	}
	t.Run("in id order over runs and tail", func(t *testing.T) {
		ids := visit(-1)
		require.Len(t, ids, m.nUnits)
		assert.True(t, sort.SliceIsSorted(ids, func(i, j int) bool { return ids[i] < ids[j] }))
	})
	t.Run("the visitor stops in a run and in the tail", func(t *testing.T) {
		assert.Len(t, visit(1), 1)
		assert.Len(t, visit(m.sealed+1), m.sealed+1)
	})
	t.Run("removed units are skipped", func(t *testing.T) {
		m.deadU[0], m.deadU[int32(m.nUnits-1)] = struct{}{}, struct{}{}
		assert.Len(t, visit(-1), m.nUnits-2)
	})
}

func TestStructure_Intern(t *testing.T) {
	t.Run("the same word has one id", func(t *testing.T) {
		m := newTestMem()
		id := m.Intern("lantern")
		assert.Equal(t, id, m.Intern("lantern"))
		assert.NotEqual(t, id, m.Intern("harbour"))
	})
}

func TestStructure_Word(t *testing.T) {
	t.Run("the string of an id", func(t *testing.T) {
		m := newTestMem()
		assert.Equal(t, "lantern", m.Word(m.Intern("lantern")))
	})
}

func TestStructure_Lookup(t *testing.T) {
	t.Run("does not add the word", func(t *testing.T) {
		m := newTestMem()
		_, ok := m.Lookup("lantern")
		assert.False(t, ok)
		id := m.Intern("lantern")
		got, ok := m.Lookup("lantern")
		assert.True(t, ok)
		assert.Equal(t, id, got)
	})
}

func TestStructure_DF(t *testing.T) {
	t.Run("units, not occurrences", func(t *testing.T) {
		m := newTestMem()
		m.Append("lantern lantern lantern harbour gate")
		m.Flush()
		id, ok := m.Lookup("lantern")
		require.True(t, ok)
		assert.Equal(t, 1, m.NumUnits())
		assert.Equal(t, 1, m.DF(id))
	})
}

func TestStructure_Retrieve(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(40))
	settled(pm).Close()
	m := pm.idx.bi.M
	o := DefaultRetrieve()
	t.Run("the unit with the rare word is a seed", func(t *testing.T) {
		hits := m.Retrieve("zqmark7xx", o)
		require.NotEmpty(t, hits)
		assert.LessOrEqual(t, len(hits), o.Budget)
		found := false
		for _, h := range hits {
			found = found || h.Seed && strings.Contains(m.UnitText(h.ID), "zqmark7xx")
		}
		assert.True(t, found)
	})
	t.Run("without steps only the seeds", func(t *testing.T) {
		o := o
		o.Steps = 0
		for _, h := range m.Retrieve("zqmark7xx", o) {
			assert.True(t, h.Seed)
		}
	})
	t.Run("another expansion replaces the graph", func(t *testing.T) {
		o := o
		o.Spread = func(map[int32]float32) map[int32]float32 { return map[int32]float32{3: 1, 2: 1, 5: 2} }
		assert.Equal(t, []int32{5, 2, 3}, hitIDs(m.Retrieve("zqmark7xx", o)))
	})
	t.Run("removed units are no hits", func(t *testing.T) {
		assert.Empty(t, (&Structure{deadU: map[int32]struct{}{1: {}}}).hits(nil, map[int32]float32{1: 1}, 5))
	})
}
