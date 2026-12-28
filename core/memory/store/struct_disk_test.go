package store

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func Test_decUnitRec(t *testing.T) {
	u := &models.Unit{ID: 7, Start: 3, End: 9, Cent: []float32{1, -2}, Rare: []uint32{4}, Words: []uint32{4, 300}, Blocks: []uint64{1 << 40}, BlockOff: []int32{0}, Text: "x"}
	rec := encUnitRec(u, 5)
	t.Run("round trip", func(t *testing.T) {
		got, birth, err := decUnitRec(7, rec, 2)
		require.NoError(t, err)
		assert.Equal(t, u, got)
		assert.Equal(t, models.Epoch(5), birth)
	})
	t.Run("every cut record is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(rec, func(b []byte) error { _, _, err := decUnitRec(7, b, 2); return err }))
	})
}

func Test_decRow(t *testing.T) {
	to, x := []int32{3, 9}, []float32{1, 0, 0, 2, 0, 0, 0.5, 0}
	b := encRow(to, x, 4)
	t.Run("round trip", func(t *testing.T) {
		gt, gx, err := decRow(b, 4)
		require.NoError(t, err)
		assert.Equal(t, to, gt)
		assert.Equal(t, x, gx)
	})
	t.Run("every cut row is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(b, func(b []byte) error { _, _, err := decRow(b, 4); return err }))
	})
	t.Run("an impossible count", func(t *testing.T) {
		_, _, err := decRow([]byte{200, 1}, 4)
		assert.ErrorIs(t, err, errShort)
	})
}

func Test_decIDs(t *testing.T) {
	t.Run("round trip behind existing ids", func(t *testing.T) {
		assert.Equal(t, []int32{1, 5, 6, 900}, decIDs(encIDs([]int32{5, 6, 900}), []int32{1}))
	})
	t.Run("a cut list keeps the whole entries", func(t *testing.T) {
		b := encIDs([]int32{5, 900})
		assert.Equal(t, []int32{5}, decIDs(b[:len(b)-1], nil))
	})
}

func TestUnitDisk_unit(t *testing.T) {
	d := layeredEnv(t).pm.idx.bi.M.disk
	t.Run("a unit of a run", func(t *testing.T) {
		u, err := d.unit(0)
		require.NoError(t, err)
		assert.Len(t, u.Cent, 64)
		assert.NotEmpty(t, u.Words)
	})
	t.Run("a unit no run holds", func(t *testing.T) {
		_, err := d.unit(1 << 20)
		assert.ErrorIs(t, err, errNoUnit)
		_, err = (&unitDisk{runs: []*diskRun{{lo: 5, hi: 9}}}).unit(2)
		assert.ErrorIs(t, err, errNoUnit)
	})
}

func TestUnitDisk_eachUnit(t *testing.T) {
	t.Run("the visitor stops the scan over all runs", func(t *testing.T) {
		d := layeredEnv(t).pm.idx.bi.M.disk
		n := 0
		require.NoError(t, d.eachUnit(func(*models.Unit) bool { n++; return n < 2 }))
		assert.Equal(t, 2, n)
	})
}

func TestUnitDisk_pageScores(t *testing.T) {
	t.Run("the similarity to the mean direction of the units of the page", func(t *testing.T) {
		d := layeredEnv(t).pm.idx.bi.M.disk
		u, err := d.unit(0)
		require.NoError(t, err)
		scores := d.pageScores(u.Cent)
		require.Len(t, scores, d.pages())
		for _, ps := range scores {
			sum := make([]float32, d.dim)
			d.eachCent(map[pageRef]struct{}{ps.ref: {}}, func(_ int32, _ byte, c []float32) { vec.Axpy(1, c, sum) })
			assert.InDelta(t, vec.DotSeq(u.Cent, sum)/vec.Norm(sum), ps.s, 1e-3)
		}
		assert.Equal(t, scores, d.pageScores(u.Cent), "the heads are kept")
	})
}

func TestUnitDisk_lastPage(t *testing.T) {
	t.Run("the page with the highest unit", func(t *testing.T) {
		m := layeredEnv(t).pm.idx.bi.M
		ref, ok := m.disk.lastPage()
		require.True(t, ok)
		last := int32(-1)
		m.disk.eachCent(map[pageRef]struct{}{ref: {}}, func(id int32, _ byte, _ []float32) { last = id })
		assert.Equal(t, int32(m.sealed-1), last)
	})
	t.Run("no pages", func(t *testing.T) {
		_, ok := (&unitDisk{}).lastPage()
		assert.False(t, ok)
	})
}

func TestUnitDisk_hasBlock(t *testing.T) {
	t.Run("only fed blocks", func(t *testing.T) {
		e := layeredEnv(t)
		d := e.pm.idx.bi.M.disk
		assert.True(t, d.hasBlock(uint64(e.m.Global().allRefs()[0])))
		assert.False(t, d.hasBlock(1<<30))
	})
}

func TestUnitDisk_eachRow(t *testing.T) {
	d := layeredEnv(t).pm.idx.bi.M.disk
	t.Run("one row per unit, the newest", func(t *testing.T) {
		seen := map[int32]bool{}
		require.NoError(t, d.eachRow(func(u int32, to []int32, x []float32) bool {
			assert.False(t, seen[u])
			seen[u] = true
			gt, gx, ok := d.LoadRow(u)
			assert.True(t, ok)
			assert.Equal(t, to, gt)
			assert.Equal(t, x, gx)
			return true
		}))
		assert.NotEmpty(t, seen)
	})
	t.Run("the visitor stops", func(t *testing.T) {
		n := 0
		require.NoError(t, d.eachRow(func(int32, []int32, []float32) bool { n++; return false }))
		assert.Equal(t, 1, n)
	})
}

func TestUnitDisk_eachCent(t *testing.T) {
	t.Run("a damaged page costs its units, not the query", func(t *testing.T) {
		e := layeredEnv(t)
		d := e.pm.idx.bi.M.disk
		files, err := filepath.Glob(filepath.Join(d.runs[0].rs.dir, "units*"))
		require.NoError(t, err)
		require.NotEmpty(t, files)
		for _, f := range files {
			st, err := os.Stat(f)
			require.NoError(t, err)
			if st.Size() < 64<<10 {
				continue
			}
			b := make([]byte, 4096)
			fh, err := os.OpenFile(f, os.O_WRONLY, 0)
			require.NoError(t, err)
			_, err = fh.WriteAt(b, 0)
			require.NoError(t, err)
			require.NoError(t, fh.Close())
		}
		_, err = d.unit(0)
		assert.ErrorIs(t, err, errNoUnit)
		assert.Error(t, d.eachUnit(func(*models.Unit) bool { return true }))
		var ids []int32
		d.eachCent(nil, func(id int32, _ byte, _ []float32) { ids = append(ids, id) })
		assert.NotEmpty(t, ids)
		assert.NotContains(t, ids, int32(0))
	})
}
