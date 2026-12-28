package store

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestBlockIndex_purge(t *testing.T) {
	t.Run("blocks without units", func(t *testing.T) {
		b := fedIndex(20).bi
		rec, again := b.purge(map[models.Ref]bool{999: true}, nil)
		assert.Nil(t, rec)
		assert.Nil(t, again)
	})
	t.Run("a second purge of the same block finds nothing", func(t *testing.T) {
		b := fedIndex(20).bi
		rec, _ := b.purge(map[models.Ref]bool{4: true}, nil)
		require.NotNil(t, rec)
		assert.Empty(t, b.units([]uint64{4}))
		_, ok := b.M.Lookup("zqmark3xx")
		assert.False(t, ok, "the word of the removed text is gone")
		rec, again := b.purge(map[models.Ref]bool{4: true}, nil)
		assert.Nil(t, rec)
		assert.Nil(t, again)
	})
	t.Run("summaries of a removed block go, the others stay", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 1, synthBlocks(60))
		settled(pm).Close()
		mt := pm.Maintenance()
		mt.AddSummary(models.SummaryRec{Text: "the zqmark3xx story", Members: []uint64{4}})
		mt.AddSummary(models.SummaryRec{Text: "the zqmark50xx story", Members: []uint64{51}})
		m := pm.idx.bi.M
		require.Len(t, m.sumUnits, 2)
		for range 2 { // (the second round meets the dead summary)
			pm.idx.bi.purge(map[models.Ref]bool{4: true}, nil)
			_, ok := m.Unit(m.sumUnits[0])
			assert.False(t, ok)
			_, ok = m.Unit(m.sumUnits[1])
			assert.True(t, ok)
		}
	})
}

func TestScope_hasStructure(t *testing.T) {
	dir := t.TempDir()
	reopen := func(t *testing.T) *Manager {
		t.Helper()
		m, err := OpenManager(dir, testCfg())
		require.NoError(t, err)
		return m
	}
	t.Run("a new store", func(t *testing.T) {
		m := reopen(t)
		assert.False(t, m.Global().hasStructure())
		refs, err := m.Global().purgeStructure(map[models.Ref]bool{1: true})
		require.NoError(t, err)
		assert.Empty(t, refs)
		require.NoError(t, m.Close())
	})
	t.Run("only in the log after a crash", func(t *testing.T) {
		e := openStructEnv(t, dir, testCfg())
		e.ingest(t, corpusDocs(1, 0, 2, 4))
		assert.True(t, e.m.Global().hasStructure())
		crash(e.m)
		m := reopen(t)
		assert.True(t, m.Global().hasStructure())
		crash(m)
	})
	t.Run("sealed", func(t *testing.T) {
		e := openStructEnv(t, dir, testCfg())
		require.NoError(t, e.m.Close())
		m := reopen(t)
		assert.True(t, m.Global().hasStructure())
		require.NoError(t, m.Close())
	})
}

func TestManager_scopeByNum(t *testing.T) {
	t.Run("global, open and unknown scopes", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := contextOf(t, m, "alice").UserScope()
		assert.Same(t, m.Global(), m.scopeByNum(0))
		assert.Same(t, sc, m.scopeByNum(sc.num))
		assert.Nil(t, m.scopeByNum(99))
	})
}
