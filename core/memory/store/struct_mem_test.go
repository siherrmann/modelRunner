package store

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestBlockIndex_replayFeed(t *testing.T) {
	t.Run("a block the structure holds is not fed again", func(t *testing.T) {
		b := fedIndex(5).bi
		n := b.M.nToks
		require.NoError(t, b.replayFeed(feedRec{key: 2, words: []uint32{0, 1}}))
		assert.Equal(t, n, b.M.nToks)
		assert.Equal(t, 5, b.nBlock)
	})
	t.Run("a new block enters the open unit", func(t *testing.T) {
		b := fedIndex(5).bi
		n := b.M.nToks
		require.NoError(t, b.replayFeed(feedRec{key: 9, words: []uint32{0, 1}}))
		assert.Equal(t, n+2, b.M.nToks)
		assert.Equal(t, uint64(9), b.lastKey)
		assert.True(t, b.M.hasBlock(9))
	})
	t.Run("a word outside the vocabulary", func(t *testing.T) {
		b := fedIndex(5).bi
		assert.ErrorContains(t, b.replayFeed(feedRec{key: 9, words: []uint32{1 << 30}}), "vocabulary")
	})
}

func TestStructure_addUnit(t *testing.T) {
	cent := make([]float32, 64)
	for name, change := range map[string]func(u *models.Unit){
		"an id out of order":            func(u *models.Unit) { u.ID++ },
		"a start behind the open unit":  func(u *models.Unit) { u.Start++ },
		"an end behind the stream":      func(u *models.Unit) { u.End += 1000 },
		"an end in front of the start":  func(u *models.Unit) { u.End = u.Start - 1 },
		"a start in front of open unit": func(u *models.Unit) { u.Start-- },
	} {
		t.Run(name, func(t *testing.T) {
			m := fedIndex(5).bi.M
			u := &models.Unit{ID: int32(m.nUnits), Start: m.open, End: m.nToks, Cent: cent}
			change(u)
			n := m.nUnits
			assert.Error(t, m.addUnit(u))
			assert.Equal(t, n, m.nUnits)
		})
	}
}

func TestStructure_addSummaryUnit(t *testing.T) {
	m := fedIndex(5).bi.M
	t.Run("an id out of order", func(t *testing.T) {
		assert.Error(t, m.addSummaryUnit(&models.Unit{ID: 99, Start: -1, End: -1}))
		assert.Empty(t, m.sumUnits)
	})
	t.Run("the next id", func(t *testing.T) {
		id := int32(m.nUnits)
		require.NoError(t, m.addSummaryUnit(&models.Unit{ID: id, Start: -1, End: -1, Cent: make([]float32, m.emb.Dim()), Text: "sum"}))
		assert.Equal(t, []int32{id}, m.sumUnits)
		assert.Equal(t, "sum", m.UnitText(id))
	})
}

func TestStructure_applyPurge(t *testing.T) {
	t.Run("the counters go down once per occurrence, unknown words are ignored", func(t *testing.T) {
		m := fedIndex(5).bi.M
		id, ok := m.Lookup("zqmark2xx")
		require.True(t, ok)
		cnt, df := m.cnt[id], m.df[id]
		require.Equal(t, int32(1), df)
		m.applyPurge(purgeRec{units: []purgedUnit{{id: 0, words: []uint32{id, 1 << 30}}}, blank: []uint32{id, 1 << 30}})
		assert.Equal(t, cnt-1, m.cnt[id])
		assert.Zero(t, m.df[id])
		assert.Empty(t, m.Word(id))
		_, ok = m.Unit(0)
		assert.False(t, ok)
	})
}

func TestIndex_applyDelta(t *testing.T) {
	state := func(x *index) structCounters { return x.bi.M.counters(x.bi) }
	t.Run("a vocabulary that does not continue the loaded one", func(t *testing.T) {
		x := fedIndex(3)
		assert.ErrorContains(t, x.applyDelta(&structDelta{vocabFrom: 1, vocab: []string{"new"}, state: state(x)}), "vocabulary delta")
	})
	t.Run("a damaged feed", func(t *testing.T) {
		x := fedIndex(3)
		assert.Error(t, x.applyDelta(&structDelta{feeds: []feedRec{{key: 77, words: []uint32{1 << 30}}}, state: state(x)}))
	})
	t.Run("a unit out of order", func(t *testing.T) {
		x := fedIndex(3)
		assert.Error(t, x.applyDelta(&structDelta{units: []*models.Unit{{ID: 99}}, state: state(x)}))
		assert.Error(t, x.applyDelta(&structDelta{sums: []*models.Unit{{ID: 99, Start: -1}}, state: state(x)}))
	})
	t.Run("counters that do not match", func(t *testing.T) {
		x := fedIndex(3)
		c := state(x)
		c.NToks++
		assert.ErrorContains(t, x.applyDelta(&structDelta{state: c}), "replay ends at")
	})
	t.Run("a delta with only new words", func(t *testing.T) {
		x := fedIndex(3)
		n := x.bi.M.voc.n()
		require.NoError(t, x.applyDelta(&structDelta{vocabFrom: uint32(n), vocab: []string{"brandnew"}, state: state(x)}))
		assert.Equal(t, n+1, x.rec.vocabFrom)
	})
}

func TestIndex_decodeCkpt(t *testing.T) {
	x := fedIndex(20)
	ckpt := x.encodeCkpt()
	// blank is an index of dimension dim that knows the words but nothing else
	blank := func(dim int) *index {
		y := &index{bi: newBlockIndex(NewStructure(vec.NewHashEmbedder(dim), x.bi.M.cfg))}
		for _, w := range x.bi.M.voc.from(0) {
			y.bi.M.id(w)
		}
		return y
	}
	dim := x.bi.M.emb.Dim()
	t.Run("the counters and the segmenter come back", func(t *testing.T) {
		y := blank(dim)
		require.NoError(t, y.decodeCkpt(ckpt))
		assert.Equal(t, ckpt, y.encodeCkpt())
		assert.Equal(t, x.bi.M.counters(x.bi), y.bi.M.counters(y.bi))
	})
	t.Run("another file", func(t *testing.T) {
		assert.ErrorIs(t, blank(dim).decodeCkpt([]byte("SST1....")), errCkpt)
		assert.ErrorIs(t, blank(dim).decodeCkpt(nil), errCkpt)
	})
	t.Run("another vocabulary", func(t *testing.T) {
		y := blank(dim)
		y.bi.M.id("onemore")
		assert.ErrorIs(t, y.decodeCkpt(ckpt), errCkpt)
	})
	t.Run("another segmenter", func(t *testing.T) { assert.ErrorIs(t, blank(dim/2).decodeCkpt(ckpt), errCkpt) })
	t.Run("a cut file", func(t *testing.T) {
		for i := range 40 {
			assert.Error(t, blank(dim).decodeCkpt(ckpt[:len(ckpt)*i/40]))
		}
		assert.Error(t, blank(dim).decodeCkpt(ckpt[:len(ckpt)-1]))
	})
}
