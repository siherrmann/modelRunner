package store

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// viewIn takes a content view that is released with the test.
func viewIn(t *testing.T, sc *Scope) *csView {
	t.Helper()
	v, err := sc.cs.acquire()
	require.NoError(t, err)
	t.Cleanup(v.release)
	return v
}

// sealedAndTail runs the test on the same blocks in the tail and in a sealed run.
func sealedAndTail(t *testing.T, blocks [][]int32, f func(t *testing.T, sc *Scope, refs []models.Ref)) {
	for _, sealed := range []bool{false, true} {
		name := "in the tail"
		if sealed {
			name = "in a sealed run"
		}
		t.Run(name, func(t *testing.T) {
			m, _ := open(t, testCfg())
			refs := addToks(t, m.Global(), "doc", blocks...)
			if sealed {
				require.NoError(t, m.Global().Flush())
			}
			f(t, m.Global(), refs)
		})
	}
}

func TestCsView_release(t *testing.T) {
	t.Run("nothing and twice", func(t *testing.T) {
		m, _ := open(t, testCfg())
		(*csView)(nil).release()
		v, err := m.Global().cs.acquire()
		require.NoError(t, err)
		v.release()
		v.release()
		assert.True(t, v.closed)
	})
}

func TestCsView_leaseErr(t *testing.T) {
	t.Run("a view without a lease never expires", func(t *testing.T) { assert.NoError(t, (&csView{}).leaseErr()) })
}

func TestCsView_tokensOf(t *testing.T) {
	sealedAndTail(t, [][]int32{{1, 2}, {3, 4}}, func(t *testing.T, sc *Scope, refs []models.Ref) {
		before := viewIn(t, sc)
		_, err := sc.ForgetRefs(refs[:1])
		require.NoError(t, err)
		toks, err := before.tokensOf(refs[0].Block(), nil)
		require.NoError(t, err, "the older view still sees the block")
		assert.Equal(t, []int32{1, 2}, toks)
		after := viewIn(t, sc)
		_, err = after.tokensOf(refs[0].Block(), nil)
		assert.ErrorIs(t, err, errNoBlock)
		_, err = after.tokensOf(999, nil)
		assert.ErrorIs(t, err, errNoBlock)
		toks, err = after.tokensOf(refs[1].Block(), nil)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 4}, toks)
	})
	t.Run("a block written after the view", func(t *testing.T) {
		m, _ := open(t, testCfg())
		addToks(t, m.Global(), "doc", []int32{1})
		v := viewIn(t, m.Global())
		later := addToks(t, m.Global(), "doc", []int32{2})
		_, err := v.tokensOf(later[0].Block(), nil)
		assert.ErrorIs(t, err, errNoBlock)
	})
}

func TestCsView_runTokens(t *testing.T) {
	t.Run("a block no run holds", func(t *testing.T) {
		m, _ := open(t, testCfg())
		addToks(t, m.Global(), "doc", []int32{1})
		require.NoError(t, m.Global().Flush())
		_, err := viewIn(t, m.Global()).runTokens(77, nil)
		assert.ErrorContains(t, err, "block 77")
	})
}

func TestCsView_lexSearch(t *testing.T) {
	t.Run("a repeated query token counts once", func(t *testing.T) {
		m, _ := open(t, testCfg())
		addToks(t, m.Global(), "doc", []int32{1, 2}, []int32{3, 4})
		v := viewIn(t, m.Global())
		once, twice := v.lexSearch([]int32{1}, 5, 1), v.lexSearch([]int32{1, 1}, 5, 1)
		require.Len(t, once, 1)
		assert.Equal(t, once, twice)
	})
}

func TestCsView_docFreq(t *testing.T) {
	sealedAndTail(t, [][]int32{{1, 1, 2}, {1, 3}, {4}}, func(t *testing.T, sc *Scope, refs []models.Ref) {
		v := viewIn(t, sc)
		addToks(t, sc, "doc", []int32{1, 9})
		df, n := v.docFreq(1)
		assert.Equal(t, 2, df, "blocks, not occurrences; a block written after the view does not count")
		assert.Equal(t, 3, n)
		_, err := sc.ForgetRefs(refs[:1])
		require.NoError(t, err)
		df, n = viewIn(t, sc).docFreq(1)
		assert.Equal(t, 2, df)
		assert.Equal(t, 3, n)
		df, _ = v.docFreq(77)
		assert.Zero(t, df)
	})
}

func TestCsView_lexCoverage(t *testing.T) {
	m, _ := open(t, testCfg())
	addToks(t, m.Global(), "doc", []int32{1, 2}, []int32{3, 4})
	v := viewIn(t, m.Global())
	t.Run("no score covers nothing", func(t *testing.T) { assert.Zero(t, v.lexCoverage([]int32{1}, 0)) })
	t.Run("unknown tokens carry no evidence", func(t *testing.T) { assert.Zero(t, v.lexCoverage([]int32{99}, 1)) })
	t.Run("a repeated token counts once", func(t *testing.T) {
		assert.InDelta(t, v.lexCoverage([]int32{1}, 1), v.lexCoverage([]int32{1, 1}, 1), 1e-12)
	})
}

func TestCsView_eachBlock(t *testing.T) {
	sealedAndTail(t, [][]int32{{1, 2}, {3}, {4, 5}}, func(t *testing.T, sc *Scope, refs []models.Ref) {
		_, err := sc.ForgetRefs(refs[1:2])
		require.NoError(t, err)
		v := viewIn(t, sc)
		var got [][]int32
		require.NoError(t, v.eachBlock(func(_ models.BlockID, toks []int32) error { got = append(got, toks); return nil }))
		assert.Equal(t, [][]int32{{1, 2}, {4, 5}}, got)
		boom, calls := errors.New("boom"), 0
		assert.ErrorIs(t, v.eachBlock(func(models.BlockID, []int32) error { calls++; return boom }), boom)
		assert.Equal(t, 1, calls)
	})
}

func TestCsView_provScan(t *testing.T) {
	t.Run("sealed writes behind the epoch of the view are not visible", func(t *testing.T) {
		m, _ := open(t, testCfg())
		addToks(t, m.Global(), "doc", []int32{1}, []int32{2}, []int32{3})
		require.NoError(t, m.Global().Flush())
		v := viewIn(t, m.Global())
		v.epoch = 2
		var seqs []uint64
		require.NoError(t, v.provScan(func(r models.ProvRec) bool { seqs = append(seqs, r.Seq); return true }))
		assert.Equal(t, []uint64{1, 2}, seqs)
	})
}

func TestCsView_sourceBlocks(t *testing.T) {
	t.Run("one version of a source, every block once", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := m.Global()
		for ver, toks := range map[uint32][]int32{1: {1}, 2: {2}} {
			_, _, err := sc.Add(&models.Block{Tokens: toks}, models.SourceMeta{Source: "doc", Version: ver})
			require.NoError(t, err)
		}
		_, isNew, err := sc.Add(&models.Block{Tokens: []int32{1}}, models.SourceMeta{Source: "doc", Version: 2})
		require.NoError(t, err)
		require.False(t, isNew)
		v := viewIn(t, sc)
		assert.Len(t, v.sourceBlocks("doc", 1), 1)
		assert.Len(t, v.sourceBlocks("doc", 2), 2)
		assert.Len(t, v.sourceBlocks("doc", -1), 2)
		assert.Empty(t, v.sourceBlocks("other", -1))
	})
}

func TestCsView_seqDocFreq(t *testing.T) {
	sealedAndTail(t, [][]int32{{1, 2, 3}, {9, 1, 2}, {2, 1, 3}, {1, 1, 2}, {5}}, func(t *testing.T, sc *Scope, refs []models.Ref) {
		v := viewIn(t, sc)
		assert.Equal(t, 3, v.seqDocFreq([]int32{1, 2}, 10), "the pieces in another order do not count")
		assert.Equal(t, 1, v.seqDocFreq([]int32{1, 1, 2}, 10))
		assert.Equal(t, 2, v.seqDocFreq([]int32{1, 2}, 2), "counted up to the limit")
		assert.Equal(t, 4, v.seqDocFreq([]int32{1}, 10))
		assert.Equal(t, 3, v.seqDocFreq([]int32{1}, 3))
		assert.Zero(t, v.seqDocFreq([]int32{1, 77}, 10), "a piece the store has never seen")
		assert.Zero(t, v.seqDocFreq([]int32{1, 5}, 10), "no block holds both pieces")
		assert.Zero(t, v.seqDocFreq(nil, 10))
		assert.Zero(t, v.seqDocFreq([]int32{1}, 0))
	})
}

func Test_containsSeq(t *testing.T) {
	toks := []int32{1, 1, 2, 3}
	cases := []struct {
		name string
		seq  []int32
		want bool
	}{{"behind a false start", []int32{1, 2}, true}, {"at the end", []int32{2, 3}, true}, {"whole", toks, true}, {"not contiguous", []int32{1, 3}, false}, {"beyond the end", []int32{3, 4}, false}}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, containsSeq(toks, c.seq)) })
	}
}
