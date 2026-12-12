package store

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func lexBlock(n int, rare ...int32) *models.Block {
	out := make([]int32, 0, 128)
	for i := 0; i < 128-len(rare); i++ {
		out = append(out, int32(100+(i+n)%50)) // common filler vocabulary
	}
	return &models.Block{Tokens: append(out, rare...)}
}

// TestLexiconBM25AndExactDeletion: BM25 over the postings of the runs and the tail; the answer survives a reopen from the runs; a forgotten block is
// gone from the search at once and its tokens are gone from every file after the merge (exact deletion).
func TestLexiconBM25AndExactDeletion(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 4000
	m, dir := open(t, cfg)
	g := m.Global()
	for i := 0; i < 40; i++ {
		_, _, err := g.Add(lexBlock(i), models.SourceMeta{Source: "filler", Version: uint32(i)})
		require.NoError(t, err)
	}
	needle, _, err := g.Add(lexBlock(7, 9001, 9002), models.SourceMeta{Source: "needle"})
	require.NoError(t, err)
	_, _, err = g.Add(lexBlock(9, 9002), models.SourceMeta{Source: "other"})
	require.NoError(t, err)
	hits := g.LexSearch([]int32{9001, 9002, 5, 100}, 3)
	require.NotEmpty(t, hits)
	require.Equal(t, needle, hits[0].Ref, "the block with both rare words ranks first")
	require.NoError(t, m.Close())
	// reopen: the postings come from the runs, nothing is rebuilt
	m, err = OpenManager(dir, cfg)
	require.NoError(t, err)
	defer m.Close()
	g = m.Global()
	require.Zero(t, g.Stats().TailBatches)
	require.Equal(t, needle, g.LexSearch([]int32{9001}, 1)[0].Ref)
	// exact deletion
	n, err := g.ForgetSource("needle")
	require.NoError(t, err)
	require.Equal(t, 1, n)
	require.Empty(t, g.LexSearch([]int32{9001}, 1), "gone at once")
	_, err = g.Compact()
	require.NoError(t, err)
	// token 9001 as a uvarint is 0xA9 0x46; it must not appear at a position where the postings or the page set could hold it as a term key
	// (term keys are big-endian uint32: 00 00 23 29) nor as a block token record (uvarint 0xa9 0x46 followed by token 9002 = 0xaa 0x46)
	var tokens = []byte{0xa9, 0x46, 0xaa, 0x46}
	termKey := []byte{0x00, 0x00, 0x23, 0x29}
	filepath.WalkDir(g.dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		b, _ := os.ReadFile(p)
		require.False(t, bytes.Contains(b, tokens), "token record of the forgotten block left in %s", p)
		require.False(t, bytes.Contains(b, termKey), "term key of the forgotten block left in %s", p)
		return nil
	})
}

func TestLexCoverageComparesScopes(t *testing.T) {
	mkScope := func(n int) *Scope {
		m, _ := open(t, testCfg())
		g := m.Global()
		for i := 0; i < n; i++ {
			toks := make([]int32, 128)
			for j := range toks {
				toks[j] = int32(100 + (i+j)%50)
			}
			_, _, err := g.Add(&models.Block{Tokens: toks}, models.SourceMeta{Source: "f", Version: uint32(i)})
			require.NoError(t, err)
		}
		toks := make([]int32, 128)
		copy(toks, []int32{9001, 9002, 9003})
		_, _, err := g.Add(&models.Block{Tokens: toks}, models.SourceMeta{Source: "hit"})
		require.NoError(t, err)
		return g
	}
	small := mkScope(30)
	big := mkScope(3000)
	q := []int32{9001, 9002, 9003, 100}
	hs, hb := small.LexSearch(q, 1), big.LexSearch(q, 1)
	cs, cb := small.LexCoverage(q, hs[0].Score), big.LexCoverage(q, hb[0].Score)
	require.Greater(t, cs, 0.5)
	require.Greater(t, cb, 0.5)
	require.InDelta(t, cs, cb, 0.25, "the same evidence gives a similar coverage in a small and in a large scope")
	// a block holding one of three rare words covers about a third
	_, _, err := small.Add(&models.Block{Tokens: append(make([]int32, 125), 9001, 7777, 7778)}, models.SourceMeta{Source: "partial"})
	require.NoError(t, err)
	hp := small.LexSearch([]int32{9001, 9002, 7777, 7778}, 1)
	require.Less(t, small.LexCoverage([]int32{9001, 9002, 7777, 7778}, hp[0].Score), 0.9)
}
