package p2b

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/stretchr/testify/assert"
)

// wordCorpus is a hand written corpus: every unit is a list of words, every file a number of units.
func wordCorpus(files []string, src []int32, units ...[]string) *Corpus {
	c := &Corpus{Files: files, NFiles: len(files), Src: src}
	ids := map[string]uint32{}
	for _, u := range units {
		c.Start = append(c.Start, int32(len(c.Toks)))
		seen := map[uint32]bool{}
		var terms []uint32
		for _, w := range u {
			id, ok := ids[w]
			if !ok {
				id = uint32(len(c.Words))
				ids[w] = id
				c.Words = append(c.Words, w)
			}
			c.Toks = append(c.Toks, id)
			if len(w) >= 3 && !seen[id] {
				seen[id] = true
				terms = append(terms, id)
			}
		}
		c.End = append(c.End, int32(len(c.Toks)))
		c.Terms = append(c.Terms, terms)
	}
	return c
}

func TestChannels_Name(t *testing.T) {
	for _, c := range []struct {
		name string
		ch   Channels
		want string
	}{
		{"no channel has an empty name", Channels{}, ""},
		{"one channel is its own name", Channels{false, true, false, false}, "sim"},
		{"several channels are joined in channel order", AllChannels, "seq+sim+ref"},
		{"the use channel is named", Channels{true, false, false, true}, "seq+use"},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, c.ch.Name()) })
	}
}

func Test_isWord(t *testing.T) {
	for _, c := range []struct {
		name, w string
		want    bool
	}{
		{"two letters are too short", "ab", false},
		{"a lower case word", "abc", true},
		{"an upper case word", "Abc", true},
		{"a leading underscore", "_ab", true},
		{"a number is no word", "123", false},
		{"punctuation is no word", "...", false},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, isWord(c.w)) })
	}
}

func TestBuildAffinity(t *testing.T) {
	spec := models.DefaultAffinity()
	c := wordCorpus([]string{"a"}, []int32{0, 0, 0}, []string{"alpha", "beta", "alpha"}, []string{"gamma"}, []string{"alpha", "12"})
	t.Run("no selected channel gives units without neighbours", func(t *testing.T) {
		v := BuildAffinity(c, spec, nil, Channels{}, []Pair{{0, 1}}).Snapshot()
		assert.Equal(t, 3, v.N())
		for u := int32(0); u < 3; u++ {
			assert.Empty(t, v.Neighbors(u))
		}
	})
	t.Run("the sequence channel links units that follow each other", func(t *testing.T) {
		v := BuildAffinity(c, spec, nil, Channels{true, false, false, false}, nil).Snapshot()
		assert.Equal(t, []float32{1, 0, 0, 0}, v.Channels(0, 1))
		assert.Equal(t, []float32{1, 0, 0, 0}, v.Channels(2, 1))
		assert.Nil(t, v.Channels(0, 2))
	})
	t.Run("the similarity channel records the cosine of the given neighbours", func(t *testing.T) {
		v := BuildAffinity(c, spec, [][]Nbr{nil, nil, {{ID: 0, S: 0.75}}}, Channels{false, true, false, false}, nil).Snapshot()
		assert.Equal(t, []float32{0, 0.75, 0, 0}, v.Channels(0, 2))
		assert.Nil(t, v.Channels(0, 1))
	})
	t.Run("the reference channel links units that share a rare word", func(t *testing.T) {
		v := BuildAffinity(c, spec, nil, Channels{false, false, true, false}, nil).Snapshot()
		ch := v.Channels(0, 2)
		if assert.Len(t, ch, models.AffChannels) {
			assert.Greater(t, ch[models.AffRef], float32(0))
			assert.Less(t, ch[models.AffRef], float32(1))
		}
		assert.Nil(t, v.Channels(0, 1))
	})
	t.Run("a word stops linking once it is not rare any more", func(t *testing.T) {
		s := spec
		s.RareDF = 1
		assert.Nil(t, BuildAffinity(c, s, nil, Channels{false, false, true, false}, nil).Snapshot().Channels(0, 2))
	})
	t.Run("only the newest postings of a word are linked", func(t *testing.T) {
		s := spec
		s.PostCap = 1
		cc := wordCorpus([]string{"a"}, []int32{0, 0, 0}, []string{"alpha"}, []string{"alpha"}, []string{"alpha"})
		v := BuildAffinity(cc, s, nil, Channels{false, false, true, false}, nil).Snapshot()
		assert.NotNil(t, v.Channels(2, 1))
		assert.Nil(t, v.Channels(2, 0))
	})
	t.Run("co-retrieved pairs are recorded in the use channel", func(t *testing.T) {
		v := BuildAffinity(c, spec, nil, Channels{false, false, false, true}, []Pair{{0, 2}}).Snapshot()
		assert.Equal(t, []float32{0, 0, 0, 1}, v.Channels(2, 0))
	})
}

func TestNeighbourEquality(t *testing.T) {
	c := wordCorpus([]string{"a"}, []int32{0, 0, 0}, []string{"alpha"}, []string{"beta"}, []string{"gamma"})
	v := BuildAffinity(c, models.DefaultAffinity(), nil, Channels{true, false, false, false}, nil).Snapshot()
	t.Run("equal neighbour sets agree completely", func(t *testing.T) {
		c.EmRows = [][]int32{{1}, {2, 0}, {1}}
		diff, rows, agree := NeighbourEquality(c, v)
		assert.Equal(t, 0, diff)
		assert.Equal(t, 3, rows)
		assert.Equal(t, 1.0, agree)
	})
	t.Run("a missing, an extra and a replaced neighbour count as different rows", func(t *testing.T) {
		c.EmRows = [][]int32{{1, 2}, {0}, {0}}
		diff, rows, agree := NeighbourEquality(c, v)
		assert.Equal(t, 3, diff)
		assert.Equal(t, 3, rows)
		assert.InDelta(t, 2.0/5, agree, 1e-9)
	})
}
