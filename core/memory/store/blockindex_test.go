package store

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// ramMem is an in-RAM Memory (no Scope): the unit under test is the Writer / Snapshot / Maintenance path of the structure index.
func ramMem() *Memory {
	return NewRAMMemory(NewStructure(vec.NewHashEmbedder(64), DefaultStructConfig()))
}

// feedBlocks writes the blocks through the Writer, keys base, base+1, ...
func feedBlocks(pm *Memory, base uint64, bl []string) {
	w := pm.AcquireWriter()
	defer w.Close()
	b := w.Begin(0)
	for i, s := range bl {
		b.Block(models.Ref(base+uint64(i)), s)
	}
	b.Commit()
}

// settled takes a settling snapshot (the read view of the callers).
func settled(pm *Memory) *Snapshot { return pm.Snapshot(SnapOpts{Settle: true}) }

type fakeSum struct{ n int }

func (f *fakeSum) Summarize(parts []string) (string, error) {
	f.n++
	return fmt.Sprintf("topic summary %d of %d passages mentioning %s", f.n, len(parts), strings.Fields(parts[0])[0]), nil
}

func synthBlocks(n int) []string {
	r := rand.New(rand.NewSource(5))
	topics := []string{"harbour", "orchard", "foundry", "library", "glacier", "market"}
	var out []string
	for i := 0; i < n; i++ {
		t := topics[(i/6)%len(topics)]
		var sb strings.Builder
		for j := 0; j < 40; j++ {
			fmt.Fprintf(&sb, "%s%d common%d ", t, r.Intn(30), r.Intn(8))
		}
		fmt.Fprintf(&sb, "\nthe unique marker zqmark%dxx lives here\n", i)
		out = append(out, sb.String())
	}
	return out
}

func TestBlockIndexFindsRareMarkerAndSummaries(t *testing.T) {
	pm := ramMem()
	bl := synthBlocks(120)
	feedBlocks(pm, 1000, bl)
	snap := settled(pm)
	for _, want := range []int{3, 57, 111} {
		hits := snap.Query(fmt.Sprintf("where is zqmark%dxx", want), 3)
		if len(hits) == 0 || hits[0].Key != uint64(1000+want) {
			t.Fatalf("marker %d: got %v", want, hits)
		}
	}
	snap.Close()
	fs := &fakeSum{}
	recs, err := pm.Maintenance().RunSummaries(fs, 5)
	if err != nil || len(recs) == 0 {
		t.Fatalf("no summaries written: %v %v", recs, err)
	}
	if len(recs[0].Members) == 0 {
		t.Fatal("summary without member blocks")
	}
	// restore into a fresh index and retrieve the summary through its members
	pj := ramMem()
	feedBlocks(pj, 1000, bl)
	settled(pj).Close() // the replay of stored summaries settles before the first one (loadSummaries)
	for _, r := range recs {
		pj.Maintenance().AddSummary(r)
	}
	sj := settled(pj)
	defer sj.Close()
	var found bool
	for _, key := range recs[0].Members[:1] {
		for _, s := range sj.Summaries(pj.idx.bi.M.UnitText(sj.Units([]uint64{key})[0]), 3) {
			if strings.HasPrefix(s.Text, "topic summary") {
				found = true
			}
		}
	}
	if !found {
		t.Fatal("restored summary is not reachable from its members")
	}
	// orientation is non-empty once groups exist
	if len(sj.Orientation(60, 10)) == 0 {
		t.Fatal("empty orientation map")
	}
}

func TestBlockIndexFuzzyWord(t *testing.T) {
	pm := ramMem()
	bl := synthBlocks(60)
	bl[21] += "\nI lent three hundred euros to my cousin Percorlu yesterday.\n"
	feedBlocks(pm, 0, bl)
	snap := settled(pm)
	defer snap.Close()
	hits := snap.Query("How much money did I lend and to whom?", 3)
	if len(hits) == 0 || hits[0].Key != 21 {
		t.Fatalf("lend/lent: got %v", hits)
	}
}

func TestBlockIndexGrounded(t *testing.T) {
	pm := ramMem()
	feedBlocks(pm, 0, synthBlocks(60))
	snap := settled(pm)
	defer snap.Close()
	if !snap.Grounded(7, "the marker is zqmark7xx indeed") || snap.Grounded(7, "nothing relevant here") {
		t.Fatal("grounding test")
	}
}

func TestBlockIndex_grounded(t *testing.T) {
	t.Run("words of a block in the open unit", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 100, synthBlocks(5))
		settled(pm).Close()
		feedBlocks(pm, 200, []string{"see zqmark2xx once more"})
		s := pm.LexView()
		assert.True(t, s.Grounded(200, "zqmark2xx"))
		assert.False(t, s.Grounded(200, "zqmark3xx"))
	})
}

func TestBlockIndex_fuzzy(t *testing.T) {
	b := fedIndex(5).bi
	b.M.Append("wander quietly along colour bridges")
	b.M.Flush()
	word := func(w string) (out []string) {
		for _, id := range b.fuzzy(w) {
			out = append(out, b.M.Word(id))
		}
		return out
	}
	t.Run("another form of the word", func(t *testing.T) { assert.Equal(t, []string{"wander"}, word("wandering")) })
	t.Run("one letter exchanged", func(t *testing.T) { assert.Equal(t, []string{"colour"}, word("colouh")) })
	t.Run("a short word has no variants", func(t *testing.T) { assert.Empty(t, word("wan")) })
	t.Run("nothing similar", func(t *testing.T) { assert.Empty(t, word("wonderful")) })
}

func Test_editLE1(t *testing.T) {
	cases := []struct {
		name, a, b string
		want       bool
	}{
		{"equal", "lent", "lent", true},
		{"one letter exchanged", "lend", "lent", true},
		{"two letters exchanged", "lend", "lamt", false},
		{"one letter appended", "lent", "lents", true},
		{"one letter less", "lents", "lent", true},
		{"one letter inserted", "color", "colour", false},
		{"two letters more", "lent", "lenten", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, editLE1(c.a, c.b)) })
	}
}

func Test_morphVariant(t *testing.T) {
	cases := []struct {
		name, a, b string
		want       bool
	}{
		{"past form", "book", "booked", true},
		{"either order", "orders", "order", true},
		{"no suffix", "book", "bookshop", false},
		{"another word", "book", "look", false},
		{"not lower case", "Book", "Booked", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, morphVariant(c.a, c.b)) })
	}
}

func TestBlockIndex_query(t *testing.T) {
	t.Run("a summary leads to the blocks of its members", func(t *testing.T) {
		pm := ramMem()
		feedBlocks(pm, 100, synthBlocks(40))
		settled(pm).Close()
		b := pm.idx.bi
		before := b.query("zqmark9xx", 50)
		pm.Maintenance().AddSummary(models.SummaryRec{Text: "zqmark9xx zqmark9xx", Members: []uint64{103}})
		require.Contains(t, hitIDs(b.retrieve("zqmark9xx")), b.M.sumUnits[0])
		has := func(hs []models.BlockHit, key uint64) bool {
			for _, h := range hs {
				if h.Key == key {
					return true
				}
			}
			return false
		}
		assert.False(t, has(before, 103))
		assert.True(t, has(b.query("zqmark9xx", 50), 103))
		assert.True(t, has(b.query("zqmark9xx", 50), 109), "the block with the word itself stays")
	})
}
