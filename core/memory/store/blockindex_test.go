package store

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/vec"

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
