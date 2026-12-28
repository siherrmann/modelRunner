package main

import (
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"

	"github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

type stubSum struct{ n int }

func (s *stubSum) Summarize(parts []string) (string, error) {
	s.n++
	return fmt.Sprintf("stub summary %d over %d passages", s.n, len(parts)), nil
}

// diaryGroups feeds a generated diary (one block per entry) to the emergent memory and reports what the communities offer for summaries:
// how many groups are ready, how many entries each covers and over how many months they spread.
func diaryGroups() {
	c := eval.GenerateDiary(1, 1)
	m := store.NewStructure(vec.NewHashEmbedder(64), store.DefaultStructConfig())
	pm := store.NewRAMMemory(m)
	w := pm.AcquireWriter()
	b := w.Begin(0)
	for i, e := range c.Entries {
		b.Block(models.Ref(i), e.Text)
	}
	if _, err := b.Commit(); err != nil {
		panic(err)
	}
	w.Close()
	pm.Snapshot(store.SnapOpts{Settle: true}).Close()
	st := &stubSum{}
	recs, _ := pm.Maintenance().RunSummaries(st, 1000)
	var sizes []int
	months := map[int]int{}
	for _, r := range recs {
		sizes = append(sizes, len(r.Members))
		ms := map[int]bool{}
		for _, k := range r.Members {
			ms[int(c.Entries[intconv.To[int](k)].Date.Month())] = true
		}
		months[len(ms)]++
	}
	sort.Ints(sizes)
	fmt.Printf("diary: %d entries -> %d units, %d communities, %d summaries ready; entries per summary (sorted) %v\n", len(c.Entries), m.NumUnits(), len(m.Communities()), len(recs), sizes)
	fmt.Printf("  months spanned per summary (months: count): %v\n", months)
}

func printMap(name string, pm *store.Memory) {
	fmt.Printf("orientation map of %s:\n", name)
	sn := pm.Snapshot(store.SnapOpts{Settle: true})
	defer sn.Close()
	for _, m := range sn.Orientation(120, 12) {
		fmt.Printf("  L%d (%d units): %s\n", m.Level, m.Size, m.Text)
	}
}
