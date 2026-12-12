package eval

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestStructCandidatesSeeds repeats the offline candidate test over several sheet seeds (the noise of a single seed is a few questions at top-1).
func TestStructCandidatesSeeds(t *testing.T) {
	for _, n := range []int{400, 1500} {
		var tot [3]int
		var nq int
		for seed := int64(1); seed <= 6; seed++ {
			sheets := MakeSheets(seed, n)
			pm := newRAMForTest()
			w := pm.AcquireWriter()
			b := w.Begin(0)
			for i, sh := range sheets {
				b.Block(models.Ref(i), sh.Text)
			}
			b.Commit()
			w.Close()
			sn := pm.Snapshot(store.SnapOpts{Settle: true})
			for qi := 0; qi < 200; qi++ {
				i := (qi * 7919) % n
				hs := sn.Query(sheets[i].Question, 32)
				nq++
				for ki, k := range []int{1, 3, 8} {
					for r := 0; r < len(hs) && r < k; r++ {
						if int(hs[r].Key) == i {
							tot[ki]++
							break
						}
					}
				}
			}
			sn.Close()
		}
		t.Logf("sheets %4d, %d questions over 6 seeds: top1/3/8 = %d/%d/%d", n, nq, tot[0], tot[1], tot[2])
	}
}
