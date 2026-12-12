package eval

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestStructCandidatesOffline is the CPU stand-in of the candidate part of the recall suite "global" case (emergent
// column): n fact sheets are fed as blocks to the structure and each question must bring its sheet within the top 1/3/8 blocks. No model, no tokenizer.
// W3.5 equivalence: the same test ran on the pre-W3.5 structure (baseline/W35-report.md has both columns).
func TestStructCandidatesOffline(t *testing.T) {
	for _, n := range []int{40, 400, 4000} {
		sheets := MakeSheets(1, n)
		pm := newRAMForTest()
		w := pm.AcquireWriter()
		b := w.Begin(0)
		for i, sh := range sheets {
			b.Block(models.Ref(i), sh.Text)
		}
		b.Commit()
		w.Close()
		sn := pm.Snapshot(store.SnapOpts{Settle: true})
		nq := min(200, n)
		var hit [3]int
		for qi := 0; qi < nq; qi++ {
			i := (qi * 7919) % n
			hs := sn.Query(sheets[i].Question, 32)
			for ki, k := range []int{1, 3, 8} {
				for r := 0; r < len(hs) && r < k; r++ {
					if int(hs[r].Key) == i {
						hit[ki]++
						break
					}
				}
			}
		}
		sn.Close()
		t.Logf("sheets %4d, questions %3d: emergent top1/3/8 = %d/%d/%d", n, nq, hit[0], hit[1], hit[2])
		if n >= 400 && hit[2]*10 < nq*8 {
			t.Errorf("only %d of %d sheets within the top 8", hit[2], nq)
		}
	}
}
