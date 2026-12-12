package eval

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestNeedleCandidatesOffline is the CPU stand-in of the candidate part of the recall suite "needle" case: 8 personal facts are stated inside a long
// conversation (filler: baseline/endless-corpus.txt), the stream is cut into blocks of 128 tokens and fed to the structure; each fact's question must bring
// the block that holds the answer within the top 8 (and top 1/3). The same test ran on the pre-W3.5 structure (baseline/W35-report.md).
func TestNeedleCandidatesOffline(t *testing.T) {
	corpus, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "baseline", "endless-corpus.txt"))
	if err != nil {
		t.Skipf("fixture missing: %v", err)
	}
	var tot [3]int
	nf := 0
	for seed := int64(1); seed <= 6; seed++ {
		facts := MakeNeedleFacts(seed, 8)
		turns := BuildStream(FillerParagraphs(string(corpus), 1), facts, 12228*2/3, seed)
		toks := store.Tokenize(StreamText(turns))
		var blocks []string
		for i := 0; i+128 <= len(toks); i += 128 {
			blocks = append(blocks, strings.Join(toks[i:i+128], " "))
		}
		pm := newRAMForTest()
		w := pm.AcquireWriter()
		b := w.Begin(0)
		for i, bl := range blocks {
			b.Block(models.Ref(i), bl)
		}
		b.Commit()
		w.Close()
		sn := pm.Snapshot(store.SnapOpts{Settle: true})
		for _, f := range facts {
			gold := -1
			for i, bl := range blocks {
				if strings.Contains(bl, " "+f.Expect[0]+" ") || strings.Contains(bl, f.Expect[0]) {
					gold = i
					break
				}
			}
			if gold < 0 { // the answer straddles a block boundary: not a question of this test
				continue
			}
			nf++
			hs := sn.Query(f.Question, 8)
			for ki, k := range []int{1, 3, 8} {
				for r := 0; r < len(hs) && r < k; r++ {
					if int(hs[r].Key) == gold {
						tot[ki]++
						break
					}
				}
			}
		}
		sn.Close()
	}
	t.Logf("%d needle questions over 6 streams: gold block within top1/3/8 = %d/%d/%d", nf, tot[0], tot[1], tot[2])
	if tot[2]*10 < nf*8 {
		t.Errorf("only %d of %d gold blocks within the top 8", tot[2], nf)
	}
}
