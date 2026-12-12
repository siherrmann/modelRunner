package llm

// chunk_ring_regression_test.go: regression test for the free-chunk / sliding-window-ring interaction.
//
// A Gemma-4 sliding-window layer keeps a ring of 1536 slots (window 512, position p in slot p mod 1536). A free chunk longer than the ring has its installed
// tail and its recomputed seam share in the same slots; the install-then-repair order once destroyed the tail and the repaired values. The fixed flow
// (chunkCall.prefill) must keep the free-chunk path as good as a cold prefill of the same text (NLL of the text behind the chunk) at every length and shift. SmolVLM (LLaMA family, no
// ring) must stay unchanged. CODER_E2E=1 and the checkpoints of .cache.

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

func TestFreeChunkRingRegression(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoints on the GPU: set CODER_E2E=1")
	}
	for _, c := range []struct {
		path   string
		lens   []int
		shifts []int
	}{
		{"../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf", []int{1792, 2048, 3392}, []int{0, 1024}},
		{"../../../.cache/SmolVLM-256M-Instruct-Q8_0.gguf", []int{2048}, []int{256}},
	} {
		t.Run(strings.TrimSuffix(c.path[strings.LastIndex(c.path, "/")+1:], ".gguf"), func(t *testing.T) {
			if _, err := os.Stat(c.path); err != nil {
				t.Skipf("model missing: %v", err)
			}
			ctx := context.Background()
			// truth: a runner WITHOUT chunk store (a store would persist the exact prefix of the truth run, and the free run would load that instead)
			v := newFreeChunkRunner(t, c.path, "", gpuer.PLATFORM_AUTO, 8192, 1)
			all := v.text(3, 3392+32)
			sep := v.enc("\n\nContinue:", false)
			filler := v.enc(strings.Repeat("Notes from the harbour office, kept short for today. Please read the ledger below.\n", 400), false)
			type probe struct{ L, shift int }
			truth := map[probe]float64{}
			for _, L := range c.lens {
				for _, s := range c.shifts {
					truth[probe{L, s}], _ = v.nll(filler[:s], all[:L], sep, all[L:L+32], false, 0)
				}
			}
			require.NoError(t, v.mr.Close())

			fv := newFreeChunkRunner(t, c.path, t.TempDir(), gpuer.PLATFORM_AUTO, 8192, 1)
			defer fv.mr.Close()
			used := 0
			for _, L := range c.lens {
				require.NoError(t, fv.mr.PutFreeChunk(ctx, all[:L], fv.head))
				for _, s := range c.shifts {
					n, info := fv.nll(filler[:s], all[:L], sep, all[L:L+32], true, 0.15)
					if info.FreeChunks == 0 {
						// the load-vs-recompute rule chose to recompute (measured disk speed): the result is then the exact prefill, which proves nothing about the chunk path
						continue
					}
					used++
					require.Greater(t, info.FreeRepaired, 0, "L=%d: no seam repair ran", L)
					d := n - truth[probe{L, s}]
					assert.Less(t, d, 0.35, "L=%d shift=%d: the free-chunk path is worse than a cold prefill (ring corruption?)", L, s)
					assert.Greater(t, d, -0.35, "L=%d shift=%d: suspiciously better than a cold prefill", L, s)
				}
			}
			if used == 0 {
				t.Skip("the admission rule refused every free chunk on this machine (disk slower than recompute); nothing was tested")
			}
		})
	}
}
