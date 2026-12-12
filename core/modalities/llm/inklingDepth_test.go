package llm

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestInklingTinyDepthSensitivity records how far an fp32 engine can be held to the float64 reference as the toy
// grows toward a real checkpoint's depth, and is the reason TestInklingTinyMatchesReference's exact-token
// assertion is only made at the toy's own shallow shape.
//
// Inkling 2 routes every FFN through a discrete top-k of its experts. Two experts whose router logits sit within
// an fp32 ulp of each other can be ordered differently by two backends that are both correct, and the layer's
// output then changes outright rather than by an ulp. The more visits a forward has, the more chances there are
// for one such flip, and greedy decoding turns a single flip into a different token sequence.
//
// So: the shallow shapes are asserted (a real regression would break them), and the deep ones are only logged
// with their agreement against the exact reference. At the deepest shape here -- 24 layers, a 12-layer core over
// three passes, 48 visits, which is Inkling 2 Mini's own structure -- even the CPU backend stops matching the
// float64 reference token for token, so neither backend can serve as the other's oracle there.
//
// TestInklingTinyOracleErrorByVisit measures why: the error against the reference grows about 1.33x per visit, so
// an opening 1e-6 reaches order 1 by visit 48 whatever the backend. Read that test before concluding anything
// about a backend from a token disagreement here.
func TestInklingTinyDepthSensitivity(t *testing.T) {
	type shape struct {
		name                              string
		layers, block, start, end, passes int
		assertExact                       bool
	}
	for _, c := range []shape{
		{"shallow_8visits", 6, 2, 2, 4, 2, true},
		{"shallow_10visits", 6, 2, 2, 4, 3, true},
		{"mid_12visits", 12, 2, 2, 4, 1, true},
		{"deep_24visits", 24, 6, 6, 18, 1, false},
		{"deep_48visits", 24, 6, 6, 18, 3, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			setForTest(t, &prefillTileForce, 1)
			oL, oB, oS, oE, oP, oSWA := ikLayers, ikBlock, ikStart, ikEnd, ikPasses, ikSWA
			ikLayers, ikBlock, ikStart, ikEnd, ikPasses = c.layers, c.block, c.start, c.end, c.passes
			ikSWA = make([]bool, c.layers)
			for i := range ikSWA {
				ikSWA[i] = (i+1)%6 != 0 // every sixth layer full-attention, as the real checkpoints have
			}
			defer func() {
				ikLayers, ikBlock, ikStart, ikEnd, ikPasses, ikSWA = oL, oB, oS, oE, oP, oSWA
			}()

			path, model := writeTinyInklingGGUF(t, 3)
			prompt := make([]int, 12)
			for i := range prompt {
				prompt[i] = (i*7 + 3) % ikVocab
			}
			model.kvQ8 = false
			want := tfDecode(model.greedy(prompt, 10))
			visits := c.start + (c.end-c.start)*c.passes + (c.layers - c.end)
			for _, plat := range tfSupportedPlatforms(t) {
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 512 << 20})
				got := tfRun(t, mr, [][]int{prompt}, 10)[0]
				if c.assertExact {
					require.Equal(t, want, got, "%v at %d visits", plat, visits)
					continue
				}
				t.Logf("%v at %d visits: matchesFloat64Reference=%v (want %q got %q)", plat, visits, got == want, want, got)
			}
			_ = fmt.Sprint
		})
	}
}
