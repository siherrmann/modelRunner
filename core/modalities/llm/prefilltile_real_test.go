package llm

import (
	"context"
	"fmt"
	"testing"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestPrefillTileGreedyIdentical: the greedy continuation of a ~3400 token prompt is the same whatever tile the prefill uses (256 rows forced through prefillTileForce, the 64-row
// tiles the old least-padding rule picked for some lengths, and the automatic choice, 512 rows for a long dense prompt). It is the check behind denseTileMaxRows. CODER_E2E=1.
func TestPrefillTileGreedyIdentical(t *testing.T) {
	mr, ids := attnRepeatRunner(t)
	toks, _ := attnRepeatLayout(t, mr, ids, 30, 110, 24, 0)
	gen := func() string {
		mr.ClearPrefixCache()
		out, err := mr.GenerateBatched(context.Background(), [][]int32{toks}, text.SamplingConfig{Temperature: 0}, 24, nil, nil, &BatchedExtras{ImageTokenID: -1})
		require.NoError(t, err)
		require.Len(t, out, 1)
		return out[0]
	}
	auto := gen()
	require.NotEmpty(t, auto)
	for _, tile := range []int{64, 256} {
		t.Run(fmt.Sprintf("tile_%d", tile), func(t *testing.T) {
			setForTest(t, &prefillTileForce, tile)
			assert.Equal(t, auto, gen(), "tile %d rows", tile)
		})
	}
}
