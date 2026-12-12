package extract

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
)

// requireXBase returns the gliner-x-base checkpoint, see grapherModel.
func requireXBase(t *testing.T) string {
	t.Helper()
	return grapherModel(t, "gliner-x-base")
}
func TestXBaseSmoke(t *testing.T) {
	dir := requireXBase(t)
	for _, plat := range goldPlatforms(t) {
		p := NewExtractPipeline(plat, dir)
		r, err := p.CreateExtraction(context.Background(), ExtractInput{
			Texts:     []string{"Der Käufer zahlt gemäß § 433 BGB den Kaufpreis an Angela Merkel in Berlin."},
			Labels:    []string{"person", "location", "law"},
			Threshold: 0.3,
		})
		require.NoError(t, err)
		res := r[0]
		for _, e := range res.Entities {
			t.Logf("%v: %d-%d %v %.4f", plat, e.Start, e.End, e.Label, e.Score)
		}
		require.NoError(t, p.Close())
	}
}
