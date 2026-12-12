package llm

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestResidentLayerWeightsSurviveLoad: the weight bytes a layer holds on the device after loading are the bytes the
// host packed, to the byte.
//
// The loader touches every resident layer with one GPU program so the allocation is faulted in and resident
// (engineLoad.go). That touch used to run `Scale` IN PLACE over the first 32 floats of each layer with a factor of
// 1.0 -- which is a no-op for every finite float, and is why it read as free. It is not a no-op for a NaN: a GPU
// multiply returns the CANONICAL quiet NaN, dropping the sign and the payload. Quantised weight bytes are arbitrary,
// so about one aligned 4-byte window in 250 encodes a NaN, and the touch rewrote up to 4 bytes of the first weight
// block of EVERY resident layer -- silently, on every architecture and quantisation, for one output row per layer.
// It took an exact float64 reference to see it at all, so this test guards the bytes directly.
func TestResidentLayerWeightsSurviveLoad(t *testing.T) {
	// Pick a toy whose weights actually carry a NaN-pattern word inside the prefix the touch covers, so the test
	// exercises the mechanism instead of only asserting bytes that were never at risk. The weights are random
	// Q4_1 bytes, so a given seed either has such a word or does not.
	var path string
	var model *ikModel
	for _, seed := range []int64{3, 4, 5, 6, 7, 8, 9, 10, 11, 12} {
		p, m := writeTinyInklingGGUF(t, seed)
		for _, L := range m.layers {
			for i := 0; i+4 <= 32*4 && i+4 <= len(L.q.data); i += 4 {
				if math.IsNaN(float64(math.Float32frombits(binary.LittleEndian.Uint32(L.q.data[i : i+4])))) {
					path, model = p, m
					break
				}
			}
			if model != nil {
				break
			}
		}
		if model != nil {
			t.Logf("toy seed %d carries a NaN-pattern weight word in the touched prefix", seed)
			break
		}
	}
	if model == nil {
		t.Skip("no toy seed carries a NaN-pattern word in the first 32 floats of a layer")
	}
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			require.NoError(t, mr.Gpuer.Driver.SynchronizeDevice())
			nanInTouchedPrefix := 0
			for l := range model.layers {
				off := mr.layouts[l].ExtraOffset("attn_q")
				if off < 0 || l >= len(mr.residentLayers) || mr.residentLayers[l] == nil {
					continue
				}
				want := model.layers[l].q.data
				got := make([]byte, len(want))
				require.NoError(t, mr.Gpuer.Driver.MemcpyD2H(got, mr.residentLayers[l].Offset(off, int64(len(want)))))
				for i := 0; i+4 <= len(want); i += 4 {
					w := binary.LittleEndian.Uint32(want[i : i+4])
					// 32 floats is what the touch covered; a word there that reads as a NaN is what used to be lost
					if i < 32*4 && math.IsNaN(float64(math.Float32frombits(w))) {
						nanInTouchedPrefix++
					}
				}
				require.Equal(t, want, got, "layer %d attn_q on %v differs from the bytes the host packed", l, plat)
			}
			require.Positive(t, nanInTouchedPrefix, "the chosen toy should carry a NaN-pattern word in the touched prefix")
		})
	}
}
