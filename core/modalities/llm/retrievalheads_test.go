package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

func testProfile() *HeadProfile {
	return &HeadProfile{
		Layers: []blocks.AttnMassLayer{{Slot: 0, NHeads: 3, Supported: true}, {Slot: 1, NHeads: 2, Supported: true}, {Slot: 2, NHeads: 2, Supported: false}},
		MRR:    [][]float64{{0.2, 0.9, 0.9}, {0.9, 0.1}, {1, 1}},
		Top1:   [][]float64{{0, 1, 1}, {1, 0}, {1, 1}},
		Share:  [][]float64{{0, 0, 0}, {0, 0}, {0, 0}},
	}
}

func TestHeadProfileSelect(t *testing.T) {
	p := testProfile()
	sel := p.Select(SelectOptions{TopK: 3})
	// the three heads with MRR 0.9, ties in (slot, head) order; the unsupported layer is never chosen
	require.Equal(t, []SelectedHead{{0, 1, 0.9, 1}, {0, 2, 0.9, 1}, {1, 0, 0.9, 1}}, sel)
	require.Len(t, p.Select(SelectOptions{TopK: 10, MinMRR: 0.5}), 3)
	require.Len(t, p.Select(SelectOptions{}), 5) // default TopK 16 keeps every supported head

	w := p.Weights(sel, SelectOptions{})
	require.InDelta(t, 1.0/3, float64(w[0][1]), 1e-6)
	require.Zero(t, w[0][0])
	require.Len(t, w[2], 2)
	var sum float64
	for _, row := range p.Weights(sel, SelectOptions{PerLayer: true}) {
		for _, v := range row {
			sum += float64(v)
		}
	}
	require.InDelta(t, 1, sum, 1e-6)
	pl := p.Weights(sel, SelectOptions{PerLayer: true})
	require.InDelta(t, 0.25, float64(pl[0][1]), 1e-6) // two used layers: 1/2 each, layer 0 split between 2 heads
	require.InDelta(t, 0.5, float64(pl[1][0]), 1e-6)
}

func TestHeadProfileSignatureAndStore(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m.gguf")
	require.NoError(t, os.WriteFile(model, []byte("model bytes v1"), 0o644))
	p := testProfile()
	sig, err := HeadSignature(model, p.Layers)
	require.NoError(t, err)
	p.Signature, p.Model = sig, model
	require.NoError(t, p.Save(HeadProfilePath(model)))
	got, err := LoadHeadProfile(model, p.Layers)
	require.NoError(t, err)
	require.Equal(t, p.MRR, got.MRR)

	require.NoError(t, os.WriteFile(model, []byte("model bytes v2 (requantised)"), 0o644))
	_, err = LoadHeadProfile(model, p.Layers)
	require.ErrorContains(t, err, "another model file")

	require.NoError(t, os.WriteFile(model, []byte("model bytes v1"), 0o644))
	other := append([]blocks.AttnMassLayer(nil), p.Layers...)
	other[0].HeadDim = 64
	_, err = LoadHeadProfile(model, other)
	require.ErrorContains(t, err, "layer structure")
	_, err = LoadHeadProfile(filepath.Join(dir, "none.gguf"), nil)
	require.ErrorIs(t, err, os.ErrNotExist)
}
