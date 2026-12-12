package llm

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const gib = int64(1) << 30

func layers(n int, each int64) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = each
	}
	return out
}

func TestPlanVRAM(t *testing.T) {
	// a 16 GB card, 64 layers of 250 MB (a 16 GB model), KV 1.1 GB + scratch 0.5 GB for the big model
	card := VRAMInput{FreeBytes: 15 * gib, TotalBytes: 16 * gib, LayerBytes: layers(64, 250<<20), FixedBytes: gib + gib/10 + VRAMScratchBytes}

	t.Run("a model that fits is not streamed", func(t *testing.T) {
		in := card
		in.LayerBytes = layers(30, 250<<20) // 7.3 GB
		p, err := PlanVRAM(in)
		require.NoError(t, err)
		assert.False(t, p.Streaming())
		assert.Equal(t, 30, p.NumResident)
		assert.Zero(t, p.StreamedBytes)
	})

	t.Run("a model that does not fit streams the rest, no flag", func(t *testing.T) {
		p, err := PlanVRAM(card)
		require.NoError(t, err)
		require.True(t, p.Streaming())
		assert.Equal(t, 64, p.NumResident+p.StreamedLayers)
		assert.Equal(t, int64(p.StreamedLayers)*250<<20, p.StreamedBytes)
		// what is resident plus two staging slots plus the fixed part and the safety slice stays inside the free memory
		used := p.ResidentLayerBytes + 2*p.SlotBytes + card.FixedBytes + VRAMSafetyBytes
		assert.LessOrEqual(t, used, card.FreeBytes)
		assert.Greater(t, used, card.FreeBytes-250<<20, "no layer that would still have fit is left out")
	})

	t.Run("small models are reserved first and in full", func(t *testing.T) {
		without, err := PlanVRAM(card)
		require.NoError(t, err)
		in := card
		in.Small = []VRAMSmall{{Name: "embedder", Bytes: 2 * gib}, {Name: "entities", Bytes: 3 * gib}}
		with, err := PlanVRAM(in)
		require.NoError(t, err)
		assert.Equal(t, 5*gib, with.SmallReserved)
		assert.Equal(t, without.LayerBudget-5*gib, with.LayerBudget)
		// the big model gives up exactly the layers that the small models take (20 of 250 MB)
		assert.InDelta(t, float64(without.NumResident-with.NumResident), float64(5*gib)/float64(250<<20), 1)
		assert.Equal(t, 64, with.NumResident+with.StreamedLayers)
	})

	t.Run("a small model that is loaded already is not reserved twice", func(t *testing.T) {
		// the free memory the caller passes no longer contains the 2 GB of the loaded embedder
		in := card
		in.FreeBytes = 13 * gib
		in.Small = []VRAMSmall{{Name: "embedder", Bytes: 2 * gib, Loaded: true}}
		loaded, err := PlanVRAM(in)
		require.NoError(t, err)
		in.FreeBytes = 15 * gib
		in.Small = []VRAMSmall{{Name: "embedder", Bytes: 2 * gib}}
		notYet, err := PlanVRAM(in)
		require.NoError(t, err)
		assert.Equal(t, notYet.NumResident, loaded.NumResident, "the same split whether the embedder is loaded or only announced")
		assert.Zero(t, loaded.SmallReserved)
		assert.Equal(t, 2*gib, loaded.SmallLoaded)
	})

	t.Run("a floor that is already loaded counts as the model's own", func(t *testing.T) {
		in := card
		in.FreeBytes = card.FreeBytes - 3*(250<<20) // three floor layers are in VRAM
		in.ResidentBytes = 3 * (250 << 20)
		withFloor, err := PlanVRAM(in)
		require.NoError(t, err)
		whole, err := PlanVRAM(card)
		require.NoError(t, err)
		assert.Equal(t, whole.NumResident, withFloor.NumResident)
		assert.Equal(t, whole.ResidentLayerBytes-3*(250<<20), withFloor.ArenaBytes(3*(250<<20)))
	})

	t.Run("the safety slice can be changed", func(t *testing.T) {
		a, err := PlanVRAM(card)
		require.NoError(t, err)
		in := card
		in.SafetyBytes = 3 * gib
		b, err := PlanVRAM(in)
		require.NoError(t, err)
		assert.Less(t, b.NumResident, a.NumResident)
		assert.Equal(t, 3*gib, b.SafetyBytes)
	})

	t.Run("nothing fits: an error that names the numbers", func(t *testing.T) {
		in := card
		in.Small = []VRAMSmall{{Name: "huge", Bytes: 14 * gib}}
		_, err := PlanVRAM(in)
		require.ErrorIs(t, err, ErrVRAMPlan)
		assert.Contains(t, err.Error(), "small models")
	})

	t.Run("the streamed part must fit in host RAM", func(t *testing.T) {
		in := card
		in.HostBytes = 8 * gib // 70 % = 5.6 GB, the model streams about 5 GB: fits
		p, err := PlanVRAM(in)
		require.NoError(t, err)
		in.HostBytes = 4 * gib
		_, err = PlanVRAM(in)
		require.ErrorIs(t, err, ErrVRAMPlan)
		assert.Contains(t, err.Error(), "host RAM")
		_ = p
	})

	t.Run("the log line says budget, reservation, residency and host need", func(t *testing.T) {
		in := card
		in.Small = []VRAMSmall{{Name: "embedder", Bytes: 2 * gib}}
		p, err := PlanVRAM(in)
		require.NoError(t, err)
		line := p.String()
		for _, want := range []string{"[VRAM] budget", "embedder 2.00 GB reserved", "layers resident", "streamed", "host RAM"} {
			assert.Contains(t, line, want)
		}
	})
}

func TestSmallModelBytes(t *testing.T) {
	assert.Equal(t, int64(800<<20)+int64(800<<20)/8+320<<20, SmallModelBytes(800<<20))
}

// TestSmallModelFromDirEG2: the estimate of EmbeddingGemma 2 comes from the weight-format rule (f32 file: matrices fp16, the 512 MB
// embedding table Q8_0) and lies near the measured footprint (about 0.8 GB with the Q8_0 embedding table; baseline/WeightFormats-report.md),
// well below the old 1.84 GB file-size estimate. The vision and audio towers load on first use and are not reserved.
func TestSmallModelFromDirEG2(t *testing.T) {
	dir := "../../../.cache/embeddinggemma-2"
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("no EmbeddingGemma 2 checkpoint: %v", err)
	}
	got := float64(SmallModelFromDir("embedder", dir, false).Bytes) / float64(gib)
	t.Logf("EG2 estimate %.2f GiB", got)
	assert.InDelta(t, 0.8, got, 0.3)
}
