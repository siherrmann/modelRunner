package llm

import (
	"errors"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gmocks "github.com/siherrmann/gpuer/backend/mocks"
)

// expertsInVRAM lists the experts of a layer that are there.
func expertsInVRAM(s *expertStore, layer int) (out []int) {
	for e, p := range s.places[layer].place {
		if inVRAM(s.places[layer], p) {
			out = append(out, e)
		}
	}
	return out
}

// checkExperts compares every expert the device's table names with the checkpoint, and the places with the table.
func checkExperts(t *testing.T, s *expertStore) {
	t.Helper()
	cfg := expertConfig(8, 32, 32)
	source, err := newExpertSource(stackedExperts(t, cfg, 3, 3), cfg)
	require.NoError(t, err)
	for l := 1; l < 3; l++ {
		for e, place := range s.places[l].place {
			got, ok := tableUnit(t, s, l, e)
			assert.Equal(t, place != coldExpert, ok)
			if ok {
				assert.Equal(t, wantUnit(t, s, source, l, e), got, "layer %d expert %d", l, e)
			}
		}
	}
}

func TestInVRAM(t *testing.T) {
	t.Run("the first places, and never a cold expert", func(t *testing.T) {
		y := &expertLayer{hot: 2}
		assert.Equal(t, []bool{false, true, true, false}, []bool{inVRAM(y, coldExpert), inVRAM(y, 0), inVRAM(y, 1), inVRAM(y, 2)})
	})
}

func TestNewExpertResidency(t *testing.T) {
	t.Run("no uses yet", func(t *testing.T) {
		r := newExpertResidency(&expertStore{layers: 3, experts: 8})
		assert.Equal(t, [3]int{24, 24, 24}, [3]int{len(r.score), len(r.prev), len(r.cur)})
	})
}

func TestExpertResidency_refresh(t *testing.T) {
	t.Run("used experts come into VRAM, from host memory and from the file", func(t *testing.T) {
		s := splitStore(t)
		assert.Equal(t, []int{0, 1, 2}, expertsInVRAM(s, 1))
		useExperts(t, s, 1, 4, 5, 6, 7)
		require.NoError(t, s.residency.refresh())
		assert.Equal(t, []int{5, 6, 7}, expertsInVRAM(s, 1))
		assert.Equal(t, []int{0, 1, 2}, expertsInVRAM(s, 2), "the other layer has no uses")
		assert.Equal(t, uint64(3), s.residency.moved)
		checkExperts(t, s)
	})
	t.Run("nothing new, nothing moves", func(t *testing.T) {
		s := splitStore(t)
		useExperts(t, s, 1, 4, 5, 6, 7)
		require.NoError(t, s.residency.refresh())
		before := slices.Clone(s.tableShadow)
		require.NoError(t, s.residency.refresh())
		assert.Equal(t, before, s.tableShadow)
	})
	t.Run("a long prompt does not outweigh the answer", func(t *testing.T) {
		s := splitStore(t)
		useExperts(t, s, 1, 4000, 0, 1, 2)
		useExperts(t, s, 2, 4000, 0, 1, 2)
		require.NoError(t, s.residency.refresh())
		for range 12 {
			useExperts(t, s, 1, 4, 5, 6, 7)
			useExperts(t, s, 2, 4, 5, 6, 7)
			require.NoError(t, s.residency.refresh())
		}
		assert.Equal(t, []int{5, 6, 7}, expertsInVRAM(s, 1))
		checkExperts(t, s)
	})
	t.Run("the device fails", func(t *testing.T) {
		d := gmocks.NewMockGPUDriver(t)
		d.EXPECT().SynchronizeDevice().Return(errors.New("lost"))
		assert.ErrorContains(t, newExpertResidency(&expertStore{driver: d}).refresh(), "lost")
	})
}

func TestExpertResidency_count(t *testing.T) {
	uses := func(s *expertStore, n uint32) *expertResidency {
		for l := 1; l < 3; l++ {
			s.residency.cur[l*8], s.residency.cur[l*8+7] = n, n
		}
		return s.residency
	}
	t.Run("rows, hits and misses", func(t *testing.T) {
		r := uses(splitStore(t), 3)
		assert.Equal(t, 3, r.count())
		assert.Equal(t, [2]uint64{6, 6}, [2]uint64{r.hits, r.misses})
		assert.InDelta(t, 3, r.score[8], 1e-6)
		assert.Zero(t, r.count(), "counted already")
		assert.InDelta(t, 3*expertScoreDecay, r.score[8], 1e-6)
	})
	t.Run("a prompt counts as much as a few steps", func(t *testing.T) {
		r := uses(splitStore(t), 800)
		assert.Equal(t, 800, r.count())
		assert.InDelta(t, expertPromptRows, r.score[8], 1e-3)
	})
	t.Run("a layer that a token passes twice is no second row", func(t *testing.T) {
		s := splitStore(t)
		s.visits = 4
		assert.Equal(t, 2, uses(s, 4).count())
	})
	t.Run("counters that start again at zero", func(t *testing.T) {
		s := splitStore(t)
		s.residency.prev[8], s.residency.cur[8] = 1<<32-1, 1
		s.residency.count()
		assert.Equal(t, uint64(2), s.residency.hits)
	})
}

func TestExpertResidency_swaps(t *testing.T) {
	outside := func(y *expertLayer, p int32) bool { return int(p) >= y.hot }
	s := splitStore(t)
	for l := 1; l < 3; l++ {
		s.places[l].place = []int32{0, 1, 2, 3, 4, 5, 6, coldExpert}
	}
	r := s.residency
	copy(r.score[8:16], []float32{9, 1, 5, 8, 0, 20, 0, 5.5})
	copy(r.score[16:24], []float32{0, 0, 0, 3, 0, 0, 0, 0})
	t.Run("the most useful first, with a margin", func(t *testing.T) {
		assert.Equal(t, []expertSwap{{1, 1, 5, 19}, {1, 2, 3, 3}, {2, 0, 3, 3}}, r.swaps(10, inVRAM, outside))
	})
	t.Run("no more than the limit", func(t *testing.T) { assert.Len(t, r.swaps(1, inVRAM, outside), 1) })
	t.Run("nothing inside or nothing outside", func(t *testing.T) {
		never := func(*expertLayer, int32) bool { return false }
		assert.Empty(t, r.swaps(10, never, outside))
		assert.Empty(t, r.swaps(10, inVRAM, never))
	})
}

func TestExpertResidency_beginDecode(t *testing.T) {
	t.Run("restarts the numbers of the decode only", func(t *testing.T) {
		r := &expertResidency{hits: 5, misses: 4, decodeHits: 3, decodeMisses: 2, fetched: 7}
		r.beginDecode()
		assert.Equal(t, expertResidency{hits: 5, misses: 4, fetched: 7, decodeFetched: 7}, *r)
	})
}

func TestExpertStats_HitRate(t *testing.T) {
	t.Run("share of uses in VRAM", func(t *testing.T) {
		assert.InDelta(t, 0.75, ExpertStats{Hits: 3, Misses: 1}.HitRate(), 1e-9)
		assert.Zero(t, ExpertStats{}.HitRate())
	})
}

func TestModelRunner_ExpertStats(t *testing.T) {
	t.Run("places and uses", func(t *testing.T) {
		s := splitStore(t)
		useExperts(t, s, 1, 2, 0, 5)
		require.NoError(t, s.residency.refresh())
		s.residency.fetched = 3
		st, ok := (&ModelRunner{experts: s}).ExpertStats()
		require.True(t, ok)
		const unit = 3 * 32 * 20
		assert.Equal(t, ExpertStats{Layers: 2, Experts: 8, InVRAM: 6, VRAMBytes: 6 * unit, HostBytes: 10 * unit, Hits: 2, Misses: 2, DecodeHits: 2, DecodeMisses: 2,
			DecodeHostBytes: 2 * unit, Moved: 1, InFile: 4, DecodeFileBytes: 3 * unit}, st)
	})
	t.Run("a model without", func(t *testing.T) {
		_, ok := (&ModelRunner{}).ExpertStats()
		assert.False(t, ok)
	})
}

func TestExpertStore_decodeStep(t *testing.T) {
	t.Run("a model without experts", func(t *testing.T) { assert.NoError(t, (*expertStore)(nil).decodeStep(0)) })
	t.Run("after the prompt, then every few steps", func(t *testing.T) {
		s := splitStore(t)
		useExperts(t, s, 1, 4, 5)
		require.NoError(t, s.decodeStep(0))
		assert.Equal(t, uint64(1), s.residency.moved)
		assert.Zero(t, s.residency.decodeMisses, "the prompt is not part of the decode")
		useExperts(t, s, 1, 4, 6)
		for step := 1; step < expertRefreshSteps; step++ {
			require.NoError(t, s.decodeStep(step))
		}
		assert.Equal(t, uint64(1), s.residency.moved)
		require.NoError(t, s.decodeStep(expertRefreshSteps))
		assert.Equal(t, uint64(2), s.residency.moved)
		assert.Equal(t, uint64(4), s.residency.decodeMisses)
	})
	t.Run("the device fails", func(t *testing.T) {
		d := gmocks.NewMockGPUDriver(t)
		d.EXPECT().SynchronizeDevice().Return(errors.New("lost"))
		s := &expertStore{driver: d}
		s.residency = newExpertResidency(s)
		assert.ErrorContains(t, s.decodeStep(0), "lost")
	})
}
