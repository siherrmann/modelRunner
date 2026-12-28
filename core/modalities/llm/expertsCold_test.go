package llm

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// coldFile is a store whose experts come from a GGUF file, 6 of the 16 of a layer in host memory and the others cold.
func coldFile(t *testing.T) *expertStore {
	t.Helper()
	c, _ := flintSource(t)
	_, stored, err := allFormats.units(c, []bool{false, true, true})
	require.NoError(t, err)
	geometry, _, err := allFormats.units(c, []bool{false, true, true})
	require.NoError(t, err)
	d := cpuDriver(t)
	s := &expertStore{driver: d, layers: 3, experts: 16, topK: 2, visits: 2, isMoE: []bool{false, true, true}, places: make([]*expertLayer, 3),
		geometry: geometry, stored: stored, source: c, unitBytes: geometry[1].unitBytes()}
	t.Cleanup(s.close)
	s.stage, err = newExpertStage(d, s.unitBytes, 10)
	require.NoError(t, err)
	for l := 1; l < 3; l++ {
		s.places[l], err = newExpertLayer(d, geometry[l].unitBytes(), 16, 0, 6)
		require.NoError(t, err)
	}
	require.NoError(t, s.fill(expertLoad{}))
	require.NoError(t, s.newTable())
	s.residency = newExpertResidency(s)
	return s
}

func TestNewExpertStage(t *testing.T) {
	t.Run("free slots in host memory", func(t *testing.T) {
		g, err := newExpertStage(cpuDriver(t), 64, 3)
		require.NoError(t, err)
		defer g.close()
		assert.Equal(t, []int32{-1, -1, -1}, g.owner)
		assert.Len(t, g.host.bytes, 192)
	})
	t.Run("no memory", func(t *testing.T) {
		d, _ := pinningDriver(t, cpuDriver(t), errors.New("out of memory"))
		_, err := newExpertStage(d, 64, 3)
		assert.ErrorContains(t, err, "out of memory")
	})
}

func TestExpertStage_bytes(t *testing.T) {
	t.Run("the memory of the slot", func(t *testing.T) {
		g, err := newExpertStage(cpuDriver(t), 64, 3)
		require.NoError(t, err)
		defer g.close()
		g.bytes(2)[0] = 7
		assert.Len(t, g.bytes(2), 64)
		assert.Equal(t, byte(7), g.host.bytes[128])
	})
}

func TestExpertStage_address(t *testing.T) {
	t.Run("slots behind each other", func(t *testing.T) {
		g, err := newExpertStage(cpuDriver(t), 64, 3)
		require.NoError(t, err)
		defer g.close()
		assert.Equal(t, uint64(uintptr(unsafe.Pointer(&g.host.bytes[128]))), g.address(2))
	})
}

func TestExpertStage_claim(t *testing.T) {
	g := &expertStage{owner: []int32{-1, -1, -1}, round: make([]int32, 3), slot: map[int32]int{}}
	claim := func(t *testing.T, ids ...int32) (missing, evicted []int32) {
		missing, evicted, err := g.claim(ids)
		require.NoError(t, err)
		seen := map[int]bool{}
		for _, id := range ids {
			slot, ok := g.slot[id]
			require.True(t, ok)
			require.Equal(t, id, g.owner[slot])
			seen[slot] = true
		}
		require.Len(t, seen, len(ids), "a slot each")
		return missing, evicted
	}
	t.Run("free slots first", func(t *testing.T) {
		missing, evicted := claim(t, 10, 11)
		assert.Equal(t, []int32{10, 11}, missing)
		assert.Empty(t, evicted)
	})
	t.Run("what is there stays, and another one goes", func(t *testing.T) {
		missing, evicted := claim(t, 10, 20, 21)
		assert.Equal(t, []int32{20, 21}, missing)
		assert.Equal(t, []int32{11}, evicted)
	})
	t.Run("more than there is room for", func(t *testing.T) {
		_, _, err := g.claim([]int32{1, 2, 3, 4})
		assert.ErrorContains(t, err, "room for 3")
	})
}

func TestExpertStage_drop(t *testing.T) {
	t.Run("frees the slot, and nothing for an expert that is not there", func(t *testing.T) {
		g := &expertStage{owner: []int32{5}, round: []int32{1}, slot: map[int32]int{5: 0}}
		g.drop(4)
		assert.Len(t, g.slot, 1)
		g.drop(5)
		assert.Empty(t, g.slot)
		assert.Equal(t, []int32{-1}, g.owner)
	})
}

func TestExpertStage_close(t *testing.T) {
	t.Run("twice, and without a stage", func(t *testing.T) {
		d, pinned := pinningDriver(t, cpuDriver(t), nil)
		g, err := newExpertStage(d, 64, 1)
		require.NoError(t, err)
		g.close()
		g.close()
		(*expertStage)(nil).close()
		pinned.AssertNumberOfCalls(t, "FreePinned", 1)
	})
}

func TestExpertStore_readExpert(t *testing.T) {
	t.Run("as stored in a file", func(t *testing.T) {
		s := coldFile(t)
		got := make([]byte, s.geometry[1].unitBytes())
		require.NoError(t, s.readExpert(0, 1, 5, got))
		assert.Equal(t, wantUnit(t, s, s.source, 1, 5), got)
	})
	t.Run("one matrix converted, the others not", func(t *testing.T) {
		s := coldFile(t)
		g, err := allFormats.geometry(s.stored[1], 3, 8)
		require.NoError(t, err)
		s.geometry[1] = g
		got := make([]byte, g.unitBytes())
		require.NoError(t, s.readExpert(0, 1, 5, got))
		assert.Equal(t, wantUnit(t, s, s.source, 1, 5), got)
	})
	t.Run("a checkpoint that fails", func(t *testing.T) {
		s := coldFile(t)
		s.source = failingSource{s.source}
		assert.ErrorContains(t, s.readExpert(0, 1, 5, make([]byte, s.unitBytes)), "expert 5: boom")
	})
}

func TestExpertStore_readExperts(t *testing.T) {
	s := coldFile(t)
	t.Run("every expert once, many at the same time", func(t *testing.T) {
		got := make([][]byte, 16)
		require.NoError(t, s.readExperts(len(got), func(i int) (int, int, []byte) {
			got[i] = make([]byte, s.geometry[2].unitBytes())
			return 2, i, got[i]
		}))
		for e := range got {
			assert.Equal(t, wantUnit(t, s, s.source, 2, e), got[e])
		}
	})
	t.Run("none", func(t *testing.T) { assert.NoError(t, s.readExperts(0, nil)) })
}

func TestExpertStore_fetch(t *testing.T) {
	s := coldFile(t)
	check := func(t *testing.T, l int, experts ...int32) {
		t.Helper()
		require.NoError(t, s.fetch(l, experts))
		for _, e := range experts {
			got, ok := tableUnit(t, s, l, int(e))
			require.True(t, ok)
			require.Equal(t, wantUnit(t, s, s.source, l, int(e)), got, "layer %d expert %d", l, e)
		}
	}
	t.Run("the chosen experts can be read, wherever they were", func(t *testing.T) {
		for range 3 { // the layers overwrite each other's experts
			check(t, 1, 0, 3, 6, 9, 15)
			check(t, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
		}
	})
	t.Run("an expert that had to go has no address", func(t *testing.T) {
		assert.NotContains(t, s.stage.slot, int32(16+9))
		assert.Zero(t, s.tableShadow[16+9])
	})
	t.Run("what is there is not read again", func(t *testing.T) {
		check(t, 1, 15)
		before := s.residency.fetched
		check(t, 1, 0, 15)
		assert.Equal(t, before, s.residency.fetched)
	})
	t.Run("an expert that does not exist", func(t *testing.T) {
		assert.ErrorContains(t, s.fetch(1, []int32{16}), "the router chose")
		assert.ErrorContains(t, s.fetch(1, []int32{-1}), "the router chose")
	})
	t.Run("a failed read leaves no expert behind", func(t *testing.T) {
		good := s.source
		s.source = failingSource{good}
		assert.ErrorContains(t, s.fetch(1, []int32{7}), "boom")
		s.source = good
		check(t, 1, 7)
	})
}

func TestExpertStore_admit(t *testing.T) {
	t.Run("a cold expert takes a place, the other one becomes cold", func(t *testing.T) {
		s := coldFile(t)
		require.NoError(t, s.fetch(1, []int32{15}))
		require.NoError(t, s.admit([]expertSwap{{layer: 1, out: 2, in: 15}}))
		require.NoError(t, s.uploadTable())
		assert.Equal(t, int32(2), s.places[1].place[15])
		assert.Equal(t, int32(coldExpert), s.places[1].place[2])
		assert.Empty(t, s.stage.slot, "its slot is free")
		got, ok := tableUnit(t, s, 1, 15)
		require.True(t, ok)
		assert.Equal(t, wantUnit(t, s, s.source, 1, 15), got)
		_, ok = tableUnit(t, s, 1, 2)
		assert.False(t, ok)
	})
	t.Run("a failed read", func(t *testing.T) {
		s := coldFile(t)
		good := s.source
		s.source = failingSource{s.source}
		assert.ErrorContains(t, s.admit([]expertSwap{{layer: 1, out: 2, in: 15}}), "boom")
		s.source = good
		assert.Equal(t, 5, s.places[1].warm)
		require.NoError(t, s.fetch(1, []int32{2, 15}), "both are cold, whatever the read has left in the place")
		for _, e := range []int{2, 15} {
			got, ok := tableUnit(t, s, 1, e)
			require.True(t, ok)
			assert.Equal(t, wantUnit(t, s, good, 1, e), got)
		}
	})
}

func TestExpertStore_splitRoutes(t *testing.T) {
	prog, err := gprogram.NewProgramBuilder().Scale(0, 0, 1, 1).MoERoute(0, 0, 1, 4, 2, 0, 1, 3).Scale(0, 0, 2, 1).MoERoute(0, 0, 1, 4, 2, 0, 1, 5).Scale(0, 0, 3, 1).Scale(0, 0, 4, 1).Build()
	require.NoError(t, err)
	t.Run("whole when every expert has a place", func(t *testing.T) {
		for _, s := range []*expertStore{nil, {}} {
			pieces, err := s.splitRoutes(prog)
			require.NoError(t, err)
			assert.Equal(t, []programPiece{{prog: prog}}, pieces)
		}
	})
	t.Run("cut behind every router", func(t *testing.T) {
		pieces, err := (&expertStore{stage: &expertStage{}}).splitRoutes(prog)
		require.NoError(t, err)
		require.Len(t, pieces, 3)
		var ops []gprogram.VMMicroOp
		for _, p := range pieces {
			ops = append(ops, p.prog.Ops()...)
		}
		assert.Equal(t, prog.Ops(), ops)
		assert.Equal(t, [2]uint32{3, 5}, [2]uint32{pieces[0].route.Pad[0], pieces[1].route.Pad[0]})
		assert.Nil(t, pieces[2].route)
	})
}

// TestModelRunner_executePieces: a model answers the same wherever its experts are.
func TestModelRunner_executePieces(t *testing.T) {
	load := func(t *testing.T, path string, options ExpertOptions) (*ModelRunner, ExpertStats) {
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, WeightQuant: "native", Experts: options})
		st, ok := mr.ExpertStats()
		require.True(t, ok)
		return mr, st
	}
	flint, _ := writeTinyFlintGGUF(t, 5)
	inkling, _ := writeTinyInklingGGUF(t, 16)
	for name, path := range map[string]string{"flint": flint, "inkling 2, which passes some layers several times": inkling} {
		t.Run(name, func(t *testing.T) {
			whole, all := load(t, path, ExpertOptions{})
			require.Zero(t, all.InFile)
			require.Zero(t, all.InVRAM)
			want := tfRun(t, whole, tfPrompts(), 12)
			for place, options := range map[string]ExpertOptions{
				"VRAM":                 {VRAMBytes: 1 << 30, HostBytes: -1},
				"VRAM and host memory": {VRAMBytes: all.HostBytes / 3},
				"host memory and file": {HostBytes: all.HostBytes * 7 / 10},
				"everywhere":           {VRAMBytes: all.HostBytes / 5, HostBytes: all.HostBytes * 6 / 10},
			} {
				t.Run(place, func(t *testing.T) {
					mr, st := load(t, path, options)
					n := st.Layers * st.Experts
					assert.Equal(t, options.VRAMBytes > 0, st.InVRAM > 0)
					assert.Equal(t, place == "VRAM", st.InVRAM == n)
					assert.Equal(t, place == "host memory and file" || place == "everywhere", st.InFile > 0)
					assert.Equal(t, want, tfRun(t, mr, tfPrompts(), 12))
					st, _ = mr.ExpertStats()
					assert.Equal(t, st.InFile > 0, st.DecodeFileBytes > 0)
				})
			}
		})
	}
}
