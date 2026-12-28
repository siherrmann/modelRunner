package llm

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
)

// allFormats are the kernels of a platform that has them all, metalFormats those of one that only reads Q4_1.
var (
	allFormats   = newExpertFormats(backend.MoEAllCaps())
	metalFormats = newExpertFormats(backend.MoECaps{Formats: []backend.QuantType{backend.QUANT_Q_4_1}})
)

// testGeometry is the geometry of gated experts of ff rows of hidden values.
func testGeometry(t *testing.T, gateUp, down uint32, hidden, ff int) expertGeometry {
	t.Helper()
	g, err := allFormats.geometry(expertLayout{hidden: hidden, ff: ff}, gateUp, down)
	require.NoError(t, err)
	return g
}

func TestNewExpertFormats(t *testing.T) {
	t.Run("all of them", func(t *testing.T) {
		assert.Len(t, allFormats, len(expertQuants))
		assert.Equal(t, expertWeights{gprogram.QUANT_Q_6_K, 256, 210}, allFormats[14])
		assert.Equal(t, 32, allFormats[30].elems, "the kernels read 16-bit floats in groups")
	})
	t.Run("one", func(t *testing.T) {
		assert.Equal(t, expertFormats{3: {gprogram.QUANT_Q_4_1, 32, 20}}, metalFormats)
	})
}

func TestExpertFormats_density(t *testing.T) {
	t.Run("bytes per value", func(t *testing.T) {
		assert.InDelta(t, 20.0/32, allFormats.density(3), 1e-9)
		assert.InDelta(t, 2, allFormats.density(1), 1e-9)
	})
}

func TestExpertFormats_kept(t *testing.T) {
	for _, c := range []struct {
		name     string
		f        expertFormats
		typ      uint32
		density  float64
		want     uint32
		wantFail bool
	}{
		{"a format with kernels stays", allFormats, 39, 17.0 / 32, 39, false},
		{"tier units stay everywhere", metalFormats, expertTierType, 0, expertTierType, false},
		{"fp32 becomes fp16, the largest there is", allFormats, 0, 4, 1, false},
		{"Q5_0 becomes the next larger one", allFormats, 6, 22.0 / 32, 8, false},
		{"FP8 on a platform with Q4_1 only", metalFormats, formats.TYPE_FP_8_B, 132.0 / 128, 3, false},
		{"Q4_0 on a platform with Q4_1 only", metalFormats, 2, 18.0 / 32, 3, false},
		{"no kernels at all", expertFormats{}, 3, 20.0 / 32, 0, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := c.f.kept(c.typ, c.density)
			assert.Equal(t, c.wantFail, err != nil)
			assert.Equal(t, c.want, got)
		})
	}
}

func TestExpertFormats_geometry(t *testing.T) {
	t.Run("gate, up and down of different formats", func(t *testing.T) {
		g := testGeometry(t, 12, 14, 512, 256)
		assert.Equal(t, uint32(256*2*144), g.MatBytes)
		assert.Equal(t, int64(512*210), g.downBytes)
		assert.Equal(t, [2]gprogram.VMQuantType{gprogram.QUANT_Q_4_K, gprogram.QUANT_Q_6_K}, [2]gprogram.VMQuantType{g.GateUp, g.Down})
	})
	t.Run("without a gate, the halves of up", func(t *testing.T) {
		g, err := allFormats.geometry(expertLayout{hidden: 512, ff: 256, gateless: true}, 12, 14)
		require.NoError(t, err)
		assert.Equal(t, uint32(256*144), g.MatBytes)
	})
	t.Run("tier units have room for the largest one", func(t *testing.T) {
		g, err := metalFormats.geometry(expertLayout{hidden: 512, ff: 512}, expertTierType, expertTierType)
		require.NoError(t, err)
		mat, unit, err := tierGeometry(512, 512)
		require.NoError(t, err)
		assert.Equal(t, unit, g.unitBytes())
		assert.Equal(t, uint32(mat), g.MatBytes)
		assert.Equal(t, gprogram.QUANT_MOE_TIER, g.GateUp)
		assert.Equal(t, gprogram.QUANT_MOE_TIER, g.Down)
	})
	for name, c := range map[string]struct {
		gateUp, down uint32
		hidden, ff   int
	}{"rows of gate": {12, 8, 96, 256}, "rows of down": {8, 12, 256, 96}, "no kernels": {0, 8, 256, 256}, "nothing": {8, 8, 0, 0}} {
		t.Run("refuses "+name, func(t *testing.T) {
			_, err := allFormats.geometry(expertLayout{hidden: c.hidden, ff: c.ff}, c.gateUp, c.down)
			assert.Error(t, err)
		})
	}
}

func TestTierGeometry(t *testing.T) {
	t.Run("the largest of all combinations", func(t *testing.T) {
		mat, unit, err := tierGeometry(512, 1024)
		require.NoError(t, err)
		for _, gu := range backend.MoETierFormats {
			for _, dn := range backend.MoETierFormats {
				_, size, err := backend.MoETierUnit(gu, dn, 512, 1024)
				require.NoError(t, err)
				assert.LessOrEqual(t, size, unit)
			}
			m, err := backend.MoETierMatBytes(gu, 1024, 512)
			require.NoError(t, err)
			assert.LessOrEqual(t, m, mat)
		}
	})
	t.Run("no whole blocks", func(t *testing.T) {
		_, _, err := tierGeometry(32, 32)
		assert.Error(t, err)
	})
}

func TestExpertGeometry_unitBytes(t *testing.T) {
	t.Run("two matrices and down", func(t *testing.T) {
		assert.Equal(t, int64(2*32*20+32*34), testGeometry(t, 3, 8, 32, 32).unitBytes())
	})
}

func TestExpertGeometry_matrices(t *testing.T) {
	g := testGeometry(t, 3, 8, 32, 32)
	for name, c := range map[string][4]int64{"gate": {0, 1, 0, 640}, "up": {1, 1, 640, 640}, "both": {0, 2, 0, 1280}, "down": {2, 1, 1280, 1088}, "the unit": {0, 3, 0, 2368}} {
		t.Run(name, func(t *testing.T) {
			at, size := g.matrices(int(c[0]), int(c[1]))
			assert.Equal(t, [2]int64{c[2], c[3]}, [2]int64{at, size})
		})
	}
}

func TestExpertGeometry_typeOf(t *testing.T) {
	t.Run("gate and up share one", func(t *testing.T) {
		g := expertGeometry{gateUpType: 8, downType: 14}
		assert.Equal(t, []uint32{8, 8, 14}, []uint32{g.typeOf(0), g.typeOf(1), g.typeOf(2)})
	})
}

func TestExpertFormats_smaller(t *testing.T) {
	only := func(typ uint32) weightQuant { return weightQuant{types: []uint32{typ}} }
	t.Run("only matrices that shrink", func(t *testing.T) {
		g, ok := allFormats.smaller(testGeometry(t, 12, 8, 256, 256), only(14))
		assert.True(t, ok)
		assert.Equal(t, [2]uint32{12, 14}, [2]uint32{g.gateUpType, g.downType})
	})
	t.Run("only rows that are whole blocks", func(t *testing.T) {
		g, ok := allFormats.smaller(testGeometry(t, 8, 8, 256, 96), only(12))
		assert.True(t, ok)
		assert.Equal(t, [2]uint32{12, 8}, [2]uint32{g.gateUpType, g.downType})
	})
	t.Run("stays gateless", func(t *testing.T) {
		g, err := allFormats.geometry(expertLayout{hidden: 256, ff: 256, gateless: true}, 8, 8)
		require.NoError(t, err)
		g, ok := allFormats.smaller(g, only(12))
		assert.True(t, ok)
		assert.True(t, g.gateless)
		assert.Equal(t, uint32(128*144), g.MatBytes)
	})
	tier, err := allFormats.geometry(expertLayout{hidden: 512, ff: 512}, expertTierType, expertTierType)
	require.NoError(t, err)
	for name, g := range map[string]expertGeometry{"already small": testGeometry(t, 12, 12, 256, 256), "a dense layer": {}, "tier units": tier} {
		t.Run(name, func(t *testing.T) {
			got, ok := allFormats.smaller(g, only(14))
			assert.False(t, ok)
			assert.Equal(t, g, got)
		})
	}
	t.Run("no kernels", func(t *testing.T) {
		_, ok := metalFormats.smaller(testGeometry(t, 8, 8, 256, 256), only(14))
		assert.False(t, ok)
	})
}

func TestExpertFormats_units(t *testing.T) {
	routed := []bool{false, true, true}
	units := func(t *testing.T, f expertFormats, gateUp, down uint32) ([]expertGeometry, []expertLayout, error) {
		cfg := expertConfig(2, 256, 256)
		source, err := newExpertSource(stackedExperts(t, cfg, gateUp, down), cfg)
		require.NoError(t, err)
		return f.units(source, routed)
	}
	t.Run("as stored", func(t *testing.T) {
		geometry, stored, err := units(t, allFormats, 12, 14)
		require.NoError(t, err)
		assert.Equal(t, expertGeometry{}, geometry[0])
		assert.Equal(t, testGeometry(t, 12, 14, 256, 256), geometry[1])
		assert.Equal(t, uint32(14), stored[2].typeOf(2))
	})
	t.Run("substitutes for formats without kernels", func(t *testing.T) {
		geometry, stored, err := units(t, allFormats, 0, 0)
		require.NoError(t, err)
		assert.Equal(t, testGeometry(t, 1, 1, 256, 256), geometry[1])
		assert.Zero(t, stored[1].typeOf(0))
		geometry, _, err = units(t, metalFormats, 8, 14)
		require.NoError(t, err)
		assert.Equal(t, testGeometry(t, 3, 3, 256, 256), geometry[1])
	})
	t.Run("no kernels at all", func(t *testing.T) {
		_, _, err := units(t, expertFormats{}, 8, 8)
		assert.ErrorContains(t, err, "layer 1")
	})
	t.Run("missing tensors", func(t *testing.T) {
		source, err := newExpertSource(extractorMock(t, formats.ModelConfig{}, nil), expertConfig(2, 32, 32))
		require.NoError(t, err)
		_, _, err = allFormats.units(source, routed)
		assert.ErrorContains(t, err, "missing")
	})
	t.Run("fewer bytes than the format needs", func(t *testing.T) {
		tensors := map[string]formats.TensorInfo{}
		for role, dims := range map[string][]uint64{"gate": {32, 32, 2}, "up": {32, 32, 2}, "down": {32, 32, 2}} {
			name := "blk.0.ffn_" + role + "_exps.weight"
			tensors[name] = formats.TensorInfo{Name: name, Type: 3, Dims: dims, Data: make([]byte, 64), SizeInBytes: 64}
		}
		source, err := newStackSource(extractorMock(t, formats.ModelConfig{}, tensors), 1, 2, false)
		require.NoError(t, err)
		_, _, err = allFormats.units(source, []bool{true})
		assert.ErrorContains(t, err, "32 bytes per expert where Q4_1 takes 640")
	})
}

func TestExpertFormats_fit(t *testing.T) {
	g := testGeometry(t, 1, 1, 256, 256)
	geometry := []expertGeometry{{}, g, g, g}
	const experts = 4
	size := func(gs []expertGeometry) (n int64) {
		for _, g := range gs {
			n += experts * g.unitBytes()
		}
		return n
	}
	types := func(gs []expertGeometry) (out []uint32) {
		for _, g := range gs[1:] {
			out = append(out, g.gateUpType)
		}
		return out
	}
	t.Run("enough memory", func(t *testing.T) {
		assert.Equal(t, geometry, allFormats.fit(geometry, experts, size(geometry)))
	})
	t.Run("the last layers first", func(t *testing.T) {
		assert.Equal(t, []uint32{1, 1, 8}, types(allFormats.fit(geometry, experts, size(geometry)-1)))
	})
	t.Run("the next format when all have the one before", func(t *testing.T) {
		got := allFormats.fit(geometry, experts, 3*experts*testGeometry(t, 8, 8, 256, 256).unitBytes()-1)
		assert.Equal(t, []uint32{8, 8, 14}, types(got))
	})
	t.Run("no memory at all ends at the smallest", func(t *testing.T) {
		assert.Equal(t, []uint32{12, 12, 12}, types(allFormats.fit(geometry, experts, 0)))
	})
	t.Run("rows too short for the K formats end at Q4_1", func(t *testing.T) {
		short := testGeometry(t, 1, 1, 96, 96)
		assert.Equal(t, uint32(3), allFormats.fit([]expertGeometry{short}, experts, 0)[0].downType)
	})
}

func TestExpertFormats_fitInSteps(t *testing.T) {
	g := testGeometry(t, 1, 1, 2048, 1024) // 12 MB, 3 GB per layer
	geometry := slices.Repeat([]expertGeometry{g}, 4)
	t.Run("what fits stays", func(t *testing.T) {
		assert.Equal(t, geometry, allFormats.fitInSteps(geometry, 256, 12<<30))
	})
	t.Run("a little less memory changes nothing", func(t *testing.T) {
		assert.Equal(t, allFormats.fitInSteps(geometry, 256, 9<<30), allFormats.fitInSteps(geometry, 256, 9<<30+400<<20))
	})
	t.Run("less than a step", func(t *testing.T) {
		assert.Equal(t, allFormats.fit(geometry, 256, 1<<20), allFormats.fitInSteps(geometry, 256, 1<<20))
	})
}

func TestExpertFormats_convert(t *testing.T) {
	t.Run("every layer that gets smaller", func(t *testing.T) {
		small := testGeometry(t, 12, 12, 256, 256)
		got := allFormats.convert([]expertGeometry{{}, testGeometry(t, 8, 14, 256, 256), small}, quantOf(t, "q6_k"))
		assert.Equal(t, []expertGeometry{{}, testGeometry(t, 14, 14, 256, 256), small}, got)
	})
}
