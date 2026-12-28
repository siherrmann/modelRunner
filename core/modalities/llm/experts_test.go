package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gmocks "github.com/siherrmann/gpuer/backend/mocks"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// memoryDriver is a driver that reports free bytes of device memory.
func memoryDriver(t *testing.T, free int64) backend.GPUDriver {
	t.Helper()
	info := gmocks.NewMockMemoryInfoer(t)
	info.EXPECT().FreeMemory().Return(free, free).Maybe()
	return struct {
		backend.GPUDriver
		backend.MemoryInfoer
	}{gmocks.NewMockGPUDriver(t), info}
}

// allPlaces is room for all experts of the small test models in host memory.
var allPlaces = expertMemory{host: 1 << 30}

func TestNewExpertStore(t *testing.T) {
	cfg := expertConfig(4, 256, 256)
	fails := func(t *testing.T, change func(cfg *formats.ModelConfig, load *expertLoad)) error {
		cfg, load := cfg, expertLoad{Memory: allPlaces}
		change(&cfg, &load)
		s, err := newExpertStore(cpuDriver(t), stackedExperts(t, expertConfig(4, 256, 256), 8, 8), cfg, load)
		require.Nil(t, s)
		return err
	}
	t.Run("no routed layer", func(t *testing.T) {
		assert.ErrorContains(t, fails(t, func(cfg *formats.ModelConfig, _ *expertLoad) { cfg.LayerIsMoE = nil }), "no routed layer")
	})
	t.Run("no memory", func(t *testing.T) {
		assert.ErrorContains(t, fails(t, func(_ *formats.ModelConfig, load *expertLoad) { load.Memory = expertMemory{} }), "do not fit")
	})
	t.Run("a checkpoint of another shape", func(t *testing.T) {
		assert.Error(t, fails(t, func(cfg *formats.ModelConfig, _ *expertLoad) { cfg.RoutedExperts = 5 }))
	})
	t.Run("more experts than the kernels take", func(t *testing.T) {
		assert.ErrorContains(t, fails(t, func(cfg *formats.ModelConfig, _ *expertLoad) { cfg.RoutedExperts = 1 << 20 }), "the kernels of")
	})
	t.Run("the layers a token passes, a looped one several times", func(t *testing.T) {
		cfg := expertConfig(8, 32, 32)
		cfg.Inkling = &formats.InklingConfig{Loop: true, LoopStart: 1, LoopEnd: 2, LoopPass: 3}
		s := testExpertStore(t, cpuDriver(t), stackedExperts(t, cfg, 3, 3), cfg, allPlaces, ExpertOptions{}, weightQuant{})
		assert.Equal(t, 4, s.visits)
	})
}

func TestExpertStore_load(t *testing.T) {
	t.Run("the experts of the checkpoint, and it is closed", func(t *testing.T) {
		cfg := expertConfig(8, 32, 32)
		s := testExpertStore(t, cpuDriver(t), stackedExperts(t, cfg, 3, 3), cfg, allPlaces, ExpertOptions{}, weightQuant{})
		assert.Nil(t, s.source)
		assert.Nil(t, s.stage)
		checkExperts(t, s)
	})
	t.Run("with cold experts it stays open", func(t *testing.T) {
		s := splitStore(t)
		assert.NotNil(t, s.source)
		checkExperts(t, s)
	})
	t.Run("converted on request", func(t *testing.T) {
		cfg := expertConfig(4, 256, 256)
		s := testExpertStore(t, cpuDriver(t), stackedExperts(t, cfg, 8, 8), cfg, allPlaces, ExpertOptions{}, quantOf(t, "q4_k"))
		assert.Equal(t, [2]uint32{12, 12}, [2]uint32{s.geometry[1].gateUpType, s.geometry[2].downType})
	})
	t.Run("converted when a device with its own memory has too little", func(t *testing.T) {
		cfg := expertConfig(4, 256, 256)
		stored := 2 * 4 * testGeometry(t, 8, 8, 256, 256).unitBytes()
		little := expertMemory{vram: stored / 2, host: stored / 2}
		s := testExpertStore(t, cpuDriver(t), stackedExperts(t, cfg, 8, 8), cfg, little, ExpertOptions{}, weightQuant{})
		assert.Equal(t, uint32(12), s.geometry[2].downType)
		s = testExpertStore(t, cpuDriver(t), stackedExperts(t, cfg, 8, 8), cfg, little, ExpertOptions{}, quantOf(t, "native"))
		assert.Equal(t, uint32(8), s.geometry[2].downType)
	})
	t.Run("tier units", func(t *testing.T) {
		cfg := expertConfig(4, 512, 512)
		s := testExpertStore(t, cpuDriver(t), tierCheckpoint{}, cfg, allPlaces, ExpertOptions{}, weightQuant{})
		assert.True(t, s.tiered())
		for e := range 4 {
			got, ok := tableUnit(t, s, 2, e)
			require.True(t, ok)
			assert.Equal(t, wantUnit(t, s, &tierSource{units: tierCheckpoint{}, experts: 4, hidden: 512, ff: 512}, 2, e), got)
		}
	})
	t.Run("a device that has to know what the table names", func(t *testing.T) {
		residency := gmocks.NewMockAddressableResidency(t)
		var declared []backend.DevicePtr
		residency.EXPECT().AddResidentBuffers(mock.Anything).Run(func(p []backend.DevicePtr) { declared = p }).Once()
		cfg := expertConfig(8, 32, 32)
		s, err := newExpertStore(struct {
			backend.GPUDriver
			backend.AddressableResidency
		}{cpuDriver(t), residency}, stackedExperts(t, cfg, 3, 3), cfg, expertLoad{Memory: allPlaces})
		require.NoError(t, err)
		assert.Len(t, declared, 2)
		residency.EXPECT().RemoveResidentBuffers(declared).Once()
		s.close()
	})
}

func TestExpertStore_newTable(t *testing.T) {
	t.Run("an address per expert that has a place, and no uses", func(t *testing.T) {
		s := splitStore(t)
		for e := range 8 {
			_, ok := tableUnit(t, s, 0, e)
			assert.False(t, ok, "a dense layer")
			_, ok = tableUnit(t, s, 1, e)
			assert.Equal(t, e < 6, ok)
		}
		uses := make([]uint32, 24)
		require.NoError(t, s.driver.MemcpyD2H(sliceAsBytes(uses), s.usage))
		assert.Equal(t, make([]uint32, 24), uses)
	})
}

func TestExpertStore_layerBytes(t *testing.T) {
	t.Run("of routed and dense layers", func(t *testing.T) {
		s := &expertStore{experts: 4, geometry: []expertGeometry{{}, testGeometry(t, 3, 3, 32, 32)}}
		assert.Equal(t, [2]int64{0, 4 * 1920}, [2]int64{s.layerBytes(0), s.layerBytes(1)})
	})
}

func TestExpertStore_meanUnitBytes(t *testing.T) {
	t.Run("over the routed layers", func(t *testing.T) {
		s := &expertStore{isMoE: []bool{false, true, true}, geometry: []expertGeometry{{}, testGeometry(t, 3, 3, 32, 32), testGeometry(t, 8, 8, 32, 32)}}
		assert.Equal(t, int64((1920+3264)/2), s.meanUnitBytes())
	})
}

func TestExpertStore_formats(t *testing.T) {
	t.Run("per layer", func(t *testing.T) {
		assert.Nil(t, (*expertStore)(nil).formats())
		s := &expertStore{geometry: []expertGeometry{{}, testGeometry(t, 3, 8, 32, 32)}}
		assert.Equal(t, []blocks.ExpertFormat{{}, {MatBytes: 640, GateUp: gprogram.QUANT_Q_4_1, Down: gprogram.QUANT_Q_8_0}}, s.formats())
	})
}

func TestExpertStore_tiered(t *testing.T) {
	t.Run("only for tier units", func(t *testing.T) {
		assert.False(t, (*expertStore)(nil).tiered())
		assert.False(t, (&expertStore{geometry: []expertGeometry{{}, testGeometry(t, 3, 3, 32, 32)}}).tiered())
		assert.True(t, (&expertStore{geometry: []expertGeometry{{}, testGeometry(t, expertTierType, expertTierType, 512, 512)}}).tiered())
	})
}

func TestExpertStore_buffers(t *testing.T) {
	t.Run("both places of every layer, and the stage", func(t *testing.T) {
		s := splitStore(t)
		assert.Len(t, s.buffers(), 5)
		assert.Contains(t, s.buffers(), s.stage.host.device)
	})
}

func TestSplitBytes(t *testing.T) {
	t.Run("two units per layer", func(t *testing.T) {
		assert.Equal(t, int64(2*1920), splitBytes([]expertGeometry{{}, testGeometry(t, 3, 3, 32, 32)}))
	})
}

func TestSplitExperts(t *testing.T) {
	const experts, unit, place = 8, 1920, 2 * 1920
	g := testGeometry(t, 3, 3, 32, 32)
	geometry := []expertGeometry{{}, g, g}
	for _, c := range []struct {
		name       string
		vram, host int64
		want       expertSplit
	}{
		{"all in VRAM", 100 * place, 0, expertSplit{8, 0, 0}},
		{"all in host memory", 0, 8 * place, expertSplit{0, 8, 0}},
		{"both, with a free place", 3*place + unit, 6 * place, expertSplit{3, 5, 0}},
		{"no room for the free place", 3 * place, 5*place + unit, expertSplit{3, 4, 1}},
		{"host memory and file", 0, 6 * place, expertSplit{0, 4, 4}},
		{"only the stage", 0, 8 * unit, expertSplit{0, 0, 8}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := splitExperts(geometry, experts, expertMemory{c.vram, c.host})
			require.NoError(t, err)
			assert.Equal(t, c.want, got)
		})
	}
	t.Run("not even the stage", func(t *testing.T) {
		_, err := splitExperts(geometry, experts, expertMemory{host: 8*unit - 1})
		assert.ErrorContains(t, err, "do not fit")
	})
	t.Run("never more than there is", func(t *testing.T) {
		for vram := int64(0); vram < 10*place; vram += unit / 2 {
			for host := int64(0); host < 10*place; host += unit / 2 {
				s, err := splitExperts(geometry, experts, expertMemory{vram, host})
				if err != nil {
					continue
				}
				require.Equal(t, experts, s.hot+s.warm+s.cold)
				require.LessOrEqual(t, int64(s.hot)*place, vram)
				require.LessOrEqual(t, int64(hostPlaces(s.hot, s.warm))*place+int64(s.cold)*unit, host)
			}
		}
	})
}

func TestExpertStore_swap(t *testing.T) {
	t.Run("the table follows", func(t *testing.T) {
		s := splitStore(t)
		require.NoError(t, s.swap(1, 0, 4))
		require.NoError(t, s.uploadTable())
		assert.Equal(t, []int{1, 2, 4}, expertsInVRAM(s, 1))
		checkExperts(t, s)
	})
}

func TestExpertStore_uploadTable(t *testing.T) {
	t.Run("the device has what the host has", func(t *testing.T) {
		s := splitStore(t)
		s.tableShadow[3] = 42
		require.NoError(t, s.uploadTable())
		got := make([]uint64, len(s.tableShadow))
		require.NoError(t, s.driver.MemcpyD2H(sliceAsBytes(got), s.table))
		assert.Equal(t, s.tableShadow, got)
	})
}

func TestExpertStore_printFormats(t *testing.T) {
	t.Run("stored and kept", func(t *testing.T) {
		g := testGeometry(t, 12, 8, 256, 256)
		stored := expertLayout{parts: []expertPart{{0, 2, 8, 1}, {2, 1, 8, 1}}}
		s := &expertStore{isMoE: []bool{false, true, true}, geometry: []expertGeometry{{}, g, g}, stored: []expertLayout{{}, stored, stored}}
		assert.Equal(t, "[moe] expert weights: down Q8_0 (2 layers), gate/up Q8_0 -> Q4_K (2 layers)\n", captureStderr(t, s.printFormats))
	})
}

func TestCountTrue(t *testing.T) {
	t.Run("some and none", func(t *testing.T) {
		assert.Equal(t, 2, countTrue([]bool{true, false, true}))
		assert.Zero(t, countTrue(nil))
	})
}

func TestExpertStore_close(t *testing.T) {
	t.Run("twice, and without a store", func(t *testing.T) {
		s := splitStore(t)
		s.close()
		s.close()
		(*expertStore)(nil).close()
		assert.Nil(t, s.table)
	})
}

func TestExpertBudget(t *testing.T) {
	const gb = int64(1 << 30)
	for _, c := range []struct {
		name                         string
		free                         int64 // -1 = the device has no memory of its own
		options                      ExpertOptions
		limitMB                      int
		resident, reserved, pinnable int64
		want                         expertMemory
	}{
		{"what is free, less the rest of the model and the workspace", 20 * gb, ExpertOptions{}, 0, 3 * gb, 2 * gb, 30 * gb, expertMemory{18*gb - expertWorkspaceBytes, 30 * gb}},
		{"a limit for the whole model", 20 * gb, ExpertOptions{}, 10 << 10, 3 * gb, 2 * gb, 30 * gb, expertMemory{5*gb - expertWorkspaceBytes, 30 * gb}},
		{"a limit above what is free", 8 * gb, ExpertOptions{}, 100 << 10, 0, 0, gb, expertMemory{8*gb - expertWorkspaceBytes, gb}},
		{"nothing free", gb, ExpertOptions{}, 0, 0, 0, -gb, expertMemory{}},
		{"given", 20 * gb, ExpertOptions{VRAMBytes: gb, HostBytes: 2 * gb}, 0, 0, 0, 30 * gb, expertMemory{gb, 2 * gb}},
		{"none wanted", 20 * gb, ExpertOptions{VRAMBytes: -1, HostBytes: -1}, 0, 0, 0, 30 * gb, expertMemory{}},
		{"a device without memory of its own", -1, ExpertOptions{}, 0, 0, 0, 1<<63 - 1, expertMemory{0, 1 << 61}},
	} {
		t.Run(c.name, func(t *testing.T) {
			d := memoryDriver(t, c.free)
			if c.free < 0 {
				d = gmocks.NewMockGPUDriver(t)
			}
			assert.Equal(t, c.want, expertBudget(d, c.options, c.limitMB, c.resident, c.reserved, c.pinnable))
		})
	}
}

func TestModelRunner_routedTile(t *testing.T) {
	for _, c := range []struct {
		name string
		cfg  formats.ModelConfig
		free int64
		pool int
		want [2]int
	}{
		{"large with enough memory", formats.ModelConfig{}, routedTileBytes + 1, 0, [2]int{2048, 1536}},
		{"small without", formats.ModelConfig{}, routedTileBytes, 0, [2]int{512, 384}},
		{"the activations of an earlier tile are free again", formats.ModelConfig{}, routedTileBytes, 1, [2]int{2048, 1536}},
		{"always small for Inkling", formats.ModelConfig{Inkling: &formats.InklingConfig{}}, 1 << 40, 0, [2]int{512, 384}},
		{"always small for Qwen 4", formats.ModelConfig{Qwen4: &formats.Qwen4Config{}}, 1 << 40, 0, [2]int{512, 384}},
	} {
		t.Run(c.name, func(t *testing.T) {
			mr := &ModelRunner{Gpuer: &gpuer.Gpuer{Driver: memoryDriver(t, c.free)}, Extractor: extractorMock(t, c.cfg, nil)}
			mr.actPoolSize = c.pool
			rows, fixed := mr.routedTile()
			assert.Equal(t, c.want, [2]int{rows, fixed})
		})
	}
}
