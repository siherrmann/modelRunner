package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

// cachedLoad is a load of the experts of expertConfig(8, 32, 32) whose repacked cache lies in dir.
func cachedLoad(t *testing.T, vram int64) expertLoad {
	t.Helper()
	dir := t.TempDir()
	checkpoint := filepath.Join(dir, "model.gguf")
	require.NoError(t, os.WriteFile(checkpoint, []byte("x"), 0o600))
	return expertLoad{Options: ExpertOptions{CacheDir: filepath.Join(dir, "cache"), CacheMinBytes: 1}, Quant: quantOf(t, "native"),
		Memory: expertMemory{vram: vram, host: 1 << 30}, Checkpoint: checkpoint}
}

func TestExpertSlab_expert(t *testing.T) {
	t.Run("in the buffer for VRAM first, then in host memory", func(t *testing.T) {
		b := expertSlab{unit: 2, hot: []byte{0, 0, 1, 1}, host: []byte{2, 2, 3, 3}}
		for e := range 4 {
			assert.Equal(t, expertBytes(2, e), b.expert(e))
		}
	})
}

func TestExpertStore_openCache(t *testing.T) {
	s := splitStore(t)
	s.stage.close()
	s.stage = nil
	layers := []int{1, 2}
	for name, change := range map[string]func(load *expertLoad){
		"no checkpoint file":   func(load *expertLoad) { load.Checkpoint = "" },
		"a small model":        func(load *expertLoad) { load.Options.CacheMinBytes = 0 },
		"a checkpoint is gone": func(load *expertLoad) { load.Checkpoint += "x" },
	} {
		t.Run("none for "+name, func(t *testing.T) {
			load := cachedLoad(t, 0)
			change(&load)
			cache, reader, writer := s.openCache(load, layers)
			assert.Nil(t, cache)
			assert.Nil(t, reader)
			assert.Nil(t, writer)
		})
	}
	t.Run("none with cold experts", func(t *testing.T) {
		cache, _, _ := splitStore(t).openCache(cachedLoad(t, 0), layers)
		assert.Nil(t, cache)
	})
	t.Run("written first, then read", func(t *testing.T) {
		load := cachedLoad(t, 0)
		cache, reader, writer := s.openCache(load, layers)
		require.NotNil(t, writer)
		assert.Nil(t, reader)
		for _, l := range layers {
			writer.writeLayer(l, expertSlab{unit: s.unitBytes, host: make([]byte, s.layerBytes(l))})
		}
		writer.finish(false)
		require.True(t, cache.valid())
		_, reader, writer = s.openCache(load, layers)
		assert.Nil(t, writer)
		require.NotNil(t, reader)
		assert.NoError(t, reader.Close())
	})
}

func TestExpertStore_fill(t *testing.T) {
	cfg := expertConfig(8, 32, 32)
	const layer = 8 * 3 * 32 * 20
	fill := func(t *testing.T, load expertLoad) *expertStore {
		s, err := newExpertStore(cpuDriver(t), stackedExperts(t, cfg, 3, 3), cfg, load)
		require.NoError(t, err)
		t.Cleanup(s.close)
		return s
	}
	for name, vram := range map[string]int64{"host memory": 0, "both": layer, "VRAM": 4 * layer} {
		t.Run("the checkpoint and the cache give the same experts in "+name, func(t *testing.T) {
			load := cachedLoad(t, vram)
			checkExperts(t, fill(t, load))
			files, err := filepath.Glob(filepath.Join(load.Options.CacheDir, "*"))
			require.NoError(t, err)
			require.Len(t, files, 1)
			// A byte changed in the cache shows that the second load reads it.
			f, err := os.OpenFile(files[0], os.O_RDWR, 0)
			require.NoError(t, err)
			_, err = f.WriteAt([]byte{0xAB}, expertCacheHd)
			require.NoError(t, err)
			require.NoError(t, f.Close())
			unit, ok := tableUnit(t, fill(t, load), 1, 0)
			require.True(t, ok)
			assert.Equal(t, byte(0xAB), unit[0])
		})
	}
	t.Run("the caller may drop the page cache", func(t *testing.T) {
		released := 0
		load := cachedLoad(t, 0)
		load.Release = func() { released++ }
		fill(t, load)
		assert.Equal(t, 1, released)
	})
	t.Run("a failure leaves no cache file", func(t *testing.T) {
		s := splitStore(t)
		s.stage.close()
		s.stage = nil
		s.source = failingBatch{s.source}
		load := cachedLoad(t, 0)
		assert.ErrorContains(t, s.fill(load), "boom")
		files, _ := filepath.Glob(filepath.Join(load.Options.CacheDir, "*"))
		assert.Empty(t, files)
	})
}

func TestExpertStore_fillLayer(t *testing.T) {
	t.Run("only the experts that have a place, converted to the layer's formats", func(t *testing.T) {
		cfg := expertConfig(4, 256, 256)
		source, err := newExpertSource(stackedExperts(t, cfg, 8, 14), cfg)
		require.NoError(t, err)
		geometry, stored, err := allFormats.units(source, cfg.LayerIsMoE)
		require.NoError(t, err)
		s := &expertStore{experts: 4, source: source, stored: stored, geometry: allFormats.convert(geometry, quantOf(t, "q4_k"))}
		unit := s.geometry[1].unitBytes()
		slab := expertSlab{unit: unit, hot: make([]byte, unit), host: make([]byte, 2*unit)}
		require.NoError(t, s.fillLayer(1, slab, new([]byte)))
		for e := range 3 {
			assert.Equal(t, wantUnit(t, s, source, 1, e), slab.expert(e))
		}
	})
	t.Run("a checkpoint that fails", func(t *testing.T) {
		s := splitStore(t)
		s.source = failingBatch{s.source}
		assert.ErrorContains(t, s.fillLayer(1, expertSlab{unit: s.unitBytes, host: make([]byte, s.unitBytes)}, new([]byte)), "boom")
	})
}

// BenchmarkExpertStore_fillLayer puts the units of a layer of 16 experts of 1.9 MB together, as they are stored and converted.
func BenchmarkExpertStore_fillLayer(b *testing.B) {
	cfg := expertConfig(16, 1024, 1024)
	for _, c := range []struct {
		name    string
		convert bool
	}{{"stored", false}, {"q8_0 to q4_1", true}} {
		b.Run(c.name, func(b *testing.B) {
			source, err := newExpertSource(benchExperts{cfg}, cfg)
			require.NoError(b, err)
			geometry, stored, err := allFormats.units(source, cfg.LayerIsMoE)
			require.NoError(b, err)
			if c.convert {
				geometry = allFormats.convert(geometry, quantOf(b, "q4_1"))
			}
			s := &expertStore{experts: 16, source: source, stored: stored, geometry: geometry}
			slab := expertSlab{unit: geometry[1].unitBytes(), host: make([]byte, s.layerBytes(1))}
			var bounce []byte
			b.SetBytes(s.layerBytes(1))
			b.ReportAllocs()
			for b.Loop() {
				require.NoError(b, s.fillLayer(1, slab, &bounce))
			}
		})
	}
}

// BenchmarkExpertStore_fill loads all layers, with the driver's copies to VRAM.
func BenchmarkExpertStore_fill(b *testing.B) {
	cfg := expertConfig(16, 1024, 1024)
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(b, err)
	defer g.Close()
	load := expertLoad{Quant: quantOf(b, "native"), Memory: expertMemory{vram: 64 << 20, host: 1 << 30}}
	s, err := newExpertStore(g.Driver, benchExperts{cfg}, cfg, load)
	require.NoError(b, err)
	defer s.close()
	s.source, err = newExpertSource(benchExperts{cfg}, cfg)
	require.NoError(b, err)
	b.SetBytes(2 * s.layerBytes(1))
	b.ReportAllocs()
	for b.Loop() {
		require.NoError(b, s.fill(load))
	}
}
