package llm

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// gemmaLikeSpec is a Gemma-4-shaped spec: every sixth layer global with a 512-wide
// head, the others sliding-window with a ring; the pool is budgeted with 512 for all.
func gemmaLikeSpec(layers, slots int) kvlayout.Spec {
	return kvlayout.Spec{
		Slots: slots, NumLayers: layers, Batch: 1, NumKVHeads: 2, HeadDim: 512,
		WindowFor: func(j int) int {
			if j%6 == 5 {
				return 0
			}
			return 512
		},
	}
}

// The geometry the chunk store uses must follow what the kernels address (the
// per-layer shape of the layer layout), not what the pool was budgeted with: for
// Gemma-4 sliding layers the two differ, and getting it wrong stores the wrong
// bytes (found on a real checkpoint: the decode step then appeared to rewrite the
// positions the store had captured).
func TestChunkGeometryFollowsLayerLayout(t *testing.T) {
	mr := &ModelRunner{}
	for j := 0; j < 12; j++ {
		hd := 256
		if j%6 == 5 {
			hd = 512
		}
		mr.layouts = append(mr.layouts, gkvcache.TransformerWeightsLayout{HeadDim: hd, NumKVHeads: 2, RefKVLayer: j})
	}
	mr.layouts[10].RefKVLayer = 3 // a layer that reads another layer KV stores none of its own
	mr.chunk.geoms = map[chunkGeomKey]*chunkstore.Geometry{}
	spec := gemmaLikeSpec(12, 8192)
	g := mr.chunkGeometry(spec, 8192, "q8_0", 0)
	require.NoError(t, g.Validate())
	require.False(t, g.Layers[10].Has)
	require.True(t, g.Layers[0].Ring)
	require.Equal(t, 256, g.Layers[0].HeadDim, "sliding layers address 256-wide heads")
	require.Equal(t, 512, g.Layers[5].HeadDim)
	require.False(t, g.Layers[5].Ring)
	require.Equal(t, 8192, g.Layers[5].Stride)
	l := kvlayout.Build(spec)
	require.Equal(t, l.SlotsOf[0], g.Layers[0].Stride)
	// byte position of (layer 0, V plane, head 1, slot 7): what the kernel computes
	want := int64((l.VOffset(0)+uint64(1*l.SlotsOf[0]+7)*256)/32) * 36
	runs := g.Runs(0, chunkstore.PlaneV, 1, 7, 8)
	require.Len(t, runs, 1)
	require.Equal(t, want, runs[0].Off)
	require.Equal(t, 8*36, g.VecBytes(0))
}

// devKV against the CPU driver: capture a region through the chunk store and
// install it into another one; the bytes must match for every layer the store holds.
func TestDevKVStoreRoundTrip(t *testing.T) {
	g0, err := gpuer.New(gpuer.PLATFORM_CPU)
	if err != nil {
		t.Skipf("no CPU driver: %v", err)
	}
	defer g0.Close()
	drv := g0.Driver
	mr := &ModelRunner{}
	for j := 0; j < 12; j++ {
		hd := 256
		if j%6 == 5 {
			hd = 512
		}
		mr.layouts = append(mr.layouts, gkvcache.TransformerWeightsLayout{HeadDim: hd, NumKVHeads: 2, RefKVLayer: j})
	}
	mr.chunk.geoms = map[chunkGeomKey]*chunkstore.Geometry{}
	spec := gemmaLikeSpec(12, 4096)
	l := kvlayout.Build(spec)
	regionBytes := int64(l.PerSeqFloats/32) * 36
	g := mr.chunkGeometry(spec, 4096, "q8_0", regionBytes)

	pool, err := drv.Alloc(2 * regionBytes)
	require.NoError(t, err)
	defer drv.Free(pool)
	rng := rand.New(rand.NewSource(1))
	data := make([]byte, 2*regionBytes)
	rng.Read(data)
	require.NoError(t, drv.MemcpyH2D(pool, data))

	st, err := chunkstore.Open(chunkstore.Config{Dir: t.TempDir()})
	require.NoError(t, err)
	defer st.Close()
	m := chunkstore.ModelID{FP: chunkstore.NewFingerprint("t").Sum(), Geom: g, Cost: chunkCost(formats.ModelConfig{EmbeddingDim: 256, BlockCount: 12, HeadCount: 4, HeadDim: 256, IntermediateDim: 512})}
	toks := make([]int32, 2400)
	for i := range toks {
		toks[i] = int32(rng.Intn(1000))
	}
	// region 0 holds a 2300-token prefill (ring layers: last 1536 positions)
	src := &devKV{drv: drv, pool: pool, region: 0, g: g}
	require.NoError(t, st.Put(m, toks, src, chunkstore.Span{Start: 0, End: 2048}, chunkstore.KindPrefix, chunkstore.PutOpts{Written: 2300, Sync: true}))
	pm := st.LookupPrefix(m, toks, 2299)
	require.Equal(t, 2048, pm.Tokens)
	dst := &devKV{drv: drv, pool: pool, region: regionBytes, g: g}
	h, err := st.Load(context.Background(), m, pm.Hits, dst, 0, chunkstore.LoadOpts{ResumeAt: 2048})
	require.NoError(t, err)
	require.NoError(t, h.Wait())

	out := make([]byte, 2*regionBytes)
	require.NoError(t, drv.MemcpyD2H(out, pool))
	a := &chunkstore.RegionBuffer{G: g, Data: out[:regionBytes]}
	b := &chunkstore.RegionBuffer{G: g, Data: out[regionBytes:]}
	for j, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		lo := 0
		if lg.Ring {
			lo = 2048 - lg.Window
		}
		vb := g.VecBytes(j)
		x, y := make([]byte, (2048-lo)*vb), make([]byte, (2048-lo)*vb)
		for pl := chunkstore.Plane(0); pl < 2; pl++ {
			for hd := 0; hd < lg.Heads; hd++ {
				require.NoError(t, a.ReadKV(j, pl, hd, lo, 2048, x))
				require.NoError(t, b.ReadKV(j, pl, hd, lo, 2048, y))
				require.Equal(t, x, y, "layer %d plane %d head %d", j, pl, hd)
			}
		}
	}
}

// The fingerprint changes with anything that makes stored KV invalid and with
// nothing else.
func TestChunkFingerprintSensitivity(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.gguf")
	require.NoError(t, os.WriteFile(path, make([]byte, 5<<20), 0o644))
	mr := &ModelRunner{quantization: "q4_k"}
	mr.chunk.modelPath = path
	cfg := formats.ModelConfig{Architecture: "gemma4", BlockCount: 42, EmbeddingDim: 2560, HeadCount: 8, KVHeadCount: 2, HeadDim: 256, RopeTheta: 1e6, SlidingWindow: 512}
	base := mr.chunkFingerprint("q8_0", cfg)
	require.Equal(t, base, mr.chunkFingerprint("q8_0", cfg), "stable")
	require.NotEqual(t, base, mr.chunkFingerprint("q4_1", cfg), "KV format")
	c2 := cfg
	c2.RopeTheta = 1e4
	require.NotEqual(t, base, mr.chunkFingerprint("q8_0", c2), "RoPE config")
	c3 := cfg
	c3.SlidingWindow = 1024
	require.NotEqual(t, base, mr.chunkFingerprint("q8_0", c3), "window")
	mr2 := &ModelRunner{quantization: "q8_0"}
	mr2.chunk.modelPath = path
	require.NotEqual(t, base, mr2.chunkFingerprint("q8_0", cfg), "weight quantization")
	// touching the file (mtime) keeps it; changing its bytes does not
	require.NoError(t, os.Chtimes(path, cfg2time(), cfg2time()))
	mr3 := &ModelRunner{quantization: "q4_k"}
	mr3.chunk.modelPath = path
	require.Equal(t, base, mr3.chunkFingerprint("q8_0", cfg), "mtime is not part of the identity")
	b := make([]byte, 5<<20)
	b[len(b)/2] = 1
	require.NoError(t, os.WriteFile(path, b, 0o644))
	mr4 := &ModelRunner{quantization: "q4_k"}
	mr4.chunk.modelPath = path
	require.NotEqual(t, base, mr4.chunkFingerprint("q8_0", cfg), "different weights")
}

func cfg2time() (t time.Time) { return time.Unix(1700000000, 0) }
func TestDevKVStagedRoundTrip(t *testing.T) {
	g0, err := gpuer.New(gpuer.PLATFORM_CPU)
	if err != nil {
		t.Skipf("no CPU driver: %v", err)
	}
	defer g0.Close()
	drv := g0.Driver
	mr := &ModelRunner{Gpuer: g0}
	for j := 0; j < 12; j++ {
		hd := 256
		if j%6 == 5 {
			hd = 512
		}
		mr.layouts = append(mr.layouts, gkvcache.TransformerWeightsLayout{HeadDim: hd, NumKVHeads: 2, RefKVLayer: j})
	}
	mr.chunk.geoms = map[chunkGeomKey]*chunkstore.Geometry{}
	spec := gemmaLikeSpec(12, 4096)
	l := kvlayout.Build(spec)
	regionBytes := int64(l.PerSeqFloats/32) * 36
	g := mr.chunkGeometry(spec, 4096, "q8_0", regionBytes)

	pool, err := drv.Alloc(2 * regionBytes)
	require.NoError(t, err)
	defer drv.Free(pool)
	rng := rand.New(rand.NewSource(1))
	data := make([]byte, 2*regionBytes)
	rng.Read(data)
	require.NoError(t, drv.MemcpyH2D(pool, data))

	st, err := chunkstore.Open(chunkstore.Config{Dir: t.TempDir()})
	require.NoError(t, err)
	defer st.Close()
	m := chunkstore.ModelID{FP: chunkstore.NewFingerprint("t").Sum(), Geom: g, Cost: chunkCost(formats.ModelConfig{EmbeddingDim: 256, BlockCount: 12, HeadCount: 4, HeadDim: 256, IntermediateDim: 512})}
	toks := make([]int32, 2400)
	for i := range toks {
		toks[i] = int32(rng.Intn(1000))
	}
	// region 0 holds a 2300-token prefill (ring layers: last 1536 positions)
	st1 := mr.acquireStage()
	require.NotNil(t, st1)
	defer st1.release()
	src := &devKV{drv: drv, pool: pool, region: 0, g: g, stage: st1}
	require.NoError(t, st.Put(m, toks, src, chunkstore.Span{Start: 0, End: 2048}, chunkstore.KindPrefix, chunkstore.PutOpts{Written: 2300, Sync: true}))
	pm := st.LookupPrefix(m, toks, 2299)
	require.Equal(t, 2048, pm.Tokens)
	dst := &devKV{drv: drv, pool: pool, region: regionBytes, g: g, stage: st1}
	h, err := st.Load(context.Background(), m, pm.Hits, dst, 0, chunkstore.LoadOpts{ResumeAt: 2048})
	require.NoError(t, err)
	require.NoError(t, h.Wait())

	out := make([]byte, 2*regionBytes)
	require.NoError(t, drv.MemcpyD2H(out, pool))
	a := &chunkstore.RegionBuffer{G: g, Data: out[:regionBytes]}
	b := &chunkstore.RegionBuffer{G: g, Data: out[regionBytes:]}
	for j, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		lo := 0
		if lg.Ring {
			lo = 2048 - lg.Window
		}
		vb := g.VecBytes(j)
		x, y := make([]byte, (2048-lo)*vb), make([]byte, (2048-lo)*vb)
		for pl := chunkstore.Plane(0); pl < 2; pl++ {
			for hd := 0; hd < lg.Heads; hd++ {
				require.NoError(t, a.ReadKV(j, pl, hd, lo, 2048, x))
				require.NoError(t, b.ReadKV(j, pl, hd, lo, 2048, y))
				require.Equal(t, x, y, "layer %d plane %d head %d", j, pl, hd)
			}
		}
	}
}
