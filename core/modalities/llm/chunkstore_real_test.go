package llm

// chunkstore_real_test.go: byte-exactness of the chunk store on a real model. After a
// full prefill, a cold run that persists, and a new runner that loads from the store,
// the KV bytes of every position the store supplied must equal the bytes the full
// prefill wrote (ring layers: the window the resume position attends to).
// CODER_E2E=1 and the Gemma-4 checkpoint required.

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

func chunkTestDoc(sections int) string {
	var b strings.Builder
	for i := 1; i <= sections; i++ {
		fmt.Fprintf(&b, "Section %d: The harbour town of Wexmoor number %d keeps a ledger of ships that arrive on tide %d; the keeper notes cargo of salt, timber and copper wire, and a clerk named Orsolya counts %d barrels before the evening bell.\n", i, i, i*7, i*13)
	}
	return b.String()
}

func dumpRegion0(t *testing.T, mr *ModelRunner, g *chunkstore.Geometry) *chunkstore.RegionBuffer {
	t.Helper()
	n := mr.prefixKV.regionBytes
	require.Greater(t, n, int64(0))
	buf := make([]byte, n)
	require.NoError(t, mr.Gpuer.Driver.SynchronizeDevice())
	require.NoError(t, mr.Gpuer.Driver.MemcpyD2H(buf, mr.kvPool.buf.Offset(0, n)))
	return &chunkstore.RegionBuffer{G: g, Data: buf}
}

// diffRegions counts the (layer, plane, head, position) vectors that differ over
// [0,n) (ring layers: [n-window, n)) and returns the first few.
func diffRegions(a, b *chunkstore.RegionBuffer, n int) (bad int, first []string) {
	g := a.G
	for l, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		lo := 0
		if lg.Ring {
			lo = n - lg.Window
		}
		vb := g.VecBytes(l)
		x, y := make([]byte, (n-lo)*vb), make([]byte, (n-lo)*vb)
		for pl := chunkstore.Plane(0); pl < 2; pl++ {
			for h := 0; h < lg.Heads; h++ {
				_ = a.ReadKV(l, pl, h, lo, n, x)
				_ = b.ReadKV(l, pl, h, lo, n, y)
				for p := 0; p < n-lo; p++ {
					if string(x[p*vb:(p+1)*vb]) != string(y[p*vb:(p+1)*vb]) {
						bad++
						if len(first) < 6 {
							first = append(first, fmt.Sprintf("layer %d ring=%v plane %d head %d pos %d", l, lg.Ring, pl, h, lo+p))
						}
					}
				}
			}
		}
	}
	return bad, first
}

func TestChunkStoreRealKVExactness(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	path := "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("Gemma-4 E4B checkpoint missing")
	}
	dir := t.TempDir()
	mk := func(storeDir string) *ModelRunner {
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
			KVBudgetBytes: 2560 << 20, ContextLength: 8192, KVCacheSeqs: 1, ChunkStoreDir: storeDir})
		require.NoError(t, err)
		return mr
	}
	gen := func(mr *ModelRunner, p []int32) {
		_, err := mr.GenerateBatched(context.Background(), [][]int32{p}, text.SamplingConfig{Temperature: 0, TopP: 1}, 1, nil, nil, nil)
		require.NoError(t, err)
	}
	p1 := mk(dir)
	tmpl := templates.DetectTemplate(p1.Extractor.GetModelConfig().Architecture, p1.Tokenizer)
	ids, err := p1.Tokenizer.Encode(tmpl.Format(chunkTestDoc(90)+"\nQuestion: How many sections mention a clerk? Answer briefly."), true, true)
	require.NoError(t, err)
	prompt := make([]int32, len(ids))
	for i, v := range ids {
		prompt[i] = int32(v)
	}
	gen(p1, prompt)
	require.NoError(t, p1.ChunkStore().Flush())
	var g *chunkstore.Geometry
	for _, v := range p1.chunk.geoms {
		g = v
	}
	r1 := dumpRegion0(t, p1, g)
	require.NoError(t, p1.Close())
	n := (len(prompt) - 1) / chunkstore.ChunkTokens * chunkstore.ChunkTokens

	base := mk("")
	gen(base, prompt)
	r0 := dumpRegion0(t, base, g)
	require.NoError(t, base.Close())
	bad, first := diffRegions(r0, r1, n)
	t.Logf("full prefill vs cold run with streaming persist: %d differing vectors over [0,%d) %v", bad, n, first)
	require.Zero(t, bad, "persisting while the prefill runs must not change it")

	p2 := mk(dir)
	defer p2.Close()
	gen(p2, prompt)
	require.Equal(t, n, p2.LastChunkReuse().TokensLoaded)
	r2 := dumpRegion0(t, p2, g)
	bad, first = diffRegions(r1, r2, n)
	t.Logf("cold run vs store-loaded run: %d differing vectors %v", bad, first)
	require.Zero(t, bad, "stored KV must be byte-identical to what the prefill wrote")
}
