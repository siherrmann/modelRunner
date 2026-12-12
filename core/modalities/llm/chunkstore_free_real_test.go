package llm

// chunkstore_free_real_test.go: free chunks on a real model. A document computed
// standalone at position 0 is reused inside a longer prompt at another position:
// loaded, K rotated on the GPU, its leading tokens recomputed (seam repair). The test
// measures what that costs in KV accuracy against a full prefill, layer by layer, and
// that the model still answers from the document. CODER_E2E=1 and the Gemma-4 checkpoint.

import (
	"context"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/gpuer/core/quant"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

// relDev is the mean relative L2 deviation between the vectors of two regions over
// positions [lo,hi) of one layer and plane (all heads).
func relDev(a, b *chunkstore.RegionBuffer, l int, pl chunkstore.Plane, lo, hi int) float64 {
	g := a.G
	lg := g.Layers[l]
	vb := g.VecBytes(l)
	x, y := make([]byte, (hi-lo)*vb), make([]byte, (hi-lo)*vb)
	fa, fb := make([]float32, lg.HeadDim), make([]float32, lg.HeadDim)
	var sum float64
	n := 0
	for h := 0; h < lg.Heads; h++ {
		_ = a.ReadKV(l, pl, h, lo, hi, x)
		_ = b.ReadKV(l, pl, h, lo, hi, y)
		for p := 0; p < hi-lo; p++ {
			if g.Quant == chunkstore.QuantQ8_0 {
				quant.DecodeQ8_0(fa, x[p*vb:(p+1)*vb])
				quant.DecodeQ8_0(fb, y[p*vb:(p+1)*vb])
			}
			var num, den float64
			for i := range fa {
				d := float64(fa[i] - fb[i])
				num += d * d
				den += float64(fa[i]) * float64(fa[i])
			}
			if den > 0 {
				sum += math.Sqrt(num / den)
				n++
			}
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

func TestChunkStoreRealFreeChunk(t *testing.T) {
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
	ref := mk("")
	tmpl := templates.DetectTemplate(ref.Extractor.GetModelConfig().Architecture, ref.Tokenizer)
	enc := func(s string, special bool) []int32 {
		ids, err := ref.Tokenizer.Encode(s, special, special)
		require.NoError(t, err)
		out := make([]int32, len(ids))
		for i, v := range ids {
			out[i] = int32(v)
		}
		return out
	}
	full := tmpl.Format("SENTINEL")
	cut := strings.Index(full, "SENTINEL")
	head, tail := full[:cut], full[cut+len("SENTINEL"):]
	pre := append(enc(head, true), enc("Notes from the harbour office, kept short for today. Please read the ledger below.\n", false)...)
	doc := enc(chunkTestDoc(16), false)
	lead := enc(head, true) // the template head (BOS first): the context a chunk normally sits behind
	questions := []string{"How many sections mention a clerk? Answer briefly.", "Which cargo is listed besides salt? Answer briefly.", "What is the tide of section 9? Answer with the number."}
	var prompts [][]int32
	for _, q := range questions {
		qs := append(enc("\nQuestion: "+q, false), enc(tail, true)...)
		prompts = append(prompts, append(append(append([]int32(nil), pre...), doc...), qs...))
	}
	s, n := len(pre), len(doc)
	t.Logf("prompts ~%d tokens: prefix %d, free chunk %d (at %d)", len(prompts[0]), len(pre), n, s)

	gen := func(mr *ModelRunner, prompt []int32, ex *BatchedExtras) (string, BatchedStats, time.Duration) {
		var st BatchedStats
		t0 := time.Now()
		out, err := mr.GenerateBatched(context.Background(), [][]int32{prompt}, text.SamplingConfig{Temperature: 0, TopP: 1}, 20, nil, &st, ex)
		require.NoError(t, err)
		return out[0], st, time.Since(t0)
	}
	var want []string
	var rRef *chunkstore.RegionBuffer
	var stRef BatchedStats
	p1 := mk(dir)
	require.NoError(t, p1.PutFreeChunk(context.Background(), doc, lead))
	var g *chunkstore.Geometry
	for _, v := range p1.chunk.geoms {
		g = v
	}
	require.NotNil(t, g)
	for i, p := range prompts {
		w, st, _ := gen(ref, p, nil)
		want = append(want, w)
		if i == 0 {
			stRef = st
			rRef = dumpRegion0(t, ref, g)
		}
	}
	require.NoError(t, ref.Close())
	t.Logf("full prefill: %v (%d tokens); answers %q", stRef.PrefillDur.Round(time.Millisecond), stRef.PrefillTokens, want)

	for _, ratio := range []float64{0.05, 0.15, 0.3} {
		extras := &BatchedExtras{ImageTokenID: -1, ChunkSpans: [][][2]int{{{s, s + n}}}, ChunkRepairRatio: ratio}
		same := 0
		var line string
		for i, p := range prompts {
			p1.ReleaseKV()
			got, st, d := gen(p1, p, extras)
			ci := p1.LastChunkReuse()
			require.Equal(t, 1, ci.FreeChunks, "the stored chunk must be found inside the prompt (refused: %q, err %v)", ci.FreeRefused, ci.Err)
			if got == want[i] {
				same++
			}
			if i == 0 {
				rFree := dumpRegion0(t, p1, g)
				var dev []string
				for _, l := range []int{0, 5, 11, 17, 23} {
					lo, hi := s+ci.FreeRepaired, s+n
					if g.Layers[l].Ring {
						lo = max(lo, s+n-g.Layers[l].Window)
					}
					dk, dv := relDev(rRef, rFree, l, chunkstore.PlaneK, lo, hi), relDev(rRef, rFree, l, chunkstore.PlaneV, lo, hi)
					dev = append(dev, fmt.Sprintf("L%d K%.2f/V%.2f", l, dk, dv))
					if l == 0 {
						require.Less(t, math.Max(dk, dv), 0.02, "layer 0 depends on the token only: shifted K and V must match a full prefill up to quantization")
					}
				}
				line = fmt.Sprintf("repaired %d of %d tokens, install %v, prefill %v (%d tokens prefilled), deviation of the unrepaired tokens: %s",
					ci.FreeRepaired, n, ci.FreeInstall.Round(time.Millisecond), st.PrefillDur.Round(time.Millisecond), st.PrefillTokens, strings.Join(dev, " "))
				_ = d
			}
		}
		t.Logf("ratio %.2f: %s; %d/%d answers equal to the full prefill", ratio, line, same, len(prompts))
	}
	require.NoError(t, p1.Close())
}
