package llm

// chunk_free_t2_test.go: free-chunk path checks on real checkpoints.
//
//   TestFreeChunkCPURegression   SmolVLM on the CPU platform, store configured by the runner priors (chunkPerfPriors); fails
//                                when the Free path is not taken or when the NLL of the text behind the chunk differs from a
//                                cold prefill by 0.35 nats or more. Host float math is the NLL metric only.
//   TestFreeChunkHybridRefusal   CODER_E2E=1 and the Bonsai qwen35 checkpoint: a hybrid model refuses free chunks with a reason.
//
// The text is synthetic and deterministic (a record list, varied numbers) so that the tests need no material file.

import (
	"context"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

// freeChunkRunner is a loaded model with the token helpers of the free-chunk checks.
type freeChunkRunner struct {
	t    *testing.T
	mr   *ModelRunner
	head []int32 // the chat template head (BOS first): the context a chunk is stored behind
}

// newFreeChunkRunner loads path on plat with a chunk store in storeDir ("" = none).
func newFreeChunkRunner(t *testing.T, path, storeDir string, plat gpuer.Platform, ctxLen, seqs int) *freeChunkRunner {
	t.Helper()
	mr, err := NewModelRunner(path, RunnerOptions{Platform: plat, OffloadStorage: core.OFFLOAD_RAM,
		KVBudgetBytes: 2560 << 20, ContextLength: ctxLen, KVCacheSeqs: seqs, ChunkStoreDir: storeDir})
	require.NoError(t, err)
	v := &freeChunkRunner{t: t, mr: mr}
	full := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer).Format("SENTINEL")
	v.head = v.enc(full[:strings.Index(full, "SENTINEL")], true)
	return v
}

// enc tokenizes s, with the special tokens when special is set.
func (v *freeChunkRunner) enc(s string, special bool) []int32 {
	ids, err := v.mr.Tokenizer.Encode(s, special, special)
	require.NoError(v.t, err)
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

// text is a deterministic stream of n tokens; seed picks another stream.
func (v *freeChunkRunner) text(seed, n int) []int32 {
	nouns := []string{"harbour", "ledger", "orchard", "bridge", "foundry", "library", "granary", "lighthouse", "market", "station", "workshop", "chapel"}
	adjs := []string{"quiet", "crowded", "ancient", "narrow", "bright", "damp", "wooden", "remote", "busy", "stone"}
	var sb strings.Builder
	x := uint32(seed)*2654435761 + 12345
	next := func(m int) int { x = x*1664525 + 1013904223; return int(x>>8) % m }
	var out []int32
	for i := 0; len(out) < n; i++ {
		fmt.Fprintf(&sb, "Record %d-%d: the %s %s at number %d was visited by %d people in the year %d.\n", seed, i, adjs[next(len(adjs))], nouns[next(len(nouns))], 100+next(900), 3+next(400), 1700+next(300))
		if i%8 == 7 {
			out = append(out, v.enc(sb.String(), false)...)
			sb.Reset()
		}
	}
	return out[:n]
}

// gen decodes n greedy tokens for prompts from an empty KV cache; spans (nil: none) marks the free chunks.
func (v *freeChunkRunner) gen(prompts [][]int32, spans [][][2]int, ratio float64, n int) ([]string, ChunkReuseInfo) {
	v.mr.ReleaseKV()
	v.mr.ClearPrefixCache()
	ex := &BatchedExtras{ImageTokenID: -1}
	if spans != nil {
		ex.ChunkSpans, ex.ChunkRepairRatio = spans, ratio
	}
	var st BatchedStats
	out, err := v.mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{Temperature: 0, TopP: 1}, n, nil, &st, ex)
	require.NoError(v.t, err)
	return out, v.mr.LastChunkReuse()
}

// prompt is head + filler + chunk + sep and the span of the chunk in it.
func (v *freeChunkRunner) prompt(filler, chunk, sep []int32) ([]int32, [][][2]int) {
	p := append(append([]int32(nil), v.head...), filler...)
	spans := [][][2]int{{{len(p), len(p) + len(chunk)}}}
	p = append(append(p, chunk...), sep...)
	return p, spans
}

// nllSink keeps the head input of the prefill rows at positions [lo, hi) on the host.
type nllSink struct {
	drv    backend.GPUDriver
	lo, hi int
	rows   map[int][]float32
}

func (s *nllSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	all := make([]float32, rows*d)
	if err := backend.ReadSlice(s.drv, h, all); err != nil {
		return err
	}
	for i := 0; i < rows; i++ {
		if p := int(pos[i]); p >= s.lo && p < s.hi {
			s.rows[p] = append([]float32(nil), all[i*d:(i+1)*d]...)
		}
	}
	return nil
}

// nll is the mean negative log-likelihood of gold behind head + filler + chunk + sep, from an empty KV cache;
// spans (nil: none) marks the chunk as a free chunk. The logits are the model's own LM head on the device.
func (v *freeChunkRunner) nll(filler, chunk, sep, gold []int32, spans bool, ratio float64) (float64, ChunkReuseInfo) {
	p, sp := v.prompt(filler, chunk, sep)
	g := len(p)
	p = append(p, gold...)
	if !spans {
		sp = nil
	}
	drv := v.mr.Gpuer.Driver
	sink := &nllSink{drv: drv, lo: g - 1, hi: g - 1 + len(gold), rows: map[int][]float32{}}
	v.mr.ReleaseKV()
	v.mr.ClearPrefixCache()
	ex := &BatchedExtras{ImageTokenID: -1, PrefillSink: sink}
	if sp != nil {
		ex.ChunkSpans, ex.ChunkRepairRatio = sp, ratio
	}
	_, err := v.mr.GenerateBatched(context.Background(), [][]int32{p}, text.SamplingConfig{Temperature: 0, TopP: 1}, 1, nil, nil, ex)
	require.NoError(v.t, err)
	info := v.mr.LastChunkReuse()
	require.Len(v.t, sink.rows, len(gold), "the sink must see every gold row")

	hi := v.mr.HeadInfo()
	n := len(gold)
	rows := make([]float32, 0, n*hi.Dim)
	for i := 0; i < n; i++ {
		rows = append(rows, sink.rows[g-1+i]...)
	}
	dRows, err := backend.AllocSlice(drv, rows)
	require.NoError(v.t, err)
	defer drv.Free(dRows)
	dLogits, err := drv.Alloc(int64(n) * int64(hi.Vocab) * 4)
	require.NoError(v.t, err)
	defer drv.Free(dLogits)
	require.NoError(v.t, v.mr.Gpuer.Engine.QuantizedMatMul(backend.DriverContext{Driver: drv}, dRows, hi.Ptr, dLogits, n, hi.Vocab, hi.Dim, false, true, hi.Quant))
	require.NoError(v.t, drv.SynchronizeDevice())
	logits := make([]float32, n*hi.Vocab)
	require.NoError(v.t, backend.ReadSlice(drv, dLogits, logits))

	var sum float64
	for i := 0; i < n; i++ {
		row := logits[i*hi.Vocab : (i+1)*hi.Vocab]
		maxL := math.Inf(-1)
		for k := range row {
			x := float64(row[k])
			if hi.Softcap > 0 {
				x = float64(hi.Softcap) * math.Tanh(x/float64(hi.Softcap))
			}
			row[k] = float32(x)
			maxL = math.Max(maxL, x)
		}
		var z float64
		for _, x := range row {
			z += math.Exp(float64(x) - maxL)
		}
		sum += maxL + math.Log(z) - float64(row[gold[i]])
	}
	return sum / float64(n), info
}

func TestFreeChunkCPURegression(t *testing.T) {
	path := "../../../.cache/SmolVLM-256M-Instruct-Q8_0.gguf"
	_, err := os.Stat(path)
	require.NoError(t, err, "the CPU regression needs the SmolVLM checkpoint in modelrunner/.cache")
	const L = 256
	t.Run("a free chunk at a shifted position is as likely as a cold prefill", func(t *testing.T) {
		v := newFreeChunkRunner(t, path, "", gpuer.PLATFORM_CPU, 2048, 1)
		all, sep, filler := v.text(1, L+16), v.enc("\n\nContinue:", false), v.text(7, 64)
		chunk, gold := all[:L], all[L:L+16]
		truth, _ := v.nll(filler, chunk, sep, gold, false, 0)
		require.NoError(t, v.mr.Close())

		fv := newFreeChunkRunner(t, path, t.TempDir(), gpuer.PLATFORM_CPU, 2048, 1)
		defer fv.mr.Close()
		require.NoError(t, fv.mr.PutFreeChunk(context.Background(), chunk, fv.head))
		n, info := fv.nll(filler, chunk, sep, gold, true, 0.15)
		// the Free path must be taken: the runner priors admit it on this model and disk, no refusal by measurement noise
		require.Equal(t, 1, info.FreeChunks, "the Free path was not taken (refused: %q)", info.FreeRefused)
		require.Greater(t, info.FreeRepaired, 0)
		require.Equal(t, L, info.FreeTokens)
		require.False(t, math.IsNaN(n))
		t.Logf("NLL text %.3f, chunk %.3f (repaired %d of %d)", truth, n, info.FreeRepaired, L)
		assert.Less(t, math.Abs(n-truth), 0.35, "free chunk path differs from a cold prefill (NLL text %.3f, chunk %.3f)", truth, n)
	})
}

// Qwen3.5-style hybrid (here the Bonsai qwen35 checkpoint): free chunks are refused with a reason, the answer is the one of the plain call.
func TestFreeChunkHybridRefusal(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	path := "../../../.cache/Ternary-Bonsai-2-27B-PQ2_0.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("Ternary-Bonsai-2-27B-PQ2_0.gguf not in .cache")
	}
	t.Run("a hybrid model refuses free chunks and answers as without them", func(t *testing.T) {
		v := newFreeChunkRunner(t, path, t.TempDir(), gpuer.PLATFORM_AUTO, 2048, 1)
		defer v.mr.Close()
		p, spans := v.prompt(nil, v.text(5, 600), v.enc("\n\nContinue:", false))
		ref, _ := v.gen([][]int32{p}, nil, 0, 12)
		got, info := v.gen([][]int32{p}, spans, 0.15, 12)
		require.Equal(t, 0, info.FreeChunks)
		require.NotEmpty(t, info.FreeRefused)
		require.Equal(t, ref[0], got[0])
	})
}
