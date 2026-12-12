package tests

// chunkStoreReal_test.go: the persistent chunk store (gpuer/core/engine/kvcache/chunkstore) behind the
// prefix cache, on real checkpoints. A finished prefill is written behind to NVMe;
// a NEW runner (a new process in every way that matters: new device pool, empty
// in-memory prefix cache) loads the longest stored prefix of a later prompt and
// prefills only the rest, and must answer token for token as a full prefill does.
// Needs CODER_E2E=1 and the checkpoint in .cache.

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

func chunkDoc(sections int) string {
	var b strings.Builder
	for i := 1; i <= sections; i++ {
		fmt.Fprintf(&b, "Section %d: The harbour town of Wexmoor number %d keeps a ledger of ships that arrive on tide %d; the keeper notes cargo of salt, timber and copper wire, and a clerk named Orsolya counts %d barrels before the evening bell.\n", i, i, i*7, i*13)
	}
	return b.String()
}

type chunkRunner struct {
	mr   *llm.ModelRunner
	enc  func(string, bool) []int32
	tmpl interface{ Format(string) string }
}

func newChunkRunner(t *testing.T, path, dir string, ctxLen int) *chunkRunner {
	return newChunkRunnerSeqs(t, path, dir, ctxLen, 1)
}

func newChunkRunnerSeqs(t *testing.T, path, dir string, ctxLen, seqs int) *chunkRunner {
	t.Helper()
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{
		Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 2560 << 20, ContextLength: ctxLen,
		KVCacheSeqs: seqs, ChunkStoreDir: dir,
	})
	require.NoError(t, err)
	r := &chunkRunner{mr: mr}
	r.tmpl = templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	r.enc = func(s string, special bool) []int32 {
		ids, err := mr.Tokenizer.Encode(s, special, special)
		require.NoError(t, err)
		out := make([]int32, len(ids))
		for i, v := range ids {
			out[i] = int32(v)
		}
		return out
	}
	return r
}

func (r *chunkRunner) gen(t *testing.T, prompt []int32, n int) (string, llm.BatchedStats, time.Duration) {
	t.Helper()
	var st llm.BatchedStats
	t0 := time.Now()
	out, err := r.mr.GenerateBatched(context.Background(), [][]int32{prompt}, text.SamplingConfig{Temperature: 0, TopP: 1}, n, nil, &st, nil)
	require.NoError(t, err)
	return out[0], st, time.Since(t0)
}

func TestChunkStoreReal(t *testing.T) {
	requireE2E(t)
	for _, model := range []struct {
		name, file string
		sections   int
		ring       bool    // sliding-window ring layers: only resumable tails can be loaded
		minShare   float64 // least share of the prompt the store must supply when the same prompt returns
	}{
		{"gemma-4-e4b", "gemma-4-E4B-it-Q4_K_M.gguf", 90, true, 0.9},
		{"smolvlm-llama", "SmolVLM-256M-Instruct-Q8_0.gguf", 60, false, 0.9},
		{"bonsai-hybrid", "Ternary-Bonsai-2-27B-PQ2_0.gguf", 40, false, 0.6},
	} {
		t.Run(model.name, func(t *testing.T) {
			path := cachedModelPath(t, model.file)
			dir := t.TempDir()
			doc := chunkDoc(model.sections)
			qa := "\nQuestion: How many sections mention a clerk? Answer briefly."
			qb := "\nQuestion: Which cargo is listed besides salt? Answer briefly."
			const ctxLen = 8192
			const nGen = 24

			// Reference: no store at all (each call below is the first call of its runner).
			base := newChunkRunner(t, path, "", ctxLen)
			pa := base.enc(base.tmpl.Format(doc+qa), true)
			pb := base.enc(base.tmpl.Format(doc+qb), true)
			// A prompt that shares only its first third with the stored one, then diverges for a long time.
			pc := base.enc(base.tmpl.Format(doc[:len(doc)/3]+chunkDoc(model.sections)[len(doc)/2:]+"\nOther tail."), true)
			require.Greater(t, len(pa), 2000, "the shared document must be long")
			wantA, stA, dA := base.gen(t, pa, nGen)
			wantB, _, _ := base.gen(t, pb, nGen)
			wantC, _, _ := base.gen(t, pc, nGen)
			t.Logf("reference (no store): %d prompt tokens, prefill %v, first call %v", len(pa), stA.PrefillDur.Round(time.Millisecond), dA.Round(time.Millisecond))
			require.NoError(t, base.mr.Close())

			// Process 1: cold, the finished prefill is written behind.
			p1 := newChunkRunner(t, path, dir, ctxLen)
			gotA1, st1, d1 := p1.gen(t, pa, nGen)
			require.Equal(t, wantA, gotA1, "a cold call with the store on answers like one without")
			require.Zero(t, p1.mr.LastChunkReuse().TokensLoaded)
			require.NoError(t, p1.mr.ChunkStore().Flush())
			ci := p1.mr.LastChunkReuse()
			t.Logf("process 1 (cold): prefill %v, call %v, persisted %d tokens in %v, store %d chunks %.1f MB", st1.PrefillDur.Round(time.Millisecond), d1.Round(time.Millisecond),
				ci.PersistedTokens, ci.PersistDur.Round(time.Millisecond), p1.mr.ChunkStore().Stats().Chunks, float64(p1.mr.ChunkStore().Stats().LiveBytes)/1e6)
			require.NoError(t, p1.mr.Close())

			// Process 2: new runner, same store: loads the stored prefix.
			p2 := newChunkRunner(t, path, dir, ctxLen)
			defer p2.mr.Close()
			gotA2, st2, d2 := p2.gen(t, pa, nGen)
			ci = p2.mr.LastChunkReuse()
			require.Equal(t, wantA, gotA2, "token-identical to a full prefill (same prompt)")
			require.Greater(t, ci.TokensLoaded, int(float64(len(pa))*model.minShare), "the stored prefix must cover most of the prompt")
			t.Logf("process 2 (warm, same prompt): loaded %d of %d tokens, prefilled %d, load %v (%.1f MB), prefill %v, call %v (cold %v)", ci.TokensLoaded, len(pa), st2.PrefillTokens,
				ci.LoadWait.Round(time.Millisecond), float64(ci.BytesRead)/1e6, st2.PrefillDur.Round(time.Millisecond), d2.Round(time.Millisecond), d1.Round(time.Millisecond))

			p2.mr.ReleaseKV() // empty device pool and in-memory prefix cache: only the store can supply the prefix
			gotB2, stB, dB := p2.gen(t, pb, nGen)
			ci = p2.mr.LastChunkReuse()
			require.Equal(t, wantB, gotB2, "token-identical to a full prefill (shared prefix, different question)")
			t.Logf("process 2, other question: loaded %d tokens, prefilled %d, call %v", ci.TokensLoaded, stB.PrefillTokens, dB.Round(time.Millisecond))

			p2.mr.ReleaseKV()
			gotC2, stC, _ := p2.gen(t, pc, nGen)
			ci = p2.mr.LastChunkReuse()
			require.Equal(t, wantC, gotC2, "token-identical when the prompt diverges early")
			t.Logf("process 2, early divergence: loaded %d tokens, prefilled %d (ring layers %v)", ci.TokensLoaded, stC.PrefillTokens, model.ring)
			require.NoError(t, p2.mr.ChunkStore().Flush())
			t.Logf("store stats: %+v", p2.mr.ChunkStore().Stats())
		})
	}
}

// Two rows in one call: each row looks its own prefix up and loads it into its own
// region, and both answer as they do without the store.
func TestChunkStoreRealBatch(t *testing.T) {
	requireE2E(t)
	path := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")
	dir := t.TempDir()
	doc := chunkDoc(70)
	run := func(storeDir string, release bool) ([]string, llm.ChunkReuseInfo, llm.BatchedStats) {
		r := newChunkRunnerSeqs(t, path, storeDir, 8192, 2)
		defer r.mr.Close()
		pa := r.enc(r.tmpl.Format(doc+"\nQuestion: How many sections mention a clerk? Answer briefly."), true)
		pb := r.enc(r.tmpl.Format(doc[:len(doc)*3/4]+"\nQuestion: Which cargo is listed besides salt? Answer briefly."), true)
		var st llm.BatchedStats
		out, err := r.mr.GenerateBatched(context.Background(), [][]int32{pa, pb}, text.SamplingConfig{Temperature: 0, TopP: 1}, 20, nil, &st, nil)
		require.NoError(t, err)
		if r.mr.ChunkStore() != nil {
			require.NoError(t, r.mr.ChunkStore().Flush())
		}
		return out, r.mr.LastChunkReuse(), st
	}
	want, _, stRef := run("", false)
	cold, ci, _ := run(dir, false)
	require.Equal(t, want, cold)
	t.Logf("batch of 2, no store: prefill %v; cold with store persisted %d tokens", stRef.PrefillDur.Round(time.Millisecond), ci.PersistedTokens)
	warm, ci, st := run(dir, false)
	require.Equal(t, want, warm, "token-identical to a full prefill, both rows")
	require.Greater(t, ci.TokensLoaded, 2*3000, "both rows load their prefix")
	t.Logf("batch of 2, warm process: loaded %d tokens (prefilled %d), load %v, prefill %v (reference %v)", ci.TokensLoaded, st.PrefillTokens, ci.LoadWait.Round(time.Millisecond),
		st.PrefillDur.Round(time.Millisecond), stRef.PrefillDur.Round(time.Millisecond))
}

// The chunk store moves raw pool bytes, so every KV format must round-trip:
// fp32 and q4_1 next to the default q8_0. The fp32 case runs on Gemma: for a
// 256M model the admission rule rightly finds recomputing cheaper than reading
// fp32 KV from disk, so nothing would be loaded.
func TestChunkStoreRealKVFormats(t *testing.T) {
	requireE2E(t)
	for _, c := range []struct{ name, file, kvq string }{
		{"gemma fp32", "gemma-4-E4B-it-Q4_K_M.gguf", "fp32"},
		{"smolvlm q4_1", "SmolVLM-256M-Instruct-Q8_0.gguf", "q4_1"},
		{"gemma q4_1", "gemma-4-E4B-it-Q4_K_M.gguf", "q4_1"},
	} {
		t.Run(c.name, func(t *testing.T) {
			path := cachedModelPath(t, c.file)
			dir := t.TempDir()
			doc := chunkDoc(40)
			run := func(storeDir string) (string, llm.ChunkReuseInfo) {
				mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
					KVBudgetBytes: 2560 << 20, ContextLength: 4096, KVCacheSeqs: 1, ChunkStoreDir: storeDir, KVQuant: c.kvq})
				require.NoError(t, err)
				defer mr.Close()
				r := &chunkRunner{mr: mr}
				r.tmpl = templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
				ids, err := mr.Tokenizer.Encode(r.tmpl.Format(doc+"\nQuestion: How many sections mention a clerk? Answer briefly."), true, true)
				require.NoError(t, err)
				p := make([]int32, len(ids))
				for i, v := range ids {
					p[i] = int32(v)
				}
				out, _, _ := r.gen(t, p, 16)
				if mr.ChunkStore() != nil {
					require.NoError(t, mr.ChunkStore().Flush())
				}
				return out, mr.LastChunkReuse()
			}
			want, _ := run("")
			cold, _ := run(dir)
			require.Equal(t, want, cold)
			warm, ci := run(dir)
			require.Equal(t, want, warm, "token-identical with %s KV", c.kvq)
			require.Greater(t, ci.TokensLoaded, 1000, "the stored prefix must be loaded (refused: %q)", ci.Refused)
			t.Logf("%s: loaded %d tokens, %.1f MB from disk", c.name, ci.TokensLoaded, float64(ci.BytesRead)/1e6)
		})
	}
}
