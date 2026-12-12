package llm

import (
	"bufio"
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/stretchr/testify/require"
)

// loadSimTokens reads testdata/treesim/<name>.txt: line 1 the prompt token ids, line 2 the
// ids Gemma-4-E4B generates greedily after it (both as "[1 2 3]").
func loadSimTokens(t testing.TB, name string) (prompt, gen []int32) {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", "treesim", name+".txt"))
	if err != nil {
		t.Skipf("no fixture: %v", err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	parse := func(s string) []int32 {
		var out []int32
		for _, w := range strings.Fields(strings.Trim(strings.TrimSpace(s), "[]")) {
			v, _ := strconv.Atoi(w)
			out = append(out, int32(v))
		}
		return out
	}
	sc.Scan()
	prompt = parse(sc.Text())
	sc.Scan()
	gen = parse(sc.Text())
	return prompt, gen
}

// lowEntropy is a token stream over a tiny alphabet, so every n-gram has several different
// continuations in the row's own context: drafts branch.
func lowEntropy(seed int64, n, alphabet int) []int32 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(1 + rng.Intn(alphabet))
	}
	return out
}

// On a GPU with tree attention, a batch decoded with branching draft trees answers exactly
// what plain decoding answers, for both KV formats, and really does verify trees.
//
// The brain holds the prompt with two continuations that differ in their first token, so
// the draft after the prompt branches at its root whatever the model emits. The prompt's
// own n-gram draft alone is not enough: its rarer continuations score below the chain's
// tail and the node budget keeps only the chain.
func TestTreeVerifyMatchesPlain(t *testing.T) {
	for _, kvq := range []string{"fp32", "q8_0"} {
		t.Run(kvq, func(t *testing.T) {
			path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
			mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, KVQuant: kvq, KVBudgetBytes: 256 << 20})
			require.NoError(t, err)
			defer mr.Close()
			if ta, ok := mr.Gpuer.Driver.(interface{ TreeAttention() bool }); !ok || !ta.TreeAttention() {
				t.Skipf("driver %s has no tree attention", mr.Gpuer.Driver.Name())
			}
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			prompts := [][]int32{lowEntropy(1, 90, 4)}
			branch := func(first int32) []int32 {
				return append(append(slices.Clone(prompts[0]), first), lowEntropy(2, 23, 3)...)
			}
			mr.AttachBrain(newStubBrain(t, branch(3), branch(4)))
			plain, err := mr.GenerateBatched(context.Background(), prompts, cfg, 96, nil, nil,
				&BatchedExtras{ImageTokenID: -1, Speculative: []string{"off"}})
			require.NoError(t, err)
			for _, spec := range [][]string{{"brain"}} {
				var st BatchedStats
				got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 96, nil, &st,
					&BatchedExtras{ImageTokenID: -1, Speculative: spec, DraftTokens: 8})
				require.NoError(t, err)
				require.Equal(t, plain, got, "%v: tree verification changed the answer", spec)
				require.Greater(t, st.SpecDrafted, 0, "%v: never drafted", spec)
				require.Greater(t, st.SpecTreeRounds, 0, "%v: no branching tree was ever verified", spec)
			}
		})
	}
}

// TestGemma4E4B_TreeVerifyExact runs recorded Gemma-4-E4B traffic (prompt token ids and the
// greedy continuation, testdata/treesim) through the brain draft with tree attention:
// each must reproduce plain decoding token for token while verifying real branching trees.
func TestGemma4E4B_TreeVerifyExact(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	path := "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("Gemma-4 E4B checkpoint missing")
	}
	mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
		KVBudgetBytes: 2560 << 20, ContextLength: 8192, KVCacheSeqs: 1})
	require.NoError(t, err)
	defer mr.Close()
	if _, ok := mr.Gpuer.Driver.(interface{ TreeAttention() bool }); !ok {
		t.Skip("driver has no tree attention")
	}
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
	treeRounds := 0
	for _, wl := range []string{"edit", "edit5", "json"} {
		prompt, gen := loadSimTokens(t, "gemma4_"+wl)
		n := min(len(gen), 160)
		mr.AttachBrain(newStubBrain(t, prompt))
		want, err := mr.Tokenizer.Decode(gen[:n])
		require.NoError(t, err)
		for _, spec := range [][]string{{"brain"}} {
			var st BatchedStats
			out, err := mr.GenerateBatched(context.Background(), [][]int32{prompt}, cfg, n, nil, &st,
				&BatchedExtras{ImageTokenID: -1, Speculative: spec, DraftTokens: 8})
			require.NoError(t, err)
			require.Equal(t, want, out[0], "%s %v: tree verification changed the answer", wl, spec)
			treeRounds += st.SpecTreeRounds
			t.Logf("%s %v: rounds=%d treeRounds=%d drafted=%d accepted=%d", wl, spec, st.SpecRounds, st.SpecTreeRounds, st.SpecDrafted, st.SpecAccepted)
		}
	}
	require.Greater(t, treeRounds, 0, "no branching tree was ever verified")
}

// Two rows of different traffic decode together: every row has its own tile, tree and KV
// region, and each compaction moves only its own row's path.
func TestGemma4E4B_TreeVerifyTwoRowsExact(t *testing.T) {
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	path := "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("Gemma-4 E4B checkpoint missing")
	}
	mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
		KVBudgetBytes: 2560 << 20, ContextLength: 8192, KVCacheSeqs: 2})
	require.NoError(t, err)
	defer mr.Close()
	if _, ok := mr.Gpuer.Driver.(interface{ TreeAttention() bool }); !ok {
		t.Skip("driver has no tree attention")
	}
	p1, g1 := loadSimTokens(t, "gemma4_edit")
	p2, g2 := loadSimTokens(t, "gemma4_edit5")
	n := 120
	mr.AttachBrain(newStubBrain(t, p1, p2))
	w1, err := mr.Tokenizer.Decode(g1[:n])
	require.NoError(t, err)
	w2, err := mr.Tokenizer.Decode(g2[:n])
	require.NoError(t, err)
	var st BatchedStats
	out, err := mr.GenerateBatched(context.Background(), [][]int32{p1, p2}, text.SamplingConfig{Temperature: 0, TopP: 1}, n, nil, &st,
		&BatchedExtras{ImageTokenID: -1, Speculative: []string{"brain"}, DraftTokens: 8})
	require.NoError(t, err)
	require.Equal(t, []string{w1, w2}, out)
	t.Logf("rounds=%d treeRounds=%d drafted=%d accepted=%d", st.SpecRounds, st.SpecTreeRounds, st.SpecDrafted, st.SpecAccepted)
	require.Greater(t, st.SpecTreeRounds, 0)
}
