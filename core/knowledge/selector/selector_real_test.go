package selector

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var plantedCandidates = []Candidate{
	{ID: "bio", Text: "geo/cells.md:12 - Cells\nThe mitochondria produce most of the chemical energy a cell needs, stored in the molecule ATP."},
	{ID: "poetry", Text: "lit/forms.md:40 - Sonnets\nA sonnet has fourteen lines and follows a strict rhyme scheme, usually in iambic pentameter."},
	{ID: "paris", Text: "geo/france.md:3 - France\nThe capital of France is Paris, a city on the river Seine that has about two million inhabitants."},
	{ID: "stocks", Text: "fin/markets.md:8 - Markets\nThe stock exchange closed lower on Tuesday as investors waited for the interest rate decision."},
}

// realModelPath returns the Gemma-4-E4B of the repo cache; it skips the calling test unless CODER_E2E=1 and the file is there.
func realModelPath(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint on the real backend: set CODER_E2E=1")
	}
	model := filepath.Join("..", "..", "..", ".cache", "gemma-4-E4B-it-Q4_K_M.gguf")
	if fi, err := os.Stat(model); err != nil || fi.Size() < 1<<20 {
		t.Skipf("%s not in .cache", model)
	}
	return model
}

// realSelector opens the Gemma-4-E4B of the repo cache on the detected platform with its config (<model>.attn.json, else the automatic head
// profile <model>.rheads.json).
func realSelector(t *testing.T) *Selector {
	t.Helper()
	s, err := Open(Options{Model: realModelPath(t), Platform: "auto", KVBudgetBytes: 1 << 30})
	require.NoError(t, err)
	t.Cleanup(func() { s.Close() })
	t.Logf("config from %s", s.ConfigFrom)
	return s
}

// TestRealSelectIsDeterministicAndComplete: the selection of four planted candidates returns every candidate once with ranks 1..n, the same call twice gives the same order
// and weights, k cuts the list. That the planted answer ranks first is only logged (a 4-block toy prompt is not the evaluated pool of 30).
func TestRealSelectIsDeterministicAndComplete(t *testing.T) {
	s := realSelector(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	q := "What is the capital of France?"
	a, err := s.Select(ctx, q, plantedCandidates, 0)
	require.NoError(t, err)
	require.Len(t, a, 4)
	seen := map[int]bool{}
	for i, r := range a {
		assert.Equal(t, i+1, r.Rank)
		assert.Equal(t, plantedCandidates[r.Index].ID, r.ID)
		seen[r.Index] = true
		t.Logf("#%d %s weight %.5f", r.Rank, r.ID, r.Weight)
	}
	assert.Len(t, seen, 4)
	b, err := s.Select(ctx, q, plantedCandidates, 2)
	require.NoError(t, err)
	require.Len(t, b, 2)
	assert.Equal(t, a[0].ID, b[0].ID)
	assert.Equal(t, a[1].ID, b[1].ID)
	assert.InDelta(t, a[0].Weight, b[0].Weight, 1e-4*max(1, a[0].Weight))
}

// TestRealEarlyStopIsExact: the prefill that stops behind the last weighted layer (the layer limit; for a hybrid model the layer of the last weighted slot) reduces to the same
// scores as the full prefill, and a greedy generation afterwards is unchanged by the measurement.
func TestRealEarlyStopIsExact(t *testing.T) {
	mr, err := knowledge.OpenRunner(realModelPath(t), "auto", 1<<30)
	require.NoError(t, err)
	defer mr.Close()
	ctx := context.Background()
	gen := func() string {
		out, _, err := mr.CreateCompletion(ctx, []llm.Row{{Prompt: "What is the capital of France?"}}, llm.CompletionOptions{Config: textGreedy, MaxTokens: 12}, nil, nil)
		require.NoError(t, err)
		return out[0]
	}
	before := gen()
	b, err := newBuilder(mr.Tokenizer, DefaultAtomCapTokens)
	require.NoError(t, err)
	l, err := b.layout("What is the capital of France?", plantedCandidates)
	require.NoError(t, err)
	run := func(detail bool) *llm.AttnMassRequest {
		req := &llm.AttnMassRequest{Detail: detail}
		req.Cfg.SegStart, req.Cfg.SegBucket, req.Cfg.NBlocks, req.Cfg.QStart, req.Cfg.QEnd, req.Cfg.NLast = l.segStart, l.segBucket, l.nBlocks, l.qStart, l.qEnd, 4
		req.LayerWeights = func(ls []blocks.AttnMassLayer) []float32 { // only the second slot: a stop is possible
			w := make([]float32, len(ls))
			w[1] = 1
			return w
		}
		_, err := mr.MeasureAttnMass(ctx, l.tokens, req)
		require.NoError(t, err)
		return req
	}
	stopped, full := run(false), run(true)
	t.Logf("stopped after %d layers (0 = ran in full), full run stopped after %d; slots %d", stopped.StoppedAfter, full.StoppedAfter, len(full.Layers))
	require.Zero(t, full.StoppedAfter)
	for g := range full.Result.Reduced {
		for i := range full.Result.Reduced[g] {
			require.InDelta(t, full.Result.Reduced[g][i], stopped.Result.Reduced[g][i], 1e-5, "group %d bucket %d", g, i)
		}
	}
	require.Equal(t, before, gen(), "the greedy output is unchanged by the measurements")
	t.Logf("greedy: %q", before)
}

var textGreedy = text.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0}
