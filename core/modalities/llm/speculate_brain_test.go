package llm

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/spec/draftindex"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// stubBrain is a BrainDrafter for the speculation tests: a gpuer/core/spec/draftindex over the token streams the test feeds it (the brain of
// memory/brain does the same with the stored streams of the user and of the global scope).
type stubBrain struct {
	ix  *draftindex.Index
	sid draftindex.SessionID
}

func newStubBrain(t testing.TB, streams ...[]int32) *stubBrain {
	t.Helper()
	ix, err := draftindex.Open(draftindex.Options{MemoryCold: true, HotCap: 1 << 20, Synchronous: true})
	require.NoError(t, err)
	t.Cleanup(func() { _ = ix.Close() })
	s := &stubBrain{ix: ix, sid: draftindex.SessionID{Tenant: "stub", ID: "q"}}
	for _, st := range streams {
		ix.Ingest(s.sid.Tenant, st)
	}
	return s
}

func (s *stubBrain) DraftMatch(ctx []int32, budget int) (*tree.Tree, int) {
	tr, m, err := s.ix.ProposeWithMatch(context.Background(), s.sid, ctx, budget)
	if err != nil || tr.Len() == 0 {
		return nil, 0
	}
	return tr, m
}

// repeating is a stream of n tokens that repeats a seeded pattern of the given period, so a drafter has something to find.
func repeating(seed, n, period int) []int32 {
	base := tokens(seed, period)
	out := make([]int32, 0, n)
	for len(out) < n {
		out = append(out, base...)
	}
	return out[:n]
}

func TestSpecTile(t *testing.T) {
	assert.Equal(t, 2, specTile(1, 15))
	assert.Equal(t, 2, specTile(2, 15))
	assert.Equal(t, 4, specTile(3, 15))
	assert.Equal(t, 8, specTile(5, 15))
	assert.Equal(t, 15, specTile(9, 15))
	assert.Equal(t, 6, specTile(5, 6), "never wider than the window")
}

func TestBrainProposer(t *testing.T) {
	prompt := []int32{5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8}
	mr := &ModelRunner{SpeculativeBrain: true, DraftTokens: 8}
	// without an attached brain the strategy is a no-op: the runner falls back to the Jacobi proposer, specWindow is 0 (brainOn is false)
	assert.False(t, mr.brainOn())
	mr.AttachBrain(newStubBrain(t, []int32{20, 21, 22, 23, 24, 25, 26, 27}))
	require.True(t, mr.brainOn())
	p := mr.newProposer([]int32{20, 21, 22, 23}) // nothing repeats in the prompt: the draft comes from the memory
	_, ok := p.(*brainProposer)
	require.True(t, ok, "SpeculativeBrain with an attached brain selects the brain proposer")

	// the continuation of the memory's stream ...
	d := p.draft(24, 4)
	require.GreaterOrEqual(t, len(d), 3)
	assert.Equal(t, []int32{25, 26, 27}, d[:3])
	// ... and the row's own prompt (the n-gram part of the brain draft)
	p = mr.newProposer(prompt)
	bp := p.(*brainProposer)
	d = p.draft(8, 6)
	require.GreaterOrEqual(t, len(d), 3)
	assert.Equal(t, []int32{9, 10, 11}, d[:3], "the continuation of the repeated prompt prefix")
	// accepted: history advances and the next draft continues from there
	p.advance(nil, 3, []int32{9, 10, 11, 12}, 1, 4)
	assert.Equal(t, int32(12), bp.tail[len(bp.tail)-1])
	assert.Equal(t, 3, bp.ng.accepted)
	d = p.draft(12, 6)
	assert.Equal(t, []int32{5, 6, 7}, d[:3])
	// a row nothing repeats in gets no draft, and observing keeps it current
	q := mr.newProposer([]int32{100, 101, 102})
	assert.Empty(t, q.draft(102, 6))
	q.observe([]int32{103})
	assert.Empty(t, q.draft(103, 6))
}

func TestBrainSpecWindow(t *testing.T) {
	// the brain draft widens the window to DraftTokens, Jacobi to its own size; brain off + jacobi off decodes plainly
	base := specInputs{Speculative: true, NativeOK: true, Brain: true, DraftTokens: 8}
	assert.Equal(t, 8, specWindow(base))
	base.Brain = false
	assert.Zero(t, specWindow(base), "no brain, no Jacobi: no draft")
}

// Greedy output with the brain draft is token-identical to plain decoding, on a LLaMA-family model.
func TestSpeculativeBrainMatchesPlain(t *testing.T) {
	for _, spec := range [][]string{{"brain"}, {"brain", "jacobi"}} {
		t.Run(strings.Join(spec, "+"), func(t *testing.T) {
			path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			prompts := [][]int32{repeating(1, 60, 7), repeating(2, 25, 4), repeating(3, 40, 9)}
			budgets := []int{60, 33, 47}
			mr.AttachBrain(newStubBrain(t, prompts...))
			plain, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, nil,
				&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"off"}})
			require.NoError(t, err)
			var st BatchedStats
			got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, &st,
				&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: spec, DraftTokens: 6, JacobiWindow: 4})
			require.NoError(t, err)
			assert.Equal(t, plain, got, "the brain draft must not change what any row answers")
			assert.Greater(t, st.SpecDrafted, 0, "the rounds really did speculate")
		})
	}
}

// Under sampling, drafts are accepted with the probability the model gives them; a fixed seed cannot pin the outcome, but every row still
// has to finish within its budget and produce tokens.
func TestSpeculativeBrainSamplingRuns(t *testing.T) {
	path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
	cfg := text.SamplingConfig{Temperature: 0.8, TopP: 0.95}
	prompts := [][]int32{repeating(1, 50, 5), repeating(2, 30, 6)}
	mr.AttachBrain(newStubBrain(t, prompts...))
	var st BatchedStats
	out, err := mr.GenerateBatched(context.Background(), prompts, cfg, 24, nil, &st,
		&BatchedExtras{ImageTokenID: -1, Speculative: []string{"brain"}, DraftTokens: 6})
	require.NoError(t, err)
	require.Len(t, out, 2)
	assert.Equal(t, 2, len(st.Truncated))
}

// A hybrid (DeltaNet) model takes a rejected draft back from the recurrent state.
func TestSpeculativeBrainHybridMatchesPlain(t *testing.T) {
	for _, seed := range hybridSeeds {
		mr := loadTinyHybrid(t, seed, RunnerOptions{KVQuant: "fp32"})
		cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
		prompts := [][]int32{repeating(1, 50, 6), repeating(2, 21, 4), repeating(3, 33, 9)}
		budgets := []int{48, 20, 36}
		mr.AttachBrain(newStubBrain(t, prompts...))
		plain, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, nil,
			&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"off"}})
		require.NoError(t, err)
		var st BatchedStats
		got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, &st,
			&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"brain"}, DraftTokens: 5})
		require.NoError(t, err)
		require.Equal(t, plain, got, "seed %d: brain speculation changed an answer", seed)
		require.Greater(t, st.SpecDrafted, 0, "seed %d: never drafted", seed)
	}
}
