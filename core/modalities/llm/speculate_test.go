package llm

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
)

func TestSpecWindow(t *testing.T) {
	base := specInputs{Speculative: true, NativeOK: true, Brain: true, DraftTokens: 8}
	assert.Equal(t, 8, specWindow(base), "brain drafts of up to DraftTokens")
	assert.Equal(t, 15, specWindow(specInputs{Speculative: true, NativeOK: true, Brain: true, DraftTokens: 40}), "a window is at most 15 guesses")

	j := base
	j.Brain, j.Jacobi, j.JacobiWin = false, true, 4
	assert.Equal(t, 4, specWindow(j), "a Jacobi window of its own size")
	j.Brain = true
	assert.Equal(t, 8, specWindow(j), "with both, the wider of the two")

	for name, mutate := range map[string]func(*specInputs){
		"not speculative":             func(s *specInputs) { s.Speculative = false },
		"no native batched graph":     func(s *specInputs) { s.NativeOK = false },
		"a streamed model":            func(s *specInputs) { s.Streaming = true },
		"a grammar advances 1 token":  func(s *specInputs) { s.Grammar = true },
		"a window of one is no draft": func(s *specInputs) { s.DraftTokens = 1 },
	} {
		s := base
		mutate(&s)
		assert.Zero(t, specWindow(s), name)
	}

	h := base
	h.Hybrid = true
	assert.Zero(t, specWindow(h), "a hybrid model needs padding rows to be left alone to take a guess back")
	h.PadRowSkip = true
	assert.Equal(t, 8, specWindow(h))
}

func TestModelRunner_newProposer(t *testing.T) {
	// Speculative decoding of a batch gives every row exactly what plain decoding
	// gives it: a guess is only kept when it is the token the model would have chosen.
	t.Run("speculative decoding matches plain decoding", func(t *testing.T) {
		for _, kvq := range []string{"fp32", "q8_0"} {
			for _, spec := range [][]string{{"brain"}, {"jacobi"}, {"brain", "jacobi"}} {
				name := kvq + "/" + spec[0]
				if len(spec) > 1 {
					name += "+" + spec[1]
				}
				t.Run(name, func(t *testing.T) {
					path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
					mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: kvq, KVBudgetBytes: 256 << 20})
					mr.AttachBrain(newStubBrain(t))
					cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
					// Prompts that repeat themselves, so the brain draft (its prompt n-gram part) has something to find, of
					// different lengths so the rows finish at different times.
					rep := func(seed, n, period int) []int32 {
						base := tokens(seed, period)
						out := make([]int32, 0, n)
						for len(out) < n {
							out = append(out, base...)
						}
						return out[:n]
					}
					prompts := [][]int32{rep(1, 60, 7), rep(2, 25, 4), rep(3, 40, 9)}
					budgets := []int{60, 33, 47}

					plain, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, nil,
						&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"off"}})
					require.NoError(t, err)

					var st BatchedStats
					got, err := mr.GenerateBatched(context.Background(), prompts, cfg, 1, nil, &st,
						&BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: spec, DraftTokens: 6, JacobiWindow: 4})
					require.NoError(t, err)
					assert.Equal(t, plain, got, "speculation must not change what any row answers")
					assert.Greater(t, st.SpecDrafted, 0, "the rounds really did speculate")
				})
			}
		}
	})

	// Under sampling, brain drafts are accepted with the probability the model gives
	// them; a fixed seed cannot pin the outcome, but every row still has to finish
	// within its budget and produce tokens.
	t.Run("speculative sampling runs every row to its budget", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
		mr.AttachBrain(newStubBrain(t))
		cfg := text.SamplingConfig{Temperature: 0.8, TopP: 0.95}
		prompts := [][]int32{tokens(1, 50), tokens(2, 30)}
		var st BatchedStats
		out, err := mr.GenerateBatched(context.Background(), prompts, cfg, 24, nil, &st,
			&BatchedExtras{ImageTokenID: -1, Speculative: []string{"brain"}, DraftTokens: 6})
		require.NoError(t, err)
		require.Len(t, out, 2)
		assert.Equal(t, 2, len(st.Truncated))
	})
}

func Test_jacobiProposer_draft(t *testing.T) {
	t.Run("the first window is the last token repeated", func(t *testing.T) {
		p := &jacobiProposer{}
		assert.Equal(t, []int32{7, 7, 7}, p.draft(7, 3))
	})
	t.Run("an existing window of the right width is kept as is", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{1, 2, 3}}
		assert.Equal(t, []int32{1, 2, 3}, p.draft(99, 3))
	})
	t.Run("a different width starts a new window", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{1, 2, 3}}
		assert.Equal(t, []int32{5, 5}, p.draft(5, 2))
	})
}

func Test_jacobiProposer_advance(t *testing.T) {
	t.Run("slides the window over the choices of the model", func(t *testing.T) {
		p := &jacobiProposer{}
		assert.Equal(t, []int32{7, 7, 7}, p.draft(7, 3), "the first window is the last token repeated")
		// The model chose 10 11 12 13 at the four positions; two guesses were accepted.
		p.advance([]int32{10, 11, 12, 13}, 2, nil, 1, 3)
		assert.Equal(t, []int32{13, 13, 13}, p.draft(0, 3), "the window continues after what was accepted")
	})
	t.Run("nothing accepted shifts by the corrected token only", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{0, 0, 0}}
		p.advance([]int32{10, 11, 12, 13}, 0, nil, 1, 1)
		assert.Equal(t, []int32{11, 12, 13}, p.w)
	})
	t.Run("everything accepted keeps the last choice", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{0, 0}}
		p.advance([]int32{10, 11, 12}, 2, nil, 1, 3)
		assert.Equal(t, []int32{12, 12}, p.w)
	})
	t.Run("a solo proposer hands off when guessing stops paying", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{0}, solo: true}
		assert.False(t, p.advance([]int32{1, 2}, 0, nil, 5, 5), "too few rounds to judge")
		assert.True(t, p.advance([]int32{1, 2}, 0, nil, 6, 6), "one token per round")
		assert.False(t, p.advance([]int32{1, 2}, 1, nil, 6, 12), "two tokens per round pay")
	})
	t.Run("as the fallback of another proposer it never hands off", func(t *testing.T) {
		p := &jacobiProposer{w: []int32{0}}
		assert.False(t, p.advance([]int32{1, 2}, 0, nil, 100, 100))
	})

	t.Run("slides the window over the choices of the model old", func(t *testing.T) {
		p := &jacobiProposer{}
		assert.Equal(t, []int32{7, 7, 7}, p.draft(7, 3), "the first window is the last token repeated")
		// The model chose 10 11 12 13 at the four positions; two guesses were accepted.
		p.advance([]int32{10, 11, 12, 13}, 2, nil, 1, 3)
		assert.Equal(t, []int32{13, 13, 13}, p.draft(0, 3), "the window continues after what was accepted")
	})
}

func Test_jacobiProposer_observe(t *testing.T) {
	p := &jacobiProposer{w: []int32{1, 2}}
	p.observe([]int32{9, 9})
	assert.Equal(t, []int32{1, 2}, p.w, "observing changes nothing")
}

func Test_newNgramProposer(t *testing.T) {
	t.Run("copies the prompt and uses the default match lengths", func(t *testing.T) {
		prompt := []int32{1, 2, 3}
		p := newNgramProposer(prompt)
		assert.Equal(t, prompt, p.seq)
		assert.Equal(t, 2, p.ngramMin)
		assert.Equal(t, 8, p.ngramMax)
		prompt[0] = 99
		assert.Equal(t, int32(1), p.seq[0], "the proposer owns its copy")
	})
	t.Run("an empty prompt", func(t *testing.T) {
		assert.Empty(t, newNgramProposer(nil).seq)
	})
}

func Test_ngramProposer_advance(t *testing.T) {
	t.Run("appends the confirmed tokens and counts acceptances", func(t *testing.T) {
		p := newNgramProposer([]int32{1, 2})
		p.advance(nil, 2, []int32{3, 4, 5}, 1, 3)
		assert.Equal(t, []int32{1, 2, 3, 4, 5}, p.seq)
		assert.Equal(t, 2, p.accepted)
	})
	t.Run("hands off after three rounds without a single accepted guess", func(t *testing.T) {
		p := newNgramProposer(nil)
		assert.False(t, p.advance(nil, 0, []int32{1}, 2, 2))
		assert.True(t, p.advance(nil, 0, []int32{1}, 3, 3))
	})
	t.Run("hands off after ten rounds below 2.3 tokens per round", func(t *testing.T) {
		p := newNgramProposer(nil)
		p.accepted = 5
		assert.False(t, p.advance(nil, 1, []int32{1, 2}, 9, 9))
		assert.True(t, p.advance(nil, 1, []int32{1, 2}, 10, 22))
		assert.False(t, p.advance(nil, 1, []int32{1, 2}, 10, 24))
	})
}

func Test_ngramProposer_observe(t *testing.T) {
	p := newNgramProposer([]int32{1})
	p.observe([]int32{2, 3})
	assert.Equal(t, []int32{1, 2, 3}, p.seq)
	assert.Zero(t, p.accepted)
}
