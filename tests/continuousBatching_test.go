package tests

// continuousBatching_test.go: S2 (baseline/S2-design.md). Continuous batching must give every request
// exactly the tokens it gets in a call of its own, whichever slot it lands in, whoever shares the
// batch and wherever in somebody else's decode it enters.
//
// Needs a real GPU and checkpoints; CODER_E2E=1. Models: gemma, smolvlm and bonsai, each from the .cache
// folder, skipped when missing.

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

// s2Model returns the .cache checkpoint of the model key and skips the calling test when it is missing.
func s2Model(t *testing.T, key string) string {
	t.Helper()
	requireE2E(t)
	return cachedModelPath(t, map[string]string{
		"gemma":   GEMMA_MODEL,
		"smolvlm": "SmolVLM-256M-Instruct-Q8_0.gguf",
		"bonsai":  "Ternary-Bonsai-2-27B-PQ2_0.gguf",
	}[key])
}

func s2Runner(t *testing.T, path string, kvBudget int64) *llm.ModelRunner {
	t.Helper()
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{
		Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, KVBudgetBytes: kvBudget,
	})
	require.NoError(t, err)
	t.Cleanup(func() { mr.Close() })
	return mr
}

func s2Encode(t *testing.T, mr *llm.ModelRunner, prompt string) []int32 {
	t.Helper()
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	enc, err := mr.Tokenizer.Encode(tmpl.Format(prompt), true, true)
	require.NoError(t, err)
	return enc
}

const s2Instruction = "Read the passage and list the facts it states as triples, one per line, in the form subject | predicate | object. " +
	"Use only words from the passage. If the passage states no fact, answer NONE. Keep negations and conditions inside the predicate. " +
	"Example: The cat sat on the mat. -> cat | sat on | mat\nPassage: "

var s2Atoms = []string{
	"Water boils at 100 degrees Celsius at sea level.",
	"The committee approved the budget after a long debate about the funding of the new library and the opening hours of the old one, which many residents had criticised.",
	"Rust has no garbage collector.",
	"A contract is void if one party was a minor and the guardian did not consent, unless the contract only gave the minor a legal advantage.",
	"Paris is the capital of France.",
	"The prompt-lookup index is updated after every accepted token, so the next draft can already use the newest text, but only if the dispatch has finished.",
	"Marie Curie won two Nobel prizes.",
	"The server restarts nightly at 03:00 and drops all idle connections that were opened more than twelve hours earlier.",
	"Gemma is a family of open models.",
	"If the lender does not return the pledged item within the agreed period the borrower may demand compensation.",
}

// s2Requests builds N requests of mixed prompt lengths and budgets.
func s2Requests(t *testing.T, mr *llm.ModelRunner, n int) (prompts [][]int32, budgets []int) {
	t.Helper()
	budgetCycle := []int{7, 21, 3, 30, 12, 5, 26, 16, 9, 24, 1, 18}
	for i := 0; i < n; i++ {
		atom := s2Atoms[i%len(s2Atoms)]
		if i >= len(s2Atoms) {
			atom = fmt.Sprintf("%s (case %d) %s", atom, i, atom[:len(atom)/2])
		}
		prompts = append(prompts, s2Encode(t, mr, s2Instruction+atom))
		budgets = append(budgets, budgetCycle[i%len(budgetCycle)])
	}
	return prompts, budgets
}

type s2Out struct {
	text      string
	truncated bool
}

func s2Alone(t *testing.T, mr *llm.ModelRunner, p []int32, cfg text.SamplingConfig, budget int) s2Out {
	t.Helper()
	var st llm.BatchedStats
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	out, err := mr.GenerateBatched(ctx, [][]int32{p}, cfg, budget, nil, &st, &llm.BatchedExtras{ImageTokenID: -1})
	require.NoError(t, err)
	return s2Out{out[0], st.Truncated[0]}
}

func s2Continuous(t *testing.T, mr *llm.ModelRunner, prompts [][]int32, cfgs []text.SamplingConfig, budgets []int, slots int) ([]s2Out, llm.BatchedStats, []string) {
	t.Helper()
	var st llm.BatchedStats
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Second)
	defer cancel()
	keys := make([]int, len(prompts)) // every request samples with the stream key a call of its own has (0)
	streamed := make([]strings.Builder, len(prompts))
	var doneOrder []string
	ex := &llm.BatchedExtras{ImageTokenID: -1, Slots: slots, RowKeys: keys, RowMaxTokens: budgets, RowConfigs: cfgs,
		OnRowDone: func(req int, text string, trunc bool) { doneOrder = append(doneOrder, fmt.Sprintf("%d", req)) }}
	out, err := mr.GenerateBatched(ctx, prompts, cfgs[0], slices_max(budgets), func(seq int, s string) { streamed[seq].WriteString(s) }, &st, ex)
	require.NoError(t, err)
	res := make([]s2Out, len(prompts))
	for i := range res {
		res[i] = s2Out{out[i], st.Truncated[i]}
		require.Equal(t, out[i], streamed[i].String(), "request %d: streamed text == result", i)
	}
	return res, st, doneOrder
}

func slices_max(v []int) int {
	m := 0
	for _, x := range v {
		m = max(m, x)
	}
	return m
}

func s2Exact(t *testing.T, key string, kvBudget int64) {
	path := s2Model(t, key)
	mr := s2Runner(t, path, kvBudget)
	const n = 12
	prompts, budgets := s2Requests(t, mr, n)
	greedy := text.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0}
	sampled := text.SamplingConfig{Temperature: 0.8, TopP: 0.9, TopK: 40, RepetitionPenalty: 1.1, Seed: 12345}
	mk := func(c text.SamplingConfig) []text.SamplingConfig {
		out := make([]text.SamplingConfig, n)
		for i := range out {
			out[i] = c
		}
		return out
	}
	// a mix: every third request samples, the rest are greedy
	mixed := mk(greedy)
	for i := 0; i < n; i += 3 {
		mixed[i] = sampled
	}
	for _, tc := range []struct {
		name string
		cfgs []text.SamplingConfig
	}{{"greedy", mk(greedy)}, {"mixed_sampling", mixed}} {
		alone := make([]s2Out, n)
		for i := range prompts {
			alone[i] = s2Alone(t, mr, prompts[i], tc.cfgs[i], budgets[i])
		}
		for _, slots := range []int{1, 3, 4, 7} {
			t.Run(fmt.Sprintf("%s/slots=%d", tc.name, slots), func(t *testing.T) {
				got, st, order := s2Continuous(t, mr, prompts, tc.cfgs, budgets, slots)
				for i := range got {
					require.Equalf(t, alone[i].text, got[i].text, "request %d (prompt %d tokens, budget %d)", i, len(prompts[i]), budgets[i])
					require.Equalf(t, alone[i].truncated, got[i].truncated, "request %d truncated", i)
				}
				t.Logf("%s slots=%d: refills=%d shared=%d steps=%d occupancy=%.2f done order=%v", key, slots, st.Refills, st.SharedPrefix,
					st.DecodeSteps, float64(st.DecodeRowSteps)/float64(max(1, st.DecodeSteps*slots)), order)
				require.Equal(t, n-slots, st.Refills)
			})
		}
	}
}

func TestContinuousBatching_ExactGemma(t *testing.T)   { s2Exact(t, "gemma", 3<<30) }
func TestContinuousBatching_ExactSmolVLM(t *testing.T) { s2Exact(t, "smolvlm", 2<<30) }
func TestContinuousBatching_ExactBonsai(t *testing.T)  { s2Exact(t, "bonsai", 1<<30) }
