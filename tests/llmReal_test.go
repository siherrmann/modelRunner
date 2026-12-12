package tests

// llmReal_test.go holds the real-checkpoint checks of modalities/llm that used to sit
// in its unit suite: ragged and speculative batches on Gemma-4 E4B / Bonsai / Qwen,
// per-row images on SmolVLM and olmOCR, and the Gemma-4 E4B question-and-answer smoke
// tests. They load multi-GB checkpoints, so they run only with CODER_E2E=1 and a
// checkpoint in the repository .cache.

import (
	"context"
	"math/rand"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/spec/draftindex"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/templates"
)

// promptBrain is the BrainDrafter of the speculative checks: a draftindex over
// the prompts of the call, so `--speculative brain` has the repetitions of the
// prompts to draft from (the brain of memory/brain does the same with stored streams).
type promptBrain struct {
	ix  *draftindex.Index
	sid draftindex.SessionID
}

// newPromptBrain indexes prompts and closes the index when the test ends.
func newPromptBrain(t *testing.T, prompts ...[]int32) *promptBrain {
	t.Helper()
	ix, err := draftindex.Open(draftindex.Options{MemoryCold: true, HotCap: 1 << 20, Synchronous: true})
	require.NoError(t, err)
	t.Cleanup(func() { _ = ix.Close() })
	b := &promptBrain{ix: ix, sid: draftindex.SessionID{Tenant: "tests", ID: "prompts"}}
	for _, p := range prompts {
		ix.Ingest(b.sid.Tenant, p)
	}
	return b
}

// DraftMatch proposes the indexed continuations of the context's suffix.
func (b *promptBrain) DraftMatch(ctx []int32, budget int) (*tree.Tree, int) {
	tr, m, err := b.ix.ProposeWithMatch(context.Background(), b.sid, ctx, budget)
	if err != nil || tr.Len() == 0 {
		return nil, 0
	}
	return tr, m
}

// llmSliceAsBytes views a float32 slice as its bytes.
func llmSliceAsBytes(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func llmAsString(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

// What a batch of prompts of very different lengths gives each row must be what
// that prompt gives alone. The rows of a multi-agent workload are exactly this: a
// long orchestrator prompt next to short worker prompts. It broke in two ways that
// equal-length batches never show:
//   - Gemma-4: the KV-shared layers rotated every query by the batch's largest
//     position instead of the row's own, so a shorter row was increasingly wrong
//     the further it lay from the longest (the first token was already off);
//   - the hybrid (DeltaNet) models Bonsai and Qwen: a shorter row sat through the
//     longest row's extra prefill tiles as padding, and every padded row advanced
//     its recurrent state once more.
func TestLLMReal_RaggedBatchMatchesSingleRuns(t *testing.T) {
	requireE2E(t)
	for _, model := range []struct{ name, file string }{
		{"gemma-4-e4b", "gemma-4-E4B-it-Q4_K_M.gguf"},
		{"bonsai", "Ternary-Bonsai-2-27B-PQ2_0.gguf"},
		{"qwen", "Qwen3.8-27B-Q4_0.gguf"},
	} {
		t.Run(model.name, func(t *testing.T) {
			path := cachedModelPath(t, model.file)
			mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 2560 << 20})
			require.NoError(t, err)
			defer mr.Close()
			tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}

			// Prompt lengths about 20, 60, 20, 380 and 20 tokens: the short rows finish
			// their prefill long before the longest, in different tiles.
			var prompts [][]int32
			for i, filler := range []int{0, 4, 0, 36, 0} {
				topic := []string{"France", "Germany", "Japan", "Brazil", "Egypt"}[i]
				q := strings.Repeat("Here is some background that is not needed to answer. ", filler) + "Name the capital of " + topic + "."
				ids, err := mr.Tokenizer.Encode(tmpl.Format(q), true, true)
				require.NoError(t, err)
				p := make([]int32, len(ids))
				for j, v := range ids {
					p[j] = int32(v)
				}
				prompts = append(prompts, p)
			}

			batch, err := mr.GenerateBatched(context.Background(), prompts, cfg, 8, nil, nil, nil)
			require.NoError(t, err)
			for i, p := range prompts {
				single, err := mr.GenerateBatched(context.Background(), [][]int32{p}, cfg, 8, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, single[0], batch[i], "row %d (%d tokens) differs from the same prompt run alone", i, len(p))
			}

			// The same rows in the opposite order: which rows are still prefilling at any
			// moment changes completely (a suffix of the batch rather than a prefix),
			// the answers must not.
			rev := make([][]int32, len(prompts))
			for i := range prompts {
				rev[len(prompts)-1-i] = prompts[i]
			}
			batchRev, err := mr.GenerateBatched(context.Background(), rev, cfg, 8, nil, nil, nil)
			require.NoError(t, err)
			for i := range prompts {
				require.Equal(t, batch[i], batchRev[len(prompts)-1-i], "row %d (%d tokens) depends on the order of the batch", i, len(prompts[i]))
			}
		})
	}
}

// A hybrid (DeltaNet) model can resume a prompt only from a checkpoint of its
// recurrent state, and used to do so for a single-row call only. Several rows now
// reuse their regions in one call -- each row from its own checkpoint, while rows
// of other lengths prefill beside it -- and must answer exactly as a cold call
// does.
func TestLLMReal_HybridPrefixReuseAcrossRows(t *testing.T) {
	requireE2E(t)
	path := cachedModelPath(t, "Ternary-Bonsai-2-27B-PQ2_0.gguf")
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 2560 << 20, KVCacheSeqs: 4})
	require.NoError(t, err)
	defer mr.Close()
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
	encode := func(s string, special bool) []int32 {
		ids, err := mr.Tokenizer.Encode(s, special, special)
		require.NoError(t, err)
		out := make([]int32, len(ids))
		for i, v := range ids {
			out[i] = int32(v)
		}
		return out
	}

	// Three conversations of different lengths, longest first.
	var first [][]int32
	for i, filler := range []int{30, 8, 0} {
		topic := []string{"France", "Japan", "Brazil"}[i]
		first = append(first, encode(tmpl.Format(strings.Repeat("Here is some background that is not needed to answer. ", filler)+"Name the capital of "+topic+"."), true))
	}
	// The next turn of each: the same tokens with more appended.
	var second [][]int32
	for i, p := range first {
		more := encode(" Then name one river that flows through it, and answer in one short sentence."+strings.Repeat(" Thanks.", 10*(2-i)), false)
		second = append(second, append(append([]int32{}, p...), more...))
	}

	ctx := context.Background()
	var st llm.BatchedStats
	_, err = mr.GenerateBatched(ctx, first, cfg, 8, nil, &st, nil)
	require.NoError(t, err)
	require.Zero(t, st.CachedTokens, "a cold cache reuses nothing")

	cached, err := mr.GenerateBatched(ctx, second, cfg, 8, nil, &st, nil)
	require.NoError(t, err)
	if _, ok := mr.Gpuer.Driver.(interface{ PadRowSkip() bool }); ok {
		require.Greater(t, st.CachedTokens, 0, "every row's previous prompt is a checkpoint it can resume from")
		for i := range first {
			t.Logf("row %d: %d tokens, previous turn %d", i, len(second[i]), len(first[i]))
		}
		t.Logf("reused %d of %d prompt tokens", st.CachedTokens, st.CachedTokens+st.PrefillTokens)
	}

	mr.ReleaseKV()
	cold, err := mr.GenerateBatched(ctx, second, cfg, 8, nil, nil, nil)
	require.NoError(t, err)
	require.Equal(t, cold, cached, "resuming from checkpoints must not change what any row answers")
}

// Speculative rounds over a real model: every row answers exactly as it does
// without speculation, for brain drafts and for Jacobi windows, with rows of
// different lengths and budgets finishing at different times (so the batch also
// shrinks as it goes). On a hybrid model a rejected guess has to be taken back from
// the recurrent state, which this exercises too.
func TestLLMReal_SpeculativeRoundsMatchPlainDecoding(t *testing.T) {
	requireE2E(t)
	for _, model := range []struct{ name, file string }{
		{"gemma-4-e4b", "gemma-4-E4B-it-Q4_K_M.gguf"},
		{"bonsai", "Ternary-Bonsai-2-27B-PQ2_0.gguf"},
	} {
		t.Run(model.name, func(t *testing.T) {
			path := cachedModelPath(t, model.file)
			mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 2560 << 20})
			require.NoError(t, err)
			defer mr.Close()
			tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			var prompts [][]int32
			for _, q := range []string{
				"Repeat this sentence three times, exactly: The quick brown fox jumps over the lazy dog.",
				"Count from one to ten in words, separated by commas.",
				"List the days of the week twice in a row. " + strings.Repeat("Monday Tuesday Wednesday Thursday Friday Saturday Sunday. ", 4),
			} {
				ids, err := mr.Tokenizer.Encode(tmpl.Format(q), true, true)
				require.NoError(t, err)
				p := make([]int32, len(ids))
				for j, v := range ids {
					p[j] = int32(v)
				}
				prompts = append(prompts, p)
			}
			mr.AttachBrain(newPromptBrain(t, prompts...))
			budgets := []int{48, 20, 36}
			ctx := context.Background()
			plain, err := mr.GenerateBatched(ctx, prompts, cfg, 1, nil, nil, &llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: []string{"off"}})
			require.NoError(t, err)
			for _, spec := range [][]string{{"brain"}, {"jacobi"}, {"brain", "jacobi"}} {
				var st llm.BatchedStats
				got, err := mr.GenerateBatched(ctx, prompts, cfg, 1, nil, &st,
					&llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: spec, DraftTokens: 6, JacobiWindow: 4})
				require.NoError(t, err)
				require.Equal(t, plain, got, "speculation %v changed what a row answers", spec)
				t.Logf("%v: %d guesses, %d confirmed", spec, st.SpecDrafted, st.SpecAccepted)
				require.Greater(t, st.SpecDrafted, 0)
			}
		})
	}
}

// A real checkpoint on the CPU backend: ragged rows, rows leaving the decode
// batch at different times, and speculative rounds all give each row what it gets
// alone. Slow: billions of parameters (Gemma-4 E4B) on the CPU.
func TestLLMReal_CPURaggedRowsAndSpeculation(t *testing.T) {
	requireE2E(t)
	path := cachedModelPath(t, GEMMA_MODEL)
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 1536 << 20})
	require.NoError(t, err)
	defer mr.Close()
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
	var prompts [][]int32
	for i, filler := range []int{0, 3, 0, 8} {
		q := strings.Repeat("Here is some background that is not needed to answer. ", filler) + "Repeat this word four times: " + []string{"apple", "river", "stone", "cloud"}[i] + "."
		ids, err := mr.Tokenizer.Encode(tmpl.Format(q), true, true)
		require.NoError(t, err)
		p := make([]int32, len(ids))
		for j, v := range ids {
			p[j] = int32(v)
		}
		prompts = append(prompts, p)
	}
	budgets := []int{12, 5, 9, 12}
	ctx := context.Background()
	extras := func(spec ...string) *llm.BatchedExtras {
		return &llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets, Speculative: spec, DraftTokens: 5}
	}
	want := make([]string, len(prompts))
	for i, p := range prompts {
		out, err := mr.GenerateBatched(ctx, [][]int32{p}, cfg, 1, nil, nil, &llm.BatchedExtras{ImageTokenID: -1, RowMaxTokens: budgets[i : i+1], Speculative: []string{"off"}})
		require.NoError(t, err)
		want[i] = out[0]
	}
	mr.AttachBrain(newPromptBrain(t, prompts...))
	for _, spec := range [][]string{{"off"}, {"brain"}} {
		got, err := mr.GenerateBatched(ctx, prompts, cfg, 1, nil, nil, extras(spec...))
		require.NoError(t, err)
		require.Equal(t, want, got, "speculation %v", spec)
	}
}

// llmVisualFixture is a loaded model plus the means to build rows of image content
// without a vision tower: the embeddings an image would contribute are arbitrary
// numbers, and what matters is that each row consumes ITS OWN.
type llmVisualFixture struct {
	t        *testing.T
	mr       *llm.ModelRunner
	embDim   int
	imageTok int32
}

func newLLMVisualFixture(t *testing.T, file, imageTokName string, fallbackTok int32, platform gpuer.Platform) *llmVisualFixture {
	t.Helper()
	path := cachedModelPath(t, file)
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: platform, OffloadStorage: core.OFFLOAD_RAM, KVBudgetBytes: 1536 << 20})
	require.NoError(t, err)
	t.Cleanup(func() { mr.Close() })
	tok := fallbackTok
	if id := mr.Tokenizer.LookupToken(imageTokName); id >= 0 {
		tok = int32(id)
	}
	return &llmVisualFixture{t: t, mr: mr, embDim: int(mr.Extractor.GetModelConfig().EmbeddingDim), imageTok: tok}
}

func (f *llmVisualFixture) embeds(n int, seed int64) backend.DevicePtr {
	f.t.Helper()
	rng := rand.New(rand.NewSource(seed))
	vals := make([]float32, n*f.embDim)
	for i := range vals {
		vals[i] = (rng.Float32() - 0.5) * 0.6
	}
	d := f.mr.Gpuer.Driver
	ptr, err := d.Alloc(int64(len(vals) * 4))
	require.NoError(f.t, err)
	f.t.Cleanup(func() { d.Free(ptr) })
	require.NoError(f.t, d.MemcpyH2D(ptr, llmSliceAsBytes(vals)))
	return ptr
}

func (f *llmVisualFixture) encode(s string) []int32 {
	f.t.Helper()
	ids, err := f.mr.Tokenizer.Encode(s, false, false)
	require.NoError(f.t, err)
	out := make([]int32, len(ids))
	for i, v := range ids {
		out[i] = int32(v)
	}
	return out
}

// imagePrompt is prefix, n image placeholders, suffix.
func (f *llmVisualFixture) imagePrompt(prefix string, n int, suffix string) []int32 {
	p := f.encode(prefix)
	for i := 0; i < n; i++ {
		p = append(p, f.imageTok)
	}
	return append(p, f.encode(suffix)...)
}

// llmMropePositions is what vlm.ComputeMRoPEPositions gives a prompt with one image of
// gh x gw merged patches at the placeholder run (kept here because the vlm package
// imports this one).
func llmMropePositions(prompt []int32, imageTok int32, gh, gw int) (t, h, w []int32, delta int32) {
	t, h, w = make([]int32, len(prompt)), make([]int32, len(prompt)), make([]int32, len(prompt))
	next := int32(0)
	for i := 0; i < len(prompt); {
		if prompt[i] != imageTok {
			t[i], h[i], w[i] = next, next, next
			next++
			i++
			continue
		}
		base, k := next, 0
		for hh := 0; hh < gh; hh++ {
			for ww := 0; ww < gw; ww++ {
				t[i+k], h[i+k], w[i+k] = base, base+int32(hh), base+int32(ww)
				k++
			}
		}
		i += gh * gw
		next = base + int32(max(gh, gw))
	}
	return t, h, w, next - int32(len(prompt))
}

// run returns what the rows answer when run together, and what each answers alone.
func (f *llmVisualFixture) run(prompts [][]int32, vis []llm.RowVisual, sections [2]int) (batch, alone []string) {
	f.t.Helper()
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
	extras := func(rows []llm.RowVisual) *llm.BatchedExtras {
		return &llm.BatchedExtras{ImageTokenID: f.imageTok, RowVisual: rows, MRoPESections: sections}
	}
	var err error
	batch, err = f.mr.GenerateBatched(context.Background(), prompts, cfg, 16, nil, nil, extras(vis))
	require.NoError(f.t, err)
	for i := range prompts {
		out, err := f.mr.GenerateBatched(context.Background(), prompts[i:i+1], cfg, 16, nil, nil, extras(vis[i:i+1]))
		require.NoError(f.t, err)
		alone = append(alone, out[0])
	}
	return batch, alone
}

// Rows with images of their own -- and one without any -- run in one batch, each
// consuming its own image, and answer as they would alone. Before, a request with
// image content could only run as a batch of one.
func TestLLMReal_RowsWithTheirOwnImages(t *testing.T) {
	requireE2E(t)
	llmTestRowsWithTheirOwnImages(t, gpuer.PLATFORM_AUTO)
}

// The same on the CPU backend.
func TestLLMReal_RowsWithTheirOwnImagesOnCPU(t *testing.T) {
	requireE2E(t)
	llmTestRowsWithTheirOwnImages(t, gpuer.PLATFORM_CPU)
}

func llmTestRowsWithTheirOwnImages(t *testing.T, platform gpuer.Platform) {
	f := newLLMVisualFixture(t, "SmolVLM-256M-Instruct-Q8_0.gguf", "<image>", 100, platform)
	filler := strings.Repeat("The report lists every item in the order it was received. ", 6)
	prompts := [][]int32{
		f.imagePrompt("User: Describe this picture in detail. ", 16, " Assistant:"),
		f.imagePrompt("User: "+filler+"What is shown here? ", 16, " Assistant:"),
		f.encode("User: " + filler + "Name a color. Assistant:"),
	}
	vis := []llm.RowVisual{{Embeds: f.embeds(16, 1), NumTokens: 16}, {Embeds: f.embeds(16, 2), NumTokens: 16}, {}}

	batch, alone := f.run(prompts, vis, [2]int{})
	require.Equal(t, alone, batch, "each row answers as it does alone, with its own image")

	// The images matter: the first row with the second row image answers differently
	// (if it did not, the equality above would prove nothing about the splice).
	swapped, err := f.mr.GenerateBatched(context.Background(), prompts[:1], text.SamplingConfig{Temperature: 0, TopP: 1}, 16, nil, nil,
		&llm.BatchedExtras{ImageTokenID: f.imageTok, RowVisual: []llm.RowVisual{vis[1]}})
	require.NoError(t, err)
	require.NotEqual(t, alone[0], swapped[0], "the image content of a row must reach its answer")
}

// The same for a model with M-RoPE positions: each row has positions of its own,
// and a text-only row takes plain ones.
func TestLLMReal_RowsWithMRoPEPositions(t *testing.T) {
	requireE2E(t)
	f := newLLMVisualFixture(t, "olmocr-2-7b-1025-Q4_K_M.gguf", "<|image_pad|>", 1000, gpuer.PLATFORM_AUTO)
	filler := strings.Repeat("The report lists every item in the order it was received. ", 6)
	a := f.imagePrompt("Describe this page. ", 16, " Answer:")
	b := f.imagePrompt(filler+"What does it say? ", 15, " Answer:")
	c := f.encode(filler + "Name a color. Answer:")
	rows := func(p []int32, gh, gw int, seed int64) llm.RowVisual {
		tt, hh, ww, delta := llmMropePositions(p, f.imageTok, gh, gw)
		return llm.RowVisual{Embeds: f.embeds(gh*gw, seed), NumTokens: gh * gw, MRoPETPos: tt, MRoPEHPos: hh, MRoPEWPos: ww, MRoPEPositionDelta: delta}
	}
	vis := []llm.RowVisual{rows(a, 4, 4, 1), rows(b, 3, 5, 2), {}}

	batch, alone := f.run([][]int32{a, b, c}, vis, [2]int{16, 24})
	require.Equal(t, alone, batch, "each row answers as it does alone, with its own image and positions")
}
func TestLLMReal_Gemma4E4BDeterministicGeneration(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO})
	require.NoErrorf(t, err, "failed to load the model: %v", err)
	defer mr.Close()

	prompt := "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
	toks, errTok := mr.Tokenizer.Encode(prompt, true, true)
	require.NoErrorf(t, errTok, "tokenization failed: %v", errTok)
	expectedToks := []int32{2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236881, 106, 107, 105, 4368, 107}
	assert.Equal(t, expectedToks, toks, "prompt tokenization must match reference SentencePiece tokens exactly")

	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
	defer cancel()

	var st llm.BatchedStats
	out, errGen := mr.GenerateBatched(ctx, [][]int32{toks}, greedy, 16, nil, &st, nil)
	require.NoErrorf(t, errGen, "generation failed: %v", errGen)

	assert.GreaterOrEqual(t, st.DecodeTokens, 3, "should generate at least 3 tokens")
	assert.Contains(t, out[0], "Paris", "generated text should answer with Paris")
}

func TestLLMReal_Gemma4E4BZeroEchoGeneration(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO})
	require.NoErrorf(t, err, "failed to load the model: %v", err)
	defer mr.Close()

	tests := []struct {
		name       string
		prompt     string
		wantPhrase string
	}{
		{
			name:       "CapitalOfFrance",
			prompt:     "What is the capital of France?",
			wantPhrase: "Paris",
		},
		{
			name:       "CapitalOfFranceDirect",
			prompt:     "Which city is the capital of France?",
			wantPhrase: "Paris",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			defer cancel()

			res, errGen := completeOne(ctx, mr, tc.prompt, llm.CompletionOptions{Config: greedy, MaxTokens: 16}, nil)
			require.NoError(t, errGen)

			assert.Contains(t, res, tc.wantPhrase, "generation output must answer the prompt")
			assert.False(t, strings.HasPrefix(res, "What is"), "generation must not echo prompt")
			assert.False(t, strings.HasPrefix(res, "and"), "generation must not echo prompt continuation")
			assert.False(t, strings.HasPrefix(res, "?"), "generation must not start with question punctuation")
		})
	}
}

func TestLLMReal_Gemma4E4BBackToBackCompletions(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, "gemma-4-E4B-it-Q4_K_M.gguf")

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO})
	require.NoError(t, err)
	defer mr.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	qoss := []backend.GPUQoS{backend.QO_S_HIGH, backend.QO_S_DEFAULT, backend.QO_S_BACKGROUND}
	for cycle := 0; cycle < 3; cycle++ {
		output, errGen := completeOne(ctx, mr, "What is the capital of France?", llm.CompletionOptions{Config: greedy, MaxTokens: 8}, nil)
		require.NoError(t, errGen)
		assert.NotEmpty(t, output)
		mr.Gpuer.Driver.SetQoS(qoss[cycle%len(qoss)])
	}
}
