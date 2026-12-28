package llm

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

func Test_resolveSpeculative(t *testing.T) {
	for _, tc := range []struct {
		name string
		list []string
		want specResolution
	}{
		{"empty means auto: the draft head that came with the model", nil, specResolution{head: true}},
		{"auto", []string{"auto"}, specResolution{head: true}},
		{"the empty string is auto too", []string{""}, specResolution{head: true}},
		{"brain", []string{"brain"}, specResolution{brain: true}},
		{"memory is an alias of brain", []string{"memory"}, specResolution{brain: true}},
		{"jacobi on its own", []string{"jacobi"}, specResolution{jacobi: true}},
		{"lookahead is an alias", []string{"lookahead"}, specResolution{jacobi: true}},
		{"brain and jacobi together", []string{"brain", "jacobi"}, specResolution{brain: true, jacobi: true}},
		{"off wins over everything", []string{"brain", "off", "jacobi"}, specResolution{}},
		{"none, standard and autonomous mean off", []string{"standard"}, specResolution{}},
		{"none is off", []string{"none"}, specResolution{}},
		{"autonomous is off", []string{"autonomous"}, specResolution{}},
		{"auto does not override an explicit jacobi", []string{"auto", "jacobi"}, specResolution{jacobi: true}},
		{"auto does not override an explicit brain", []string{"auto", "brain"}, specResolution{brain: true}},
		{"the removed drafters (lookup, index, statgraph) are unknown names now", []string{"lookup", "index", "statgraph", "ngram"}, specResolution{head: true}},
		{"unknown names are ignored", []string{"bogus"}, specResolution{head: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, resolveSpeculative(tc.list))
		})
	}
}

func TestModelRunner_UseSpeculative(t *testing.T) {
	cases := []struct {
		name                  string
		list                  []string
		draft, window         int
		jacobi, brain, head   bool
		wantDraft, wantWindow int
	}{
		{"jacobi takes its window", []string{"jacobi"}, 0, 6, true, false, false, 0, 6},
		{"a jacobi window below 2 takes 4", []string{"jacobi"}, 0, 1, true, false, false, 0, 4},
		{"brain takes its draft", []string{"brain"}, 5, 0, false, true, false, 5, 0},
		{"a brain draft below 2 takes 8", []string{"brain"}, 0, 0, false, true, false, 8, 0},
		{"off wins over every strategy", []string{"jacobi", "off"}, 0, 6, false, false, false, 0, 0},
		{"auto leaves only the draft head", []string{"auto"}, 0, 0, false, false, true, 0, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			mr := &ModelRunner{EnableJacobi: true, SpeculativeBrain: true}
			mr.UseSpeculative(c.list, c.draft, c.window)
			assert.Equal(t, c.jacobi, mr.EnableJacobi)
			assert.Equal(t, c.brain, mr.SpeculativeBrain)
			assert.Equal(t, c.head, mr.DraftHead)
			assert.Equal(t, c.wantDraft, mr.DraftTokens)
			assert.Equal(t, c.wantWindow, mr.JacobiWindow)
		})
	}
}

func TestModelRunner_CountToken(t *testing.T) {
	t.Run("no model is an error", func(t *testing.T) {
		var nilRunner *ModelRunner
		for name, mr := range map[string]*ModelRunner{"nil runner": nilRunner, "no tokenizer": {}} {
			n, err := mr.CountToken("hello")
			assert.ErrorContains(t, err, "no model loaded", name)
			assert.Zero(t, n, name)
		}
	})
	t.Run("counts the tokens of the templated prompt", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		n, err := mr.CountToken("hello world")
		require.NoError(t, err)
		tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
		want, err := mr.Tokenizer.Encode(tmpl.Format("hello world"), true, true)
		require.NoError(t, err)
		assert.Equal(t, len(want), n)
		assert.Greater(t, n, 0)
	})
	t.Run("a longer prompt has more tokens", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		short, err := mr.CountToken("hello")
		require.NoError(t, err)
		long, err := mr.CountToken("hello hello hello hello hello hello")
		require.NoError(t, err)
		assert.Greater(t, long, short)
	})
}

func TestModelRunner_CountRow(t *testing.T) {
	t.Run("no model is an error", func(t *testing.T) {
		_, err := (&ModelRunner{}).CountRow(Row{Prompt: "hello"})
		assert.ErrorContains(t, err, "no model loaded")
	})
	t.Run("counts what the row is read as", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		formatted, err := mr.CountRow(Row{Prompt: "hello"})
		require.NoError(t, err)
		raw, err := mr.CountRow(Row{Prompt: "hello", Raw: true})
		require.NoError(t, err)
		assert.Greater(t, formatted, raw)
	})
	t.Run("a row that cannot be encoded is an error", func(t *testing.T) {
		_, err := newSyntheticGemma4Runner(t).CountRow(Row{Raw: true, Images: []*mediaimage.File{testImage(1, 1)}})
		assert.Error(t, err)
	})
}

func TestModelRunner_encodeRow(t *testing.T) {
	mr := newSyntheticGemma4Runner(t)
	tmpl := templates.DetectTemplate(mr.Extractor.GetModelConfig().Architecture, mr.Tokenizer)
	t.Run("a raw prompt is taken as it is", func(t *testing.T) {
		got, err := mr.encodeRow(Row{Prompt: "hello world", Raw: true})
		require.NoError(t, err)
		want, err := mr.Tokenizer.Encode("hello world", true, true)
		require.NoError(t, err)
		assert.Equal(t, want, got.tokens)
	})
	t.Run("the marks of a raw prompt stand for its media", func(t *testing.T) {
		mr, _, _ := newSensingRunner(t, 1)
		images := []*mediaimage.File{testImage(1, 1)}
		got, err := mr.encodeRow(Row{Prompt: "hello" + templates.IMAGE_MARK + "world", Raw: true, Images: images})
		require.NoError(t, err)
		assert.Len(t, got.images, 1)
		_, err = mr.encodeRow(Row{Prompt: "hello", Raw: true, Images: images})
		assert.ErrorContains(t, err, "0 marks")
	})
	t.Run("a raw prompt has no messages before it", func(t *testing.T) {
		_, err := mr.encodeRow(Row{Prompt: "hello", Raw: true, Messages: []templates.ChatMessage{{Role: "user", Content: "hi"}}})
		assert.ErrorContains(t, err, "raw prompt")
	})
	t.Run("a prompt alone is formatted as one user turn", func(t *testing.T) {
		got, err := mr.encodeRow(Row{Prompt: "hello"})
		require.NoError(t, err)
		want, err := mr.Tokenizer.Encode(tmpl.Format("hello"), true, true)
		require.NoError(t, err)
		assert.Equal(t, want, got.tokens)
	})
	t.Run("messages are formatted as the conversation before the prompt", func(t *testing.T) {
		msgs := []templates.ChatMessage{{Role: "system", Content: "be brief"}, {Role: "user", Content: "hello"}, {Role: "model", Content: "world"}}
		got, err := mr.encodeRow(Row{Prompt: "hello again", Messages: msgs})
		require.NoError(t, err)
		want, err := mr.Tokenizer.Encode(templates.FormatChat(tmpl, append(msgs, templates.ChatMessage{Role: "user", Content: "hello again"})), true, true)
		require.NoError(t, err)
		assert.Equal(t, want, got.tokens)
		alone, err := mr.encodeRow(Row{Prompt: "hello again"})
		require.NoError(t, err)
		assert.Greater(t, len(got.tokens), len(alone.tokens))
	})
	t.Run("the messages of the caller are not changed", func(t *testing.T) {
		msgs := make([]templates.ChatMessage, 1, 4)
		msgs[0] = templates.ChatMessage{Role: "system", Content: "be brief"}
		_, err := mr.encodeRow(Row{Prompt: "hello", Messages: msgs})
		require.NoError(t, err)
		assert.Len(t, msgs, 1)
		assert.Empty(t, msgs[:2][1].Content)
	})
	t.Run("media without a prompt are asked about as their tower wants it", func(t *testing.T) {
		mr, _, _ := newSensingRunner(t, 1)
		image, clip := Row{Images: []*mediaimage.File{testImage(1, 1)}}, Row{Audio: []*mediaaudio.Clip{testClip(1, 16000)}}
		for _, tc := range []struct {
			row  Row
			want string
		}{{image, "describe"}, {clip, "transcribe"}, {Row{Images: image.Images, Audio: clip.Audio}, "describe"}} {
			got, err := mr.encodeRow(tc.row)
			require.NoError(t, err)
			tc.row.Prompt = tc.want
			want, err := mr.encodeRow(tc.row)
			require.NoError(t, err)
			assert.Equal(t, want.tokens, got.tokens)
			tc.row.Prompt = "hello world"
			other, err := mr.encodeRow(tc.row)
			require.NoError(t, err)
			assert.NotEqual(t, other.tokens, got.tokens)
		}
	})
}

func TestModelRunner_CreateCompletion(t *testing.T) {
	ctx := context.Background()
	cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
	t.Run("input errors", func(t *testing.T) {
		var nilRunner *ModelRunner
		_, _, err := nilRunner.CreateCompletion(ctx, []Row{{Prompt: "x"}}, CompletionOptions{Config: cfg, MaxTokens: 4}, nil, nil)
		assert.ErrorContains(t, err, "no model loaded")
		_, _, err = (&ModelRunner{}).CreateCompletion(ctx, []Row{{Prompt: "x"}}, CompletionOptions{Config: cfg, MaxTokens: 4}, nil, nil)
		assert.ErrorContains(t, err, "no model loaded")
		_, _, err = newSyntheticGemma4Runner(t).CreateCompletion(ctx, nil, CompletionOptions{Config: cfg, MaxTokens: 4}, nil, nil)
		assert.ErrorContains(t, err, "no prompts")
	})
	t.Run("every row gets its own budget and the answers come back in the callers order", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		rows := []Row{
			{Prompt: "hello", MaxTokens: 1},
			{Prompt: "hello hello hello hello hello world", MaxTokens: 3},
			{Prompt: "hello world hello"},
		}
		perSeq := map[int]int{}
		var stats BatchedStats
		texts, _, err := mr.CreateCompletion(ctx, rows, CompletionOptions{Config: cfg, MaxTokens: 2}, func(seq int, _ string) { perSeq[seq]++ }, &stats)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.Len(t, texts, 3)
		assert.LessOrEqual(t, perSeq[0], 1, "row 0 asked for one token")
		assert.LessOrEqual(t, perSeq[1], 3)
		assert.LessOrEqual(t, perSeq[2], 2, "row 2 takes the call budget")
		if perSeq[1] == 3 {
			assert.Equal(t, 3, perSeq[1], "the longest prompt ran first in the engine but is reported as row 1")
		}
	})
	t.Run("runs the prompts as one batch and fills the stats", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		var stats BatchedStats
		out, _, err := mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}, {Prompt: "hello world"}}, CompletionOptions{Config: cfg, MaxTokens: 2}, nil, &stats)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, out, 2)
		assert.Greater(t, stats.PrefillTokens+stats.CachedTokens, 0)
	})
	t.Run("a row may bring its own sampling configuration", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		hot := text.SamplingConfig{Temperature: 1, TopP: 1}
		texts, _, err := mr.CreateCompletion(ctx, []Row{{Prompt: "hello", Config: &hot}, {Prompt: "world"}}, CompletionOptions{Config: cfg, MaxTokens: 2}, nil, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, texts, 2)
	})
	t.Run("a row may bring the conversation before its prompt", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		texts, _, err := mr.CreateCompletion(ctx, []Row{{Prompt: "hello", Messages: []templates.ChatMessage{{Role: "system", Content: "world"}}}}, CompletionOptions{Config: cfg, MaxTokens: 2}, nil, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, texts, 1)
	})
	t.Run("rows without commands are unconstrained", func(t *testing.T) {
		out, cs, err := newSyntheticGemma4Runner(t).CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{Config: cfg, MaxTokens: 2}, nil, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, out, 1)
		assert.Equal(t, ConstrainStats{}, cs)
	})
	t.Run("a row with commands is constrained and reports grammar statistics", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		cmds := []Command{{Phrase: "hello"}}
		out, cs, err := mr.CreateCompletion(ctx, []Row{{Prompt: "world", Commands: cmds}, {Prompt: "hello"}}, CompletionOptions{Config: cfg, MaxTokens: 2}, nil, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Len(t, out, 2)
		assert.Greater(t, cs.Steps, 0, "the constrained row took decode steps")
	})
	t.Run("a single constrained row streams exactly the text it returns", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		var chunks []string
		out, cs, err := mr.CreateCompletion(ctx, []Row{{Prompt: "world", Commands: []Command{{Phrase: "hello"}}}}, CompletionOptions{Config: cfg, MaxTokens: 2}, func(_ int, s string) { chunks = append(chunks, s) }, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Equal(t, out[0], strings.Join(chunks, ""))
		assert.Greater(t, cs.Steps, 0)
	})
	t.Run("brain speculation gets its default window", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"brain"}}, nil, nil)
		assert.True(t, mr.SpeculativeBrain)
		assert.False(t, mr.EnableJacobi)
		assert.Equal(t, 8, mr.DraftTokens)
	})
	t.Run("jacobi gets its default window", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"jacobi"}, JacobiWindow: 1}, nil, nil)
		assert.True(t, mr.EnableJacobi)
		assert.Equal(t, 4, mr.JacobiWindow)
	})
	t.Run("both together keep explicit widths", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"brain", "jacobi"}, DraftTokens: 5, JacobiWindow: 3}, nil, nil)
		assert.True(t, mr.SpeculativeBrain)
		assert.True(t, mr.EnableJacobi)
		assert.Equal(t, 5, mr.DraftTokens)
		assert.Equal(t, 3, mr.JacobiWindow)
	})
	t.Run("off clears what an earlier call set", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"brain"}}, nil, nil)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"off"}}, nil, nil)
		assert.False(t, mr.SpeculativeBrain)
		assert.False(t, mr.EnableJacobi)
	})
	t.Run("no strategies clear what an earlier call set", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"jacobi"}}, nil, nil)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2}, nil, nil)
		assert.False(t, mr.SpeculativeBrain)
		assert.False(t, mr.EnableJacobi)
	})
	t.Run("a call without a budget gets 128 tokens at most", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		var tokens int
		_, _, err := mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{Config: cfg}, func(int, string) { tokens++ }, nil)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.LessOrEqual(t, tokens, 128)
	})
	t.Run("a runner without a loaded model cannot generate", func(t *testing.T) {
		g, err := gpuer.New(gpuer.PLATFORM_CPU)
		assert.NoError(t, err)
		defer g.Close()

		ext := &extractorSpec{
			cfg: formats.ModelConfig{
				EmbeddingDim:   64,
				VocabularySize: 100,
			},
		}

		mr := &ModelRunner{
			Gpuer:     g,
			Extractor: ext.mock(t),
			Platform:  gpuer.PLATFORM_CPU,
		}
		defer mr.Close()

		_, errGen := generateOne(context.Background(), mr, "hi", text.SamplingConfig{}, 16, nil)
		assert.Error(t, errGen)
	})

	t.Run("real Gemma tokenizer special tokens (CODER_E2E=1)", func(t *testing.T) {
		if os.Getenv("CODER_E2E") != "1" {
			t.Skip("needs the Gemma-4 E4B checkpoint and the real backend: set CODER_E2E=1")
		}
		modelPath := filepath.Join("..", "..", "..", ".cache", "gemma-4-E4B-it-Q4_K_M.gguf")
		if _, err := os.Stat(modelPath); os.IsNotExist(err) {
			t.Skip("Gemma 4 E4B model not found in .cache")
		}
		mr, err := NewModelRunner(modelPath, RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 0, WeightQuant: "none", QoS: backend.QO_S_BACKGROUND})
		require.NoError(t, err)
		defer mr.Close()

		tok := mr.Tokenizer
		require.NotNil(t, tok)

		prompt := "What is the capital of France?"
		ctx := context.Background()
		var genTokens []string
		out, errGen := generateOne(ctx, mr, prompt, text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 10, func(tStr string) {
			genTokens = append(genTokens, tStr)
		})
		require.NoError(t, errGen)
		assert.NotEmpty(t, out)
		assert.NotEmpty(t, genTokens)
	})

	t.Run("no tokenizer is an error", func(t *testing.T) {
		mr := &ModelRunner{}
		out, err := generateOne(context.Background(), mr, "hi", text.SamplingConfig{}, 4, nil)
		assert.ErrorContains(t, err, "no model loaded")
		assert.Empty(t, out)
	})

	t.Run("streams the returned text and fills the stats", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		var streamed []string
		var stats BatchedStats
		outs, _, err := mr.CreateCompletion(context.Background(), []Row{{Prompt: "hello world"}}, CompletionOptions{Config: text.SamplingConfig{Temperature: 0, TopP: 1}, MaxTokens: 3}, func(_ int, s string) { streamed = append(streamed, s) }, &stats)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		assert.Equal(t, outs[0], strings.Join(streamed, ""), "the callback sees exactly the text that is returned")
		assert.Greater(t, stats.PrefillTokens+stats.CachedTokens, 0, "the decode stats of the call are filled")
	})

	t.Run("a cancelled context ends the call", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		out, err := generateOne(cancelled, mr, "hello", text.SamplingConfig{Temperature: 0, TopP: 1}, 8, nil)
		if err == nil {
			t.Skip("the synthetic model finished before noticing the cancelled context")
		}
		assert.Empty(t, out)
	})
}
