package completion

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// lm is the model every command of these tests loads.
var lm = &model.Model{Kind: model.KIND_COMPLETION, Path: "./lm.gguf"}

// answering is a mock API on which lm loads as "lm" and every completion set
// that matches want is answered with "re: " and its prompt, emitted in two
// tokens per item.
func answering(t *testing.T, load *model.Model, want any) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, load).Return(&model.Model{ID: "lm"}, nil)
	api.EXPECT().CreateCompletion(mock.Anything, want, mock.Anything).
		RunAndReturn(func(_ context.Context, c *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error) {
			out := *c
			out.Items = append([]model.Completion(nil), c.Items...)
			for i := range out.Items {
				if emit != nil {
					emit(model.Token{Item: i, Text: "re: "})
					emit(model.Token{Item: i, Text: c.Items[i].Prompt})
				}
				out.Items[i].Text = "re: " + c.Items[i].Prompt
			}
			out.Stats = model.CompletionStats{PromptTokens: 10 * len(c.Items), CachedTokens: 2, OutputTokens: 4 * len(c.Items), Prefill: time.Second, Decode: 2 * time.Second}
			return &out, nil
		})
	return api
}

func TestSet_String(t *testing.T) {
	t.Run("the answer of one prompt", func(t *testing.T) {
		assert.Equal(t, "hi", (&Set{CompletionSet: model.CompletionSet{Items: []model.Completion{{Text: "hi"}}}}).String())
	})
	t.Run("every answer under its item number", func(t *testing.T) {
		s := &Set{CompletionSet: model.CompletionSet{Items: []model.Completion{{Text: "a"}, {Text: "b"}}}}
		assert.Equal(t, "[0] a\n\n[1] b\n", s.String())
	})
	t.Run("only the line break once it was streamed", func(t *testing.T) {
		assert.Equal(t, "\n", (&Set{CompletionSet: model.CompletionSet{Items: []model.Completion{{Text: "hi"}}}, streamed: true}).String())
	})
}

func TestSamplingFlags(t *testing.T) {
	t.Run("every field has its flag", func(t *testing.T) {
		var s model.Sampling
		f := pflag.NewFlagSet("t", pflag.ContinueOnError)
		SamplingFlags(f, &s)
		require.NoError(t, f.Parse([]string{"--temperature", "0.5", "--top-k", "4", "--top-p", "0.9", "--min-p", "0.1",
			"--repetition-penalty", "1.1", "--frequency-penalty", "0.2", "--presence-penalty", "0.3", "--seed", "7"}))
		assert.Equal(t, model.Sampling{Temperature: 0.5, TopK: 4, TopP: 0.9, MinP: 0.1, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7}, s)
	})
	t.Run("the values held are the defaults", func(t *testing.T) {
		s := model.Sampling{Temperature: 0.7}
		f := pflag.NewFlagSet("t", pflag.ContinueOnError)
		SamplingFlags(f, &s)
		require.NoError(t, f.Parse(nil))
		assert.Equal(t, float32(0.7), s.Temperature)
		assert.Equal(t, "0.7", f.Lookup("temperature").DefValue)
	})
}

func TestSpeculativeFlags(t *testing.T) {
	t.Run("the strategies and their windows", func(t *testing.T) {
		var c model.CompletionSet
		f := pflag.NewFlagSet("t", pflag.ContinueOnError)
		SpeculativeFlags(f, &c)
		require.NoError(t, f.Parse([]string{"--speculative", "brain,jacobi", "--draft-tokens", "6", "--jacobi-window", "3"}))
		assert.Equal(t, []string{"brain", "jacobi"}, c.Speculative)
		assert.Equal(t, 6, c.DraftTokens)
		assert.Equal(t, 3, c.JacobiWindow)
	})
}

func TestSampled(t *testing.T) {
	t.Run("the zero value is greedy decoding", func(t *testing.T) {
		assert.Nil(t, Sampled(model.Sampling{}))
	})
	t.Run("anything set is kept", func(t *testing.T) {
		assert.Equal(t, &model.Sampling{TopK: 3}, Sampled(model.Sampling{TopK: 3}))
	})
}

func TestResource(t *testing.T) {
	t.Run("create and bench completion", func(t *testing.T) {
		cmds := Resource(cli.New(nil, nil, nil))
		require.Len(t, cmds, 2)
		assert.Equal(t, cli.Create, cmds[0].Verb)
		assert.Equal(t, cli.Bench, cmds[1].Verb)
	})
}

func Test_create(t *testing.T) {
	one := &model.CompletionSet{Model: "lm", Items: []model.Completion{{Prompt: "hi"}}}

	t.Run("streams one prompt with -o table", func(t *testing.T) {
		out, _, err := clitest.Run(t, answering(t, lm, one), Resource, "", "create", "completion", "--model", "./lm.gguf", "--prompt", "hi")
		require.NoError(t, err)
		assert.Equal(t, "re: hi\n", out)
	})

	t.Run("several prompts are one batch, printed under their item numbers", func(t *testing.T) {
		want := &model.CompletionSet{Model: "lm", Items: []model.Completion{{Prompt: "a"}, {Prompt: "b"}}}
		out, _, err := clitest.Run(t, answering(t, lm, want), Resource, "", "create", "completion", "-m", "./lm.gguf", "-t", "a", "-t", "b")
		require.NoError(t, err)
		assert.Equal(t, "[0] re: a\n\n[1] re: b\n", out)
	})

	t.Run("every flag reaches the load and the call, -o json prints the set once", func(t *testing.T) {
		load := &model.Model{Kind: model.KIND_COMPLETION, Path: "./vlm.gguf", Projector: "./mmproj.gguf", KVQuant: "q4_0", ContextLength: 2048}
		want := &model.CompletionSet{
			Model: "lm", System: "be brief", User: "alice", MaxTokens: 32,
			Sampling:    &model.Sampling{Temperature: 0.5, TopP: 0.9, Seed: 3},
			Speculative: []string{"brain"}, DraftTokens: 6,
			Items: []model.Completion{{Prompt: "what is this?", Images: []string{"cat.png"}, Audio: "a.wav"}},
		}
		out, _, err := clitest.Run(t, answering(t, load, want), Resource, "",
			"create", "completion", "-m", "./vlm.gguf", "--projector", "./mmproj.gguf", "-k", "q4_0", "--context-length", "2048",
			"--prompt", "what is this?", "--image", "cat.png", "--audio", "a.wav", "--system", "be brief", "--user", "alice",
			"-n", "32", "--temperature", "0.5", "--top-p", "0.9", "--seed", "3", "--speculative", "brain", "--draft-tokens", "6", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"text": "re: what is this?"`)
		assert.Contains(t, out, `"outputTokens": 4`)
		assert.NotContains(t, out, "re: \n")
	})

	t.Run("media need no prompt", func(t *testing.T) {
		want := &model.CompletionSet{Model: "lm", Items: []model.Completion{{Images: []string{"a.png", "b.png"}}}}
		out, _, err := clitest.Run(t, answering(t, lm, want), Resource, "", "create", "completion", "-m", "./lm.gguf", "--image", "a.png", "--image", "b.png")
		require.NoError(t, err)
		assert.Equal(t, "re: \n", out)
	})

	t.Run("--stdin reads the prompt", func(t *testing.T) {
		want := &model.CompletionSet{Model: "lm", Items: []model.Completion{{Prompt: "from stdin"}}}
		out, _, err := clitest.Run(t, answering(t, lm, want), Resource, "from stdin", "create", "completion", "-m", "./lm.gguf", "--stdin")
		require.NoError(t, err)
		assert.Equal(t, "re: from stdin\n", out)
	})

	t.Run("-o id is refused: a completion has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, answering(t, lm, one), Resource, "", "create", "completion", "-m", "./lm.gguf", "-t", "hi", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("a prompt is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "completion", "-m", "./lm.gguf")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("--model is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "completion", "-t", "hi")
		assert.ErrorContains(t, err, "model")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "completion", "-m", "./lm.gguf", "-t", "hi")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "completion", "-m", "./lm.gguf", "-t", "hi")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_benchPrompt(t *testing.T) {
	t.Run("about four characters a token", func(t *testing.T) {
		for _, n := range []int{16, 96, 384} {
			p := benchPrompt("[1.0]", n)
			assert.GreaterOrEqual(t, len(p), 4*n)
			assert.Less(t, len(p), 4*n+130)
		}
	})
	t.Run("prompts of different tags share no prefix", func(t *testing.T) {
		a, b := benchPrompt("[1.0]", 16), benchPrompt("[2.0]", 16)
		assert.True(t, strings.HasPrefix(a, "[1.0] "))
		assert.NotEqual(t, a[:3], b[:3])
	})
}

func TestBench_Columns(t *testing.T) {
	t.Run("one column per measure", func(t *testing.T) {
		assert.Len(t, Bench{}.Columns(), 7)
	})
}

func TestBench_Rows(t *testing.T) {
	t.Run("the throughput per batch and per sequence", func(t *testing.T) {
		rows := Bench{{Prompt: "short", Batch: 2, PromptTokens: 20, PrefillTokS: 100, DecodeTokS: 50}}.Rows()
		assert.Equal(t, [][]string{{"short", "2", "20", "100.0", "50.0", "25.0", "-"}}, rows)
	})
	t.Run("the resident memory where it was measured", func(t *testing.T) {
		rows := Bench{{Batch: 1, ResidentMB: 512.4}}.Rows()
		assert.Equal(t, "512", rows[0][6])
	})
}

func Test_perSecond(t *testing.T) {
	t.Run("tokens over seconds", func(t *testing.T) {
		assert.Equal(t, 5.0, perSecond(10, 2))
	})
	t.Run("no time is 0", func(t *testing.T) {
		assert.Zero(t, perSecond(10, 0))
	})
}

func Test_bench(t *testing.T) {
	t.Run("measures every length and batch size, loaded for the largest batch", func(t *testing.T) {
		load := &model.Model{Kind: model.KIND_COMPLETION, Path: "./lm.gguf", MaxBatch: 3}
		out, _, err := clitest.Run(t, answering(t, load, mock.Anything), Resource, "",
			"bench", "completion", "-m", "./lm.gguf", "--batches", "1,3", "-n", "16", "--warm=false")
		require.NoError(t, err)
		assert.Contains(t, out, "PROMPT")
		assert.Contains(t, out, "short")
		assert.Contains(t, out, "medium")
		assert.Contains(t, out, "long")
	})

	t.Run("the warm-up runs first, -o json prints the measurements", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		var budgets []int
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).
			RunAndReturn(func(_ context.Context, c *model.CompletionSet, _ func(model.Token)) (*model.CompletionSet, error) {
				budgets = append(budgets, c.MaxTokens)
				assert.Equal(t, []string{model.SPECULATIVE_OFF}, c.Speculative)
				out := *c
				out.Stats = model.CompletionStats{PromptTokens: 40, OutputTokens: 8, Prefill: time.Second, Decode: time.Second}
				return &out, nil
			})
		out, _, err := clitest.Run(t, api, Resource, "", "bench", "completion", "-m", "./lm.gguf", "--batches", "2", "-o", "json")
		require.NoError(t, err)
		assert.Equal(t, []int{8, 64, 64, 64}, budgets)
		assert.Contains(t, out, `"promptTokens": 20`)
		assert.Contains(t, out, `"decodeTokS": 8`)
	})

	t.Run("-o id is refused: measurements have no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, answering(t, &model.Model{Kind: model.KIND_COMPLETION, Path: "./lm.gguf", MaxBatch: 1}, mock.Anything), Resource, "",
			"bench", "completion", "-m", "./lm.gguf", "--batches", "1", "--warm=false", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("a batch size below one is refused before the load", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "bench", "completion", "-m", "./lm.gguf", "--batches", "0")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an error names the batch", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, errors.New("boom"))
		_, _, err := clitest.Run(t, api, Resource, "", "bench", "completion", "-m", "./lm.gguf", "--batches", "4", "--warm=false")
		assert.ErrorContains(t, err, "short prompts, batch 4")
	})

	t.Run("a failing warm-up is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCompletion(mock.Anything, mock.Anything, mock.Anything).Return(nil, errors.New("boom"))
		_, _, err := clitest.Run(t, api, Resource, "", "bench", "completion", "-m", "./lm.gguf", "--batches", "1")
		assert.ErrorContains(t, err, "warm-up")
	})
}
