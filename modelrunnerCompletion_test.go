package modelrunner

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
	"github.com/siherrmann/modelrunner/core/templates"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_loadCompletion(t *testing.T) {
	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		e, err := testRunner(t).loadCompletion(ctx, &model.Model{Kind: model.KIND_COMPLETION, Path: "x.gguf"})
		assert.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, e)
	})

	t.Run("a missing checkpoint is an error", func(t *testing.T) {
		mr := cpuRunner(t)
		e, err := mr.loadCompletion(context.Background(), &model.Model{Kind: model.KIND_COMPLETION, Path: filepath.Join(t.TempDir(), "absent.gguf")})
		assert.Error(t, err)
		assert.Nil(t, e)
	})

	t.Run("a missing adapter is an error before the load", func(t *testing.T) {
		m := &model.Model{Kind: model.KIND_COMPLETION, Path: "x.gguf", Adapter: filepath.Join(t.TempDir(), "absent.safetensors")}
		e, err := testRunner(t).loadCompletion(context.Background(), m)
		assert.ErrorContains(t, err, "adapter")
		assert.Nil(t, e)
	})

	t.Run("an adapter is read before the checkpoint", func(t *testing.T) {
		m := &model.Model{Kind: model.KIND_COMPLETION, Path: filepath.Join(t.TempDir(), "absent.gguf"), Adapter: writeTestAdapter(t)}
		e, err := cpuRunner(t).loadCompletion(context.Background(), m)
		assert.ErrorContains(t, err, "absent.gguf", "the adapter was read, the checkpoint failed")
		assert.Nil(t, e)
	})

	t.Run("a projector goes to the vision-language pipelines", func(t *testing.T) {
		m := &model.Model{Kind: model.KIND_COMPLETION, Path: "x.gguf", Projector: filepath.Join(t.TempDir(), "mmproj.gguf")}
		e, err := testRunner(t).loadCompletion(context.Background(), m)
		assert.ErrorContains(t, err, "projector")
		assert.Nil(t, e)
	})
}

func TestModelRunner_llmOptions(t *testing.T) {
	t.Run("maps the options of the runner and the fields of the model", func(t *testing.T) {
		mr := &ModelRunner{o: Options{
			Platform: gpuer.PLATFORM_CPU, Offload: core.OFFLOAD_DISK, QoS: backend.QO_S_HIGH, GPULimitMB: 512, KVOffloadDisk: true,
			ChunkStoreDir: "/chunks", ChunkStoreMaxBytes: 1 << 30, ChunkStoreHostBytes: 1 << 20, ChunkStoreDirect: true, Verbose: true,
		}}
		m := &model.Model{
			PinnedRatio: 0.5, WeightQuant: "q4_k", KVQuant: "q4_0", ContextLength: 4096, KVBudgetBytes: 1 << 28, MaxBatch: 3,
			LoRARank: 8, LoRATargets: []string{"attn_q"}, LoRAMinLayer: 2, BlockSize: 32, BlockSteps: 8,
		}
		assert.Equal(t, llm.RunnerOptions{
			Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_DISK, QoS: backend.QO_S_HIGH, GPULimitMB: 512, KVOffloadDisk: true,
			ChunkStoreDir: "/chunks", ChunkStoreMaxBytes: 1 << 30, ChunkStoreHostBytes: 1 << 20, ChunkStoreDirect: true, Verbose: true,
			PinnedRatio: 0.5, WeightQuant: "q4_k", KVQuant: "q4_0", ContextLength: 4096, KVBudgetBytes: 1 << 28, KVCacheSeqs: 3,
			LoRARank: 8, LoRATargets: []string{"attn_q"}, LoRAMinLayer: 2,
			BlockDiffusion: llm.BlockDiffusionOptions{BlockSize: 32, StepsPerBlock: 8},
		}, mr.llmOptions(m))
	})

	t.Run("the zero model keeps the defaults of the runner", func(t *testing.T) {
		assert.Equal(t, llm.RunnerOptions{}, (&ModelRunner{}).llmOptions(&model.Model{}))
	})
}

func TestModelRunner_loadVisionCompletion(t *testing.T) {
	t.Run("a missing projector is an error", func(t *testing.T) {
		e, err := testRunner(t).loadVisionCompletion(&model.Model{Path: "x.gguf", Projector: filepath.Join(t.TempDir(), "mmproj.gguf")})
		assert.ErrorContains(t, err, "projector")
		assert.Nil(t, e)
	})
}

func TestModelRunner_CreateCompletion(t *testing.T) {
	set := func() *model.CompletionSet {
		return &model.CompletionSet{Model: "lm", Items: []model.Completion{{Prompt: "a"}, {Prompt: "b"}}}
	}

	t.Run("runs the set and streams the tokens", func(t *testing.T) {
		mr := testRunner(t)
		c := &fakeCompleter{}
		addFake(mr, "lm", model.KIND_COMPLETION, c)
		in := set()
		var got []model.Token
		out, err := mr.CreateCompletion(context.Background(), in, func(tok model.Token) { got = append(got, tok) })
		require.NoError(t, err)
		assert.Equal(t, "re: a", out.Items[0].Text)
		assert.Equal(t, "re: b", out.Items[1].Text)
		assert.Equal(t, 2, out.Stats.OutputTokens)
		assert.Equal(t, []model.Token{{Item: 0, Text: "re: a"}, {Item: 1, Text: "re: b"}}, got)
		assert.Empty(t, in.Items[0].Text, "the set handed in is not changed")
	})

	t.Run("emit may be nil", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "lm", model.KIND_COMPLETION, &fakeCompleter{})
		out, err := mr.CreateCompletion(context.Background(), set(), nil)
		require.NoError(t, err)
		assert.Equal(t, "re: a", out.Items[0].Text)
	})

	t.Run("an invalid set is refused", func(t *testing.T) {
		mr := testRunner(t)
		for name, c := range map[string]*model.CompletionSet{
			"no model":           {Items: []model.Completion{{Prompt: "a"}}},
			"no items":           {Model: "lm"},
			"negative budget":    {Model: "lm", Items: []model.Completion{{Prompt: "a"}}, MaxTokens: -1},
			"unknown strategy":   {Model: "lm", Items: []model.Completion{{Prompt: "a"}}, Speculative: []string{"lookup"}},
			"unknown turn roles": {Model: "lm", Items: []model.Completion{{Prompt: "a", History: []model.Message{{Role: "system"}}}}},
		} {
			_, err := mr.CreateCompletion(context.Background(), c, nil)
			assert.ErrorIs(t, err, model.ErrInvalid, name)
		}
	})

	t.Run("a set with a user goes to the memory, not to the model", func(t *testing.T) {
		mr := testRunner(t)
		c := &fakeCompleter{}
		addFake(mr, "lm", model.KIND_COMPLETION, c)
		in := set()
		in.User = "alice"
		_, _ = mr.CreateCompletion(context.Background(), in, nil)
		assert.Zero(t, c.calls)
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateCompletion(context.Background(), set(), nil)
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "lm", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.CreateCompletion(context.Background(), set(), nil)
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("an error of the model is wrapped", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "lm", model.KIND_COMPLETION, &fakeCompleter{err: boom})
		_, err := mr.CreateCompletion(context.Background(), set(), nil)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `model "lm"`)
	})
}

func Test_checkCompletionSet(t *testing.T) {
	for _, tc := range []struct {
		name string
		c    model.CompletionSet
		ok   bool
	}{
		{"nothing to check", model.CompletionSet{Items: []model.Completion{{Prompt: "a"}}}, true},
		{"every strategy is known", model.CompletionSet{Speculative: model.Speculatives}, true},
		{"an unknown strategy", model.CompletionSet{Speculative: []string{"auto", "ngram"}}, false},
		{"user and assistant turns", model.CompletionSet{Items: []model.Completion{{History: []model.Message{{Role: model.ROLE_USER}, {Role: model.ROLE_ASSISTANT}}}}}, true},
		{"a system turn belongs in System", model.CompletionSet{Items: []model.Completion{{}, {History: []model.Message{{Role: "system"}}}}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := checkCompletionSet(&tc.c)
			if tc.ok {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, model.ErrInvalid)
		})
	}
}

func Test_newTurn(t *testing.T) {
	t.Run("a new turn is free", func(t *testing.T) {
		tn := newTurn()
		require.NoError(t, tn.take(context.Background()))
		tn.give()
	})
}

func Test_turn_take(t *testing.T) {
	t.Run("one caller at a time", func(t *testing.T) {
		tn := newTurn()
		require.NoError(t, tn.take(context.Background()))
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		assert.ErrorIs(t, tn.take(ctx), context.DeadlineExceeded, "the second caller waits until its context ends")
	})

	t.Run("a cancelled context is refused even for a free turn", func(t *testing.T) {
		tn := newTurn()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		// select picks at random between ready cases: a free turn may still be taken.
		if err := tn.take(ctx); err != nil {
			assert.ErrorIs(t, err, context.Canceled)
		}
	})
}

func Test_turn_give(t *testing.T) {
	t.Run("the next caller gets the turn", func(t *testing.T) {
		tn := newTurn()
		require.NoError(t, tn.take(context.Background()))
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			assert.NoError(t, tn.take(context.Background()))
			tn.give()
		}()
		tn.give()
		wg.Wait()
	})
}

func Test_llmCompleter_CreateCompletion(t *testing.T) {
	t.Run("images and audio need a vision-language model", func(t *testing.T) {
		e := &llmCompleter{r: &llm.ModelRunner{}, turn: newTurn()}
		for name, it := range map[string]model.Completion{
			"image": {Prompt: "a", Images: []string{"x.png"}},
			"audio": {Prompt: "a", Audio: "x.wav"},
		} {
			err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{it}}, nil)
			assert.ErrorIs(t, err, model.ErrInvalid, name)
		}
	})

	t.Run("an error of the runner is returned", func(t *testing.T) {
		e := &llmCompleter{r: &llm.ModelRunner{}, turn: newTurn()}
		c := &model.CompletionSet{Items: []model.Completion{{Prompt: "a", Sampling: &model.Sampling{Temperature: 1}}}}
		err := e.CreateCompletion(context.Background(), c, nil)
		assert.ErrorContains(t, err, "no model loaded")
		assert.Empty(t, c.Items[0].Text)
	})

	t.Run("a call waiting for its turn ends with its context", func(t *testing.T) {
		e := &llmCompleter{r: &llm.ModelRunner{}, turn: newTurn()}
		require.NoError(t, e.turn.take(context.Background()))
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		err := e.CreateCompletion(ctx, &model.CompletionSet{Items: []model.Completion{{Prompt: "a"}}}, nil)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
	})
}

func Test_llmCompleter_CountToken(t *testing.T) {
	t.Run("a runner without a model cannot count", func(t *testing.T) {
		n, err := (&llmCompleter{r: &llm.ModelRunner{}}).CountToken("hello")
		assert.ErrorContains(t, err, "no model loaded")
		assert.Zero(t, n)
	})
}

func Test_llmCompleter_SetAdapter(t *testing.T) {
	e := &llmCompleter{r: &llm.ModelRunner{}}
	t.Run("an empty path removes the adapter", func(t *testing.T) {
		assert.NoError(t, e.SetAdapter("", 0))
	})
	t.Run("a missing file is an error", func(t *testing.T) {
		assert.ErrorContains(t, e.SetAdapter(filepath.Join(t.TempDir(), "absent.safetensors"), 1), "adapter")
	})
	t.Run("a model loaded without an adapter branch refuses one", func(t *testing.T) {
		assert.ErrorContains(t, e.SetAdapter(writeTestAdapter(t), 1), "without adapter support")
	})
}

func Test_llmCompleter_LLM(t *testing.T) {
	t.Run("takes the turn and hands it back", func(t *testing.T) {
		e := &llmCompleter{r: &llm.ModelRunner{}, turn: newTurn()}
		r, give, err := e.LLM(context.Background())
		require.NoError(t, err)
		assert.Same(t, e.r, r)
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		_, _, err = e.LLM(ctx)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "a second caller waits while the turn is taken")
		give()
		_, give, err = e.LLM(context.Background())
		require.NoError(t, err)
		give()
	})
	t.Run("the memory reaches a loaded language model through it", func(t *testing.T) {
		var _ llmRunner = (*llmCompleter)(nil)
	})
}

func Test_llmCompleter_Close(t *testing.T) {
	t.Run("closes the runner", func(t *testing.T) {
		assert.NoError(t, (&llmCompleter{r: &llm.ModelRunner{}}).Close())
	})
}

func Test_readAdapter(t *testing.T) {
	path := writeTestAdapter(t)
	t.Run("keeps the stored strength for 0 and 1", func(t *testing.T) {
		for _, scale := range []float32{0, 1} {
			f, err := readAdapter(path, scale)
			require.NoError(t, err)
			assert.InDelta(t, 2, f.Scale(), 1e-6)
		}
	})
	t.Run("multiplies the strength", func(t *testing.T) {
		f, err := readAdapter(path, 0.25)
		require.NoError(t, err)
		assert.InDelta(t, 0.5, f.Scale(), 1e-6)
		assert.Equal(t, 2, f.Rank())
	})
	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := readAdapter(filepath.Join(t.TempDir(), "absent.safetensors"), 1)
		assert.ErrorContains(t, err, "absent.safetensors")
	})
}

func Test_chatMessages(t *testing.T) {
	t.Run("nothing before the prompt", func(t *testing.T) {
		assert.Empty(t, chatMessages("", nil))
	})
	t.Run("the system prompt comes first, then the history", func(t *testing.T) {
		got := chatMessages("be brief", []model.Message{{Role: model.ROLE_USER, Content: "hi"}, {Role: model.ROLE_ASSISTANT, Content: "hello"}})
		assert.Equal(t, []templates.ChatMessage{{Role: "system", Content: "be brief"}, {Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello"}}, got)
	})
	t.Run("a history without a system prompt", func(t *testing.T) {
		got := chatMessages("", []model.Message{{Role: model.ROLE_USER, Content: "hi"}})
		assert.Equal(t, []templates.ChatMessage{{Role: "user", Content: "hi"}}, got)
	})
}

func Test_samplingConfig(t *testing.T) {
	t.Run("nil decodes greedily without penalty", func(t *testing.T) {
		assert.Equal(t, text.SamplingConfig{RepetitionPenalty: 1}, samplingConfig(nil))
	})
	t.Run("maps every field the sampler has", func(t *testing.T) {
		s := &model.Sampling{Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7}
		assert.Equal(t, text.SamplingConfig{Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7}, samplingConfig(s))
	})
}

func Test_visionItem(t *testing.T) {
	t.Run("the image and the budget of the item", func(t *testing.T) {
		c := &model.CompletionSet{MaxTokens: 9, Items: []model.Completion{{Images: []string{"a.png"}, MaxTokens: 4}, {}}}
		img, n, err := visionItem(c, 0)
		require.NoError(t, err)
		assert.Equal(t, "a.png", img)
		assert.Equal(t, 4, n)
		img, n, err = visionItem(c, 1)
		require.NoError(t, err)
		assert.Empty(t, img)
		assert.Equal(t, 9, n, "an item without a budget takes the set's")
	})
	t.Run("greedy sampling and every speculative strategy are fine", func(t *testing.T) {
		c := &model.CompletionSet{Sampling: &model.Sampling{}, Speculative: []string{"off", "auto", "jacobi", "brain"}, Items: []model.Completion{{}}}
		_, _, err := visionItem(c, 0)
		assert.NoError(t, err)
	})
	for name, c := range map[string]*model.CompletionSet{
		"two images":        {Items: []model.Completion{{Images: []string{"a.png", "b.png"}}}},
		"a history":         {Items: []model.Completion{{History: []model.Message{{Role: model.ROLE_USER}}}}},
		"sampling":          {Sampling: &model.Sampling{Temperature: 1}, Items: []model.Completion{{}}},
		"sampling per item": {Items: []model.Completion{{Sampling: &model.Sampling{Temperature: 1}}}},
	} {
		t.Run(name+" is refused", func(t *testing.T) {
			_, _, err := visionItem(c, 0)
			assert.ErrorIs(t, err, model.ErrInvalid)
		})
	}
}

func Test_sampled(t *testing.T) {
	t.Run("nil and temperature 0 are greedy", func(t *testing.T) {
		assert.False(t, sampled(nil))
		assert.False(t, sampled(&model.Sampling{TopK: 3}))
	})
	t.Run("a temperature samples", func(t *testing.T) {
		assert.True(t, sampled(&model.Sampling{Temperature: 0.5}))
	})
}

func Test_completionStats(t *testing.T) {
	t.Run("prompt tokens are the prefilled and the cached ones", func(t *testing.T) {
		got := completionStats(llm.BatchedStats{PrefillTokens: 5, CachedTokens: 256, DecodeTokens: 9, PrefillDur: time.Second, DecodeDur: 2 * time.Second}, 7)
		assert.Equal(t, model.CompletionStats{PromptTokens: 261, CachedTokens: 256, OutputTokens: 7, Prefill: time.Second, Decode: 2 * time.Second}, got)
	})
}

func Test_runEach(t *testing.T) {
	t.Run("fills the texts, streams the pieces and counts them", func(t *testing.T) {
		c := &model.CompletionSet{Items: []model.Completion{{Prompt: "a"}, {Prompt: "b"}}}
		var got []model.Token
		err := runEach(c, func(tok model.Token) { got = append(got, tok) }, func(i int, onToken func(string), st *llm.BatchedStats) (string, error) {
			st.PrefillTokens, st.CachedTokens, st.PrefillDur = 3, 2, time.Second
			onToken("x")
			onToken("y")
			return c.Items[i].Prompt + "!", nil
		})
		require.NoError(t, err)
		assert.Equal(t, "a!", c.Items[0].Text)
		assert.Equal(t, "b!", c.Items[1].Text)
		assert.Equal(t, 4, c.Stats.OutputTokens)
		assert.Equal(t, 10, c.Stats.PromptTokens, "prefilled and cached tokens of both items")
		assert.Equal(t, 4, c.Stats.CachedTokens)
		assert.Equal(t, 2*time.Second, c.Stats.Prefill)
		assert.Equal(t, []model.Token{{Item: 0, Text: "x"}, {Item: 0, Text: "y"}, {Item: 1, Text: "x"}, {Item: 1, Text: "y"}}, got)
	})
	t.Run("emit may be nil", func(t *testing.T) {
		c := &model.CompletionSet{Items: []model.Completion{{}}}
		require.NoError(t, runEach(c, nil, func(_ int, onToken func(string), _ *llm.BatchedStats) (string, error) { onToken("x"); return "x", nil }))
		assert.Equal(t, 1, c.Stats.OutputTokens)
	})
	t.Run("an error names the item and stops", func(t *testing.T) {
		boom := errors.New("boom")
		c := &model.CompletionSet{Items: []model.Completion{{}, {}, {}}}
		runs := 0
		err := runEach(c, nil, func(i int, _ func(string), _ *llm.BatchedStats) (string, error) {
			runs++
			if i == 1 {
				return "", boom
			}
			return "ok", nil
		})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "item 1")
		assert.Equal(t, 2, runs)
	})
}

func Test_gemma4Completer_CreateCompletion(t *testing.T) {
	image := &model.CompletionSet{Items: []model.Completion{{Prompt: "a", Images: []string{"x.png"}}}}
	t.Run("a system prompt is refused", func(t *testing.T) {
		e := &gemma4Completer{r: &vlm.Gemma4Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), &model.CompletionSet{System: "s", Items: []model.Completion{{}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an invalid item is refused", func(t *testing.T) {
		e := &gemma4Completer{r: &vlm.Gemma4Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{{Images: []string{"a", "b"}}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an error of the runner names the item", func(t *testing.T) {
		e := &gemma4Completer{r: &vlm.Gemma4Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), image, nil)
		assert.ErrorContains(t, err, "item 0")
		assert.ErrorContains(t, err, "not fully initialized")
	})
	t.Run("a call waiting for its turn ends with its context", func(t *testing.T) {
		e := &gemma4Completer{r: &vlm.Gemma4Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		require.NoError(t, e.turn.take(context.Background()))
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		assert.ErrorIs(t, e.CreateCompletion(ctx, image, nil), context.DeadlineExceeded)
	})
}

func Test_gemma4Completer_Close(t *testing.T) {
	t.Run("closes the runner", func(t *testing.T) {
		assert.NoError(t, (&gemma4Completer{r: &vlm.Gemma4Runner{LLMRunner: &llm.ModelRunner{}}}).Close())
	})
}

func Test_olmOCR2Completer_CreateCompletion(t *testing.T) {
	t.Run("every item needs one image and no audio", func(t *testing.T) {
		e := &olmOCR2Completer{r: &vlm.OlmOCR2Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		for name, it := range map[string]model.Completion{
			"no image":   {Prompt: "a"},
			"audio":      {Images: []string{"x.png"}, Audio: "x.wav"},
			"two images": {Images: []string{"x.png", "y.png"}},
		} {
			err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{it}}, nil)
			assert.ErrorIs(t, err, model.ErrInvalid, name)
		}
	})
	t.Run("an error of the runner is returned", func(t *testing.T) {
		e := &olmOCR2Completer{r: &vlm.OlmOCR2Runner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		c := &model.CompletionSet{System: "s", Items: []model.Completion{{Images: []string{"x.png"}}}}
		assert.ErrorContains(t, e.CreateCompletion(context.Background(), c, nil), "not fully initialized")
	})
}

func Test_olmOCR2Completer_Close(t *testing.T) {
	t.Run("closes the runner", func(t *testing.T) {
		assert.NoError(t, (&olmOCR2Completer{r: &vlm.OlmOCR2Runner{}}).Close())
	})
}

func Test_smolVLMCompleter_CreateCompletion(t *testing.T) {
	t.Run("a system prompt is refused", func(t *testing.T) {
		e := &smolVLMCompleter{r: &vlm.VisionLanguageRunner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), &model.CompletionSet{System: "s", Items: []model.Completion{{}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("every item needs one image and no audio", func(t *testing.T) {
		e := &smolVLMCompleter{r: &vlm.VisionLanguageRunner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		for name, it := range map[string]model.Completion{
			"no image": {Prompt: "a"},
			"audio":    {Images: []string{"x.png"}, Audio: "x.wav"},
		} {
			err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{it}}, nil)
			assert.ErrorIs(t, err, model.ErrInvalid, name)
		}
	})
	t.Run("an error of the runner names the item", func(t *testing.T) {
		e := &smolVLMCompleter{r: &vlm.VisionLanguageRunner{LLMRunner: &llm.ModelRunner{}}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{{Images: []string{"x.png"}}}}, nil)
		assert.ErrorContains(t, err, "item 0")
	})
}

func Test_smolVLMCompleter_Close(t *testing.T) {
	t.Run("closes the runner", func(t *testing.T) {
		assert.NoError(t, (&smolVLMCompleter{r: &vlm.VisionLanguageRunner{LLMRunner: &llm.ModelRunner{}}}).Close())
	})
}

// fakeCompleter is a loaded completion model that answers "re: " and the
// prompt, streamed as one piece, or fails with err.
type fakeCompleter struct {
	err   error
	calls int
}

// CreateCompletion answers every item.
func (f *fakeCompleter) CreateCompletion(_ context.Context, c *model.CompletionSet, emit func(model.Token)) error {
	f.calls++
	if f.err != nil {
		return f.err
	}
	for i := range c.Items {
		c.Items[i].Text = "re: " + c.Items[i].Prompt
		if emit != nil {
			emit(model.Token{Item: i, Text: c.Items[i].Text})
		}
	}
	c.Stats.OutputTokens = len(c.Items)
	return nil
}

// Close does nothing.
func (f *fakeCompleter) Close() error { return nil }

// cpuRunner opens a ModelRunner on the CPU platform and closes it at the end
// of the test.
func cpuRunner(t *testing.T) *ModelRunner {
	t.Helper()
	mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close(context.Background()) })
	return mr
}

// writeTestAdapter writes a rank-2 adapter with alpha 4 (strength 2) for one
// projection and returns its path.
func writeTestAdapter(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "adapter.safetensors")
	require.NoError(t, adapter.Write(path, &adapter.File{
		Meta: map[string]string{"rank": "2", "alpha": "4"},
		Tensors: map[string]*adapter.Tensor{
			"blk.0.attn_q.lora_A": {Shape: []int{2, 3}, Data: make([]float32, 6)},
			"blk.0.attn_q.lora_B": {Shape: []int{3, 2}, Data: make([]float32, 6)},
		},
	}))
	return path
}
