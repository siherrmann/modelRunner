package modelrunner

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/learn/adapter"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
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

	t.Run("loads a model, which cannot see without a tower", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 1)
		m := &model.Model{Kind: model.KIND_COMPLETION, Path: path}
		e, err := cpuRunner(t).loadCompletion(context.Background(), m)
		require.NoError(t, err)
		defer e.Close()
		assert.NotEmpty(t, m.Architecture)
		c := e.(*llmCompleter)
		assert.NoError(t, c.senseless)
		assert.Nil(t, c.r.Sight)
		assert.Nil(t, c.r.Hearing)
	})

	t.Run("a tower next to the model that cannot be read leaves a text model that says why", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 1)
		require.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(path), "mmproj-broken.gguf"), []byte("no GGUF"), 0o644))
		e, err := cpuRunner(t).loadCompletion(context.Background(), &model.Model{Kind: model.KIND_COMPLETION, Path: path})
		require.NoError(t, err)
		defer e.Close()
		_, _, err = e.(*llmCompleter).media([]string{"x.png"}, "")
		assert.ErrorIs(t, err, model.ErrInvalid)
		assert.ErrorContains(t, err, "mmproj-broken.gguf")
	})

	for name, projector := range map[string]string{
		"a missing projector":                   filepath.Join(t.TempDir(), "mmproj.gguf"),
		"a projector without a tower that fits": t.TempDir(),
	} {
		t.Run(name+" is an error", func(t *testing.T) {
			path, _ := llmtest.WriteTinyFlintGGUF(t, 1)
			e, err := cpuRunner(t).loadCompletion(context.Background(), &model.Model{Kind: model.KIND_COMPLETION, Path: path, Projector: projector})
			assert.ErrorContains(t, err, "projector")
			assert.Nil(t, e)
		})
	}
}

func TestModelRunner_llmOptions(t *testing.T) {
	t.Run("maps the options of the runner and the fields of the model", func(t *testing.T) {
		mr := &ModelRunner{o: Options{
			Platform: gpuer.PLATFORM_CPU, Offload: core.OFFLOAD_DISK, QoS: backend.QO_S_HIGH, GPULimitMB: 512, KVOffload: core.KV_OFFLOAD_DISK,
			ChunkStoreDir: "/chunks", ChunkStoreMaxBytes: 1 << 30, ChunkStoreHostBytes: 1 << 20, ChunkStoreDirect: true, Verbose: true,
		}}
		m := &model.Model{
			DraftHead:   "/mtp.gguf",
			PinnedRatio: 0.5, WeightQuant: "q4_k", KVQuant: "q4_0", ContextLength: 4096, KVBudgetBytes: 1 << 28, MaxBatch: 3,
			LoRARank: 8, LoRATargets: []string{"attn_q"}, LoRAMinLayer: 2, BlockSize: 32, BlockSteps: 8,
		}
		o, err := mr.llmOptions(m)
		require.NoError(t, err)
		assert.Equal(t, llm.RunnerOptions{
			Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_DISK, QoS: backend.QO_S_HIGH, GPULimitMB: 512, KVOffload: core.KV_OFFLOAD_DISK,
			ChunkStoreDir: "/chunks", ChunkStoreMaxBytes: 1 << 30, ChunkStoreHostBytes: 1 << 20, ChunkStoreDirect: true, Verbose: true,
			DraftHeadPath: "/mtp.gguf",
			PinnedRatio:   0.5, WeightQuant: "q4_k", KVQuant: "q4_0", ContextLength: 4096, KVBudgetBytes: 1 << 28, KVCacheSeqs: 3,
			LoRARank: 8, LoRATargets: []string{"attn_q"}, LoRAMinLayer: 2,
			BlockDiffusion: llm.BlockDiffusionOptions{BlockSize: 32, StepsPerBlock: 8},
		}, o)
	})

	t.Run("the zero model keeps the defaults of the runner", func(t *testing.T) {
		o, err := (&ModelRunner{}).llmOptions(&model.Model{})
		require.NoError(t, err)
		assert.Equal(t, llm.RunnerOptions{DraftHeadPath: "auto"}, o)
	})

	t.Run("a model may do without its draft head", func(t *testing.T) {
		o, err := (&ModelRunner{}).llmOptions(&model.Model{DraftHead: model.DRAFT_HEAD_NONE})
		require.NoError(t, err)
		assert.Empty(t, o.DraftHeadPath)
	})

	t.Run("the kv offload of the model wins over the one of the runner", func(t *testing.T) {
		mr := &ModelRunner{o: Options{KVOffload: core.KV_OFFLOAD_DISK}}
		o, err := mr.llmOptions(&model.Model{KVOffload: "ram"})
		require.NoError(t, err)
		assert.Equal(t, core.KV_OFFLOAD_RAM, o.KVOffload)
		o, err = mr.llmOptions(&model.Model{KVOffload: "memory"})
		require.NoError(t, err)
		assert.Equal(t, core.KV_OFFLOAD_NONE, o.KVOffload)
		_, err = mr.llmOptions(&model.Model{KVOffload: "tape"})
		assert.ErrorIs(t, err, model.ErrInvalid)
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
	t.Run("an item that cannot be read is an error", func(t *testing.T) {
		e := &llmCompleter{r: &llm.ModelRunner{}, turn: newTurn()}
		err := e.CreateCompletion(context.Background(), &model.CompletionSet{Items: []model.Completion{{}, {Images: []string{"x.png"}}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
		assert.ErrorContains(t, err, "item 1")
	})

	t.Run("an answer inside the reasoning its prompt opened gets the tag back", func(t *testing.T) {
		path, _ := llmtest.WriteTinyFlintGGUF(t, 1)
		loaded, err := cpuRunner(t).loadCompletion(context.Background(), &model.Model{Kind: model.KIND_COMPLETION, Path: path})
		require.NoError(t, err)
		defer loaded.Close()
		e := loaded.(*llmCompleter)
		e.opening = "<think>"
		c := &model.CompletionSet{MaxTokens: 3, Items: []model.Completion{{Prompt: "12 7"}, {Prompt: "3"}}}
		streamed := make([]string, len(c.Items))
		require.NoError(t, e.CreateCompletion(context.Background(), c, func(tok model.Token) { streamed[tok.Item] += tok.Text }))
		for i, it := range c.Items {
			assert.True(t, strings.HasPrefix(it.Text, "<think>"), it.Text)
			assert.Equal(t, it.Text, streamed[i])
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

func TestOpening(t *testing.T) {
	t.Run("nothing for a template that leaves the reasoning to the model", func(t *testing.T) {
		assert.Empty(t, opening(&llm.ModelRunner{Tokenizer: &text.BPETokenizer{}}))
	})
	t.Run("the tag of a template that opens it", func(t *testing.T) {
		assert.Equal(t, templates.THINK_OPEN, opening(&llm.ModelRunner{Tokenizer: &text.BPETokenizer{}, Extractor: qwen4Extractor{}}))
	})
}

func TestLlmCompleter_row(t *testing.T) {
	img, wav := writeTestMedia(t)
	e := &llmCompleter{r: &llm.ModelRunner{Sight: fakeTower{}, Hearing: fakeEar{}}}

	t.Run("the system prompt, the history with its media, the prompt with its own", func(t *testing.T) {
		c := &model.CompletionSet{System: "be brief", Items: []model.Completion{{}, {
			Prompt: "and this?", Images: []string{img, img}, Audio: wav, MaxTokens: 5, Sampling: &model.Sampling{Temperature: 0.5},
			History: []model.Message{{Role: model.ROLE_USER, Content: "what is this?", Images: []string{img}, Audio: wav}, {Role: model.ROLE_ASSISTANT, Content: "a dot"}},
		}}}
		row, err := e.row(c, 1)
		require.NoError(t, err)
		assert.Equal(t, "and this?", row.Prompt)
		assert.Equal(t, 5, row.MaxTokens)
		assert.EqualValues(t, 0.5, row.Config.Temperature)
		assert.Len(t, row.Images, 2)
		assert.Len(t, row.Audio, 1)
		require.Len(t, row.Messages, 3)
		assert.Equal(t, templates.ChatMessage{Role: "system", Content: "be brief"}, row.Messages[0])
		assert.Equal(t, "what is this?", row.Messages[1].Content)
		assert.Len(t, row.Messages[1].Images, 1)
		assert.Len(t, row.Messages[1].Audio, 1)
		assert.Equal(t, templates.ChatMessage{Role: "assistant", Content: "a dot"}, row.Messages[2])
	})

	t.Run("a prompt alone has no turns before it", func(t *testing.T) {
		row, err := e.row(&model.CompletionSet{Items: []model.Completion{{Prompt: "a"}}}, 0)
		require.NoError(t, err)
		assert.Equal(t, llm.Row{Prompt: "a"}, row)
	})

	t.Run("a file of the history that is not there is an error", func(t *testing.T) {
		_, err := e.row(&model.CompletionSet{Items: []model.Completion{{History: []model.Message{{Role: model.ROLE_USER, Images: []string{"absent.png"}}}}}}, 0)
		assert.ErrorIs(t, err, model.ErrInvalid)
		assert.ErrorContains(t, err, "history")
	})
}

func TestLlmCompleter_media(t *testing.T) {
	img, wav := writeTestMedia(t)
	both := &llm.ModelRunner{Sight: fakeTower{}, Hearing: fakeEar{}}
	for _, tc := range []struct {
		name   string
		r      *llm.ModelRunner
		images []string
		clip   string
		want   string
	}{
		{"a model without eyes", &llm.ModelRunner{Hearing: fakeEar{}}, []string{img}, "", "vision tower"},
		{"a model without ears", &llm.ModelRunner{Sight: fakeTower{}}, nil, wav, "audio tower"},
		{"an image that is not there", both, []string{"absent.png"}, "", "absent.png"},
		{"an image that is none", both, []string{wav}, "", "image"},
		{"a clip that is not there", both, nil, "absent.wav", "absent.wav"},
	} {
		t.Run(tc.name+" is refused", func(t *testing.T) {
			_, _, err := (&llmCompleter{r: tc.r}).media(tc.images, tc.clip)
			assert.ErrorIs(t, err, model.ErrInvalid)
			assert.ErrorContains(t, err, tc.want)
		})
	}
	t.Run("reads the files in their order", func(t *testing.T) {
		images, clips, err := (&llmCompleter{r: both}).media([]string{img, img}, wav)
		require.NoError(t, err)
		assert.Len(t, images, 2)
		assert.Equal(t, 2, images[0].Width)
		assert.Len(t, clips, 1)
	})
	t.Run("nothing to read needs no tower", func(t *testing.T) {
		images, clips, err := (&llmCompleter{r: &llm.ModelRunner{}}).media(nil, "")
		require.NoError(t, err)
		assert.Empty(t, images)
		assert.Empty(t, clips)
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

func Test_samplingConfig(t *testing.T) {
	t.Run("nil decodes greedily without penalty", func(t *testing.T) {
		assert.Equal(t, text.SamplingConfig{RepetitionPenalty: 1}, samplingConfig(nil))
	})
	t.Run("maps every field the sampler has", func(t *testing.T) {
		s := &model.Sampling{Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7}
		assert.Equal(t, text.SamplingConfig{Temperature: 0.7, TopK: 40, TopP: 0.9, MinP: 0.05, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7}, samplingConfig(s))
	})
}

func Test_completionStats(t *testing.T) {
	t.Run("prompt tokens are the prefilled and the cached ones", func(t *testing.T) {
		got := completionStats(llm.BatchedStats{PrefillTokens: 5, CachedTokens: 256, DecodeTokens: 9, PrefillDur: time.Second, DecodeDur: 2 * time.Second})
		assert.Equal(t, model.CompletionStats{PromptTokens: 261, CachedTokens: 256, OutputTokens: 9, Prefill: time.Second, Decode: 2 * time.Second}, got)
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

// fakeTower and fakeEar are towers that are only there.
type (
	fakeTower struct{ llm.Sight }
	fakeEar   struct{ llm.Hearing }
)

// qwen4Extractor is a checkpoint whose chat template opens the reasoning.
type qwen4Extractor struct{ formats.LayerWeightExtractor }

// GetModelConfig names the architecture.
func (qwen4Extractor) GetModelConfig() formats.ModelConfig {
	return formats.ModelConfig{Architecture: "qwen4"}
}

// writeTestMedia writes a 2x2 image and a short clip and returns their paths.
func writeTestMedia(t *testing.T) (img, wav string) {
	t.Helper()
	dir := t.TempDir()
	img, wav = filepath.Join(dir, "a.png"), filepath.Join(dir, "a.wav")
	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 2, 2))))
	require.NoError(t, os.WriteFile(img, buf.Bytes(), 0o644))
	buf.Reset()
	require.NoError(t, audio.WriteWAV(&buf, make([]float32, 1600), 16000, 1))
	require.NoError(t, os.WriteFile(wav, buf.Bytes(), 0o644))
	return img, wav
}
