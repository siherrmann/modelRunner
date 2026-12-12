package modelrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/siherrmann/modelrunner/model"
)

// memoryRunner is a ModelRunner on a fresh memory directory holding a store
// of the tokenizer "t", with seed run on the store before the runner opens
// it (nil: the store stays empty).
func memoryRunner(t *testing.T, seed func(t *testing.T, mgr *store.Manager)) (*ModelRunner, string) {
	t.Helper()
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "t", Dim: 8})
	require.NoError(t, err)
	if seed != nil {
		seed(t, mgr)
	}
	require.NoError(t, mgr.Close())
	return openMemory(t, dir), dir
}

// openMemory is a ModelRunner on the memory directory dir, on the CPU. A
// directory without a store gets one with the tokenizer of the first model
// a completion with a user runs on.
func openMemory(t *testing.T, dir string) *ModelRunner {
	t.Helper()
	mr, err := Open(context.Background(), Options{MemoryDir: dir, Platform: gpuer.PLATFORM_CPU})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close(context.Background()) })
	return mr
}

// seedTeam writes the memory most tests read: the group team with alice as
// its admin and bob as a reader, a stream of alice with 4 blocks, 2 blocks
// alice wrote into team and 3 blocks of the global scope.
func seedTeam(t *testing.T, mgr *store.Manager) {
	t.Helper()
	require.NoError(t, mgr.CreatePrincipal(sysAdmin, "team", "alice"))
	require.NoError(t, mgr.CreateMember(sysAdmin, "group:team", "bob", models.MemberReader, true))
	c, err := mgr.Context(models.Principal{User: "alice", Acting: []string{"group:team"}})
	require.NoError(t, err)
	_, err = c.AppendStream(testBlocks(4, 100))
	require.NoError(t, err)
	_, err = c.AppendStreamTo("group:team", testBlocks(2, 500))
	require.NoError(t, err)
	_, err = mgr.Global().AppendStream(testBlocks(3, 900))
	require.NoError(t, err)
}

// testBlocks are n blocks of 32 distinct tokens each, from first on.
func testBlocks(n int, first int32) []*models.Block {
	out := make([]*models.Block, n)
	for i := range out {
		b := &models.Block{Tokens: make([]int32, 32)}
		for j := range b.Tokens {
			b.Tokens[j] = first + int32(i*32+j)
		}
		out[i] = b
	}
	return out
}

// llmEngine is a loaded completion model of the memory tests.
type llmEngine struct{ r *llm.ModelRunner }

// LLM returns the runner; the fake has no turn to wait for.
func (e *llmEngine) LLM(context.Context) (*llm.ModelRunner, func(), error) {
	return e.r, func() {}, nil
}

// Close closes the runner, if there is one.
func (e *llmEngine) Close() error {
	if e.r == nil {
		return nil
	}
	return e.r.Close()
}

// addTinyLLM loads the tiny Flint checkpoint on the CPU as the completion
// model id of mr and returns its path.
func addTinyLLM(t *testing.T, mr *ModelRunner, id string) string {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	r, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
	require.NoError(t, err)
	mr.models[id] = &loaded{m: model.Model{ID: id, Kind: model.KIND_COMPLETION, Path: path, Active: true}, e: &llmCompleter{r: r, turn: newTurn()}}
	return path
}

func TestModelRunner_memory(t *testing.T) {
	t.Run("without a memory directory the call is invalid", func(t *testing.T) {
		_, err := testRunner(t).memory()
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("the memory is created once", func(t *testing.T) {
		mr, dir := memoryRunner(t, nil)
		m1, err := mr.memory()
		require.NoError(t, err)
		m2, err := mr.memory()
		require.NoError(t, err)
		assert.Same(t, m1, m2)
		assert.Equal(t, dir, m1.dir)
	})
	t.Run("a closed runner has no memory", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		require.NoError(t, mr.Close(context.Background()))
		_, err := mr.memory()
		assert.Error(t, err)
	})
}

func Test_memory_Close(t *testing.T) {
	t.Run("close frees the directory for another handle", func(t *testing.T) {
		mr, dir := memoryRunner(t, seedTeam)
		_, err := mr.GetPrincipal(context.Background(), "team")
		require.NoError(t, err)
		_, err = store.OpenManager(dir, store.Config{Tokenizer: "t", Dim: 8})
		require.Error(t, err, "the open handle holds the directory")
		m, err := mr.memory()
		require.NoError(t, err)
		require.NoError(t, m.Close())
		mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "t", Dim: 8})
		require.NoError(t, err)
		assert.NoError(t, mgr.Close())
	})
	t.Run("close without a handle does nothing", func(t *testing.T) {
		assert.NoError(t, (&memory{dir: t.TempDir()}).Close())
	})
}

func Test_memory_closeHandle(t *testing.T) {
	t.Run("the admin handle is closed and dropped", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		m, err := mr.memory()
		require.NoError(t, err)
		m.mu.Lock()
		defer m.mu.Unlock()
		_, err = m.manager()
		require.NoError(t, err)
		require.NotNil(t, m.admin)
		require.NoError(t, m.closeHandle())
		assert.Nil(t, m.admin)
		assert.Nil(t, m.end)
	})
}

func Test_memory_manager(t *testing.T) {
	t.Run("a directory without a store is not found", func(t *testing.T) {
		m := &memory{dir: t.TempDir()}
		_, err := m.manager()
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("the admin is opened once", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		m, err := mr.memory()
		require.NoError(t, err)
		m.mu.Lock()
		defer m.mu.Unlock()
		a, err := m.manager()
		require.NoError(t, err)
		b, err := m.manager()
		require.NoError(t, err)
		assert.Same(t, a, b)
	})
}

func Test_memory_do(t *testing.T) {
	t.Run("f runs on the manager and its error is returned", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		m, err := mr.memory()
		require.NoError(t, err)
		boom := errors.New("boom")
		ran := false
		err = m.do(func(mgr *store.Manager) error {
			ran = mgr != nil
			return boom
		})
		assert.ErrorIs(t, err, boom)
		assert.True(t, ran)
	})
	t.Run("f does not run without a store", func(t *testing.T) {
		m := &memory{dir: t.TempDir()}
		err := m.do(func(*store.Manager) error { t.Fatal("f ran"); return nil })
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_memory_hold(t *testing.T) {
	t.Run("a held call is counted until it is released", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		m, err := mr.memory()
		require.NoError(t, err)
		mgr, release, err := m.hold()
		require.NoError(t, err)
		assert.NotNil(t, mgr)
		assert.Equal(t, 1, m.calls)
		release()
		assert.Equal(t, 0, m.calls)
	})
	t.Run("without a store nothing is held", func(t *testing.T) {
		m := &memory{dir: t.TempDir()}
		_, _, err := m.hold()
		assert.ErrorIs(t, err, model.ErrNotFound)
		assert.Equal(t, 0, m.calls)
	})
}

func Test_memory_release(t *testing.T) {
	t.Run("release ends one call", func(t *testing.T) {
		m := &memory{calls: 2}
		m.release()
		assert.Equal(t, 1, m.calls)
	})
}

func Test_memory_endless(t *testing.T) {
	t.Run("the endless opens on the runner and stays open for it", func(t *testing.T) {
		dir := t.TempDir()
		mr := openMemory(t, dir)
		addTinyLLM(t, mr, "llm")
		r, _, done, err := mr.languageModel(context.Background(), "llm")
		require.NoError(t, err)
		defer done()
		m, err := mr.memory()
		require.NoError(t, err)
		e1, end1, err := m.endless(r)
		require.NoError(t, err)
		end1()
		e2, end2, err := m.endless(r)
		require.NoError(t, err)
		end2()
		assert.Same(t, e1, e2)
		assert.Nil(t, m.admin)
		assert.FileExists(t, filepath.Join(dir, models.FormatFile))
	})
	t.Run("a busy memory does not switch to another runner", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		m, err := mr.memory()
		require.NoError(t, err)
		_, release, err := m.hold()
		require.NoError(t, err)
		defer release()
		addTinyLLM(t, mr, "llm")
		r, _, done, err := mr.languageModel(context.Background(), "llm")
		require.NoError(t, err)
		defer done()
		_, _, err = m.endless(r)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func Test_memory_registry(t *testing.T) {
	t.Run("the adapters of a principal live in its state directory", func(t *testing.T) {
		mr, dir := memoryRunner(t, seedTeam)
		m, err := mr.memory()
		require.NoError(t, err)
		require.NoError(t, m.do(func(mgr *store.Manager) error {
			rd, err := m.registry(mgr).RoleDir("principal:group:team")
			require.NoError(t, err)
			pd, err := mgr.PrincipalDir("group:team")
			require.NoError(t, err)
			assert.Contains(t, rd, pd)
			assert.Contains(t, pd, dir)
			return nil
		}))
	})
}

func Test_memoryError(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   error
		want error
	}{
		{"a missing principal is not found", models.ErrNoPrincipal, model.ErrNotFound},
		{"a missing scope is not found", models.ErrNoScope, model.ErrNotFound},
		{"an existing principal exists", models.ErrExists, model.ErrExists},
		{"a bad id is invalid", models.ErrBadID, model.ErrInvalid},
		{"the last admin is invalid", models.ErrLastAdmin, model.ErrInvalid},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := memoryError(tc.in)
			assert.ErrorIs(t, err, tc.want)
			assert.ErrorIs(t, err, tc.in)
		})
	}
	t.Run("nil stays nil", func(t *testing.T) {
		assert.NoError(t, memoryError(nil))
	})
	t.Run("another error passes unchanged", func(t *testing.T) {
		boom := errors.New("boom")
		assert.Equal(t, boom, memoryError(boom))
	})
}

func Test_memory_principalMemory(t *testing.T) {
	mr, dir := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	t.Run("a person's memory lives in the user's state directory", func(t *testing.T) {
		require.NoError(t, m.do(func(mgr *store.Manager) error {
			pm, err := m.principalMemory(mgr, "user:alice")
			require.NoError(t, err)
			assert.Equal(t, models.User, pm.Kind)
			assert.Equal(t, store.UserStateDir(dir, "alice"), pm.Dir)
			assert.Equal(t, int64(4), pm.Scope.Stats().Blocks)
			return nil
		}))
	})
	t.Run("a group's memory lives in the group's directory", func(t *testing.T) {
		require.NoError(t, m.do(func(mgr *store.Manager) error {
			pm, err := m.principalMemory(mgr, "team")
			require.NoError(t, err)
			assert.Equal(t, "group:team", pm.PID)
			assert.Equal(t, models.Group, pm.Kind)
			return nil
		}))
	})
	t.Run("an unknown principal is no principal", func(t *testing.T) {
		require.NoError(t, m.do(func(mgr *store.Manager) error {
			_, err := m.principalMemory(mgr, "group:nobody")
			assert.ErrorIs(t, err, models.ErrNoPrincipal)
			return nil
		}))
	})
}

func TestModelRunner_languageModel(t *testing.T) {
	t.Run("an empty id is invalid", func(t *testing.T) {
		_, _, _, err := testRunner(t).languageModel(context.Background(), "")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown model is not found", func(t *testing.T) {
		_, _, _, err := testRunner(t).languageModel(context.Background(), "nope")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("a model without a language runner is the wrong kind", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, _, _, err := mr.languageModel(context.Background(), "e")
		assert.ErrorIs(t, err, model.ErrKind)
	})
	t.Run("a language model returns its runner and checkpoint", func(t *testing.T) {
		mr := testRunner(t)
		e := &llmEngine{}
		addFake(mr, "llm", model.KIND_COMPLETION, e)
		r, path, done, err := mr.languageModel(context.Background(), "llm")
		require.NoError(t, err)
		done()
		assert.Same(t, e.r, r)
		assert.Equal(t, "/models/llm", path)
	})
}

func TestModelRunner_memoryRunnerOptions(t *testing.T) {
	t.Run("the device options of the runner with one sequence and the adapter branch", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU, GPULimitMB: 77, Verbose: true})
		require.NoError(t, err)
		defer func() { _ = mr.Close(context.Background()) }()
		o := mr.memoryRunnerOptions(8, []string{"attn_q"}, 3)
		assert.Equal(t, gpuer.PLATFORM_CPU, o.Platform)
		assert.Equal(t, 77, o.GPULimitMB)
		assert.True(t, o.Verbose)
		assert.Equal(t, 1, o.KVCacheSeqs)
		assert.Equal(t, memoryContextLength, o.ContextLength)
		assert.Equal(t, 8, o.LoRARank)
		assert.Equal(t, []string{"attn_q"}, o.LoRATargets)
		assert.Equal(t, 3, o.LoRAMinLayer)
	})
}

func TestModelRunner_createMemoryCompletion(t *testing.T) {
	ctx := context.Background()
	t.Run("a set without a user is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		_, err := mr.createMemoryCompletion(ctx, &model.CompletionSet{Model: "llm", Items: []model.Completion{{Prompt: "hi"}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an image is invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		_, err := mr.createMemoryCompletion(ctx, &model.CompletionSet{Model: "llm", User: "alice", Items: []model.Completion{{Prompt: "hi", Images: []string{"a.png"}}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("without a memory directory the call is invalid", func(t *testing.T) {
		_, err := testRunner(t).createMemoryCompletion(ctx, &model.CompletionSet{Model: "llm", User: "alice", Items: []model.Completion{{Prompt: "hi"}}}, nil)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown model is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, nil)
		_, err := mr.createMemoryCompletion(ctx, &model.CompletionSet{Model: "nope", User: "alice", Items: []model.Completion{{Prompt: "hi"}}}, nil)
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("every item is a turn of the user's conversation", func(t *testing.T) {
		dir := t.TempDir()
		mr := openMemory(t, dir)
		addTinyLLM(t, mr, "llm")
		var tokens []model.Token
		c := &model.CompletionSet{Model: "llm", User: "alice", MaxTokens: 3,
			Items: []model.Completion{{Prompt: "abc def ghi"}, {Prompt: "jkl mno", MaxTokens: 2}}}
		out, err := mr.createMemoryCompletion(ctx, c, func(tk model.Token) { tokens = append(tokens, tk) })
		require.NoError(t, err)
		require.Len(t, out.Items, 2)
		assert.Empty(t, c.Items[0].Text, "the input set is not changed")
		assert.Greater(t, out.Stats.PromptTokens, 0)
		assert.Greater(t, out.Stats.OutputTokens, 0)
		assert.LessOrEqual(t, out.Stats.OutputTokens, 5)
		assert.NotEmpty(t, tokens)
		for _, tk := range tokens {
			assert.Contains(t, []int{0, 1}, tk.Item)
		}
		_, err = os.Stat(store.UserStateDir(dir, "alice"))
		assert.NoError(t, err, "the turns are stored in the user's stream")
		st, err := mr.GetStat(ctx, "alice", model.StatOptions{})
		require.NoError(t, err)
		assert.NotNil(t, st.User, "alice is a person of the memory now")
	})
}

func Test_memorySampling(t *testing.T) {
	t.Run("every field is carried over", func(t *testing.T) {
		s := memorySampling(&model.Sampling{Temperature: 0.5, TopK: 3, TopP: 0.9, MinP: 0.1, RepetitionPenalty: 1.1, FrequencyPenalty: 0.2, PresencePenalty: 0.3, Seed: 7})
		assert.Equal(t, float32(0.5), float32(s.Temperature))
		assert.Equal(t, 3, s.TopK)
		assert.InDelta(t, 0.9, s.TopP, 1e-6)
		assert.InDelta(t, 0.1, s.MinP, 1e-6)
		assert.InDelta(t, 1.1, s.RepetitionPenalty, 1e-6)
		assert.InDelta(t, 0.2, s.FrequencyPenalty, 1e-6)
		assert.InDelta(t, 0.3, s.PresencePenalty, 1e-6)
		assert.Equal(t, int64(7), s.Seed)
	})
}

func TestModelRunner_EvaluateMemory(t *testing.T) {
	ctx := context.Background()
	t.Run("an unknown mode is invalid", func(t *testing.T) {
		_, err := testRunner(t).EvaluateMemory(ctx, &model.MemoryEvaluation{Mode: "nope"})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).EvaluateMemory(ctx, &model.MemoryEvaluation{Mode: "recall", Model: "nope"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("a suite that needs a model is skipped without one", func(t *testing.T) {
		out, err := testRunner(t).EvaluateMemory(ctx, &model.MemoryEvaluation{Mode: "recall"})
		require.NoError(t, err)
		assert.Equal(t, "skipped", out.Verdict)
		assert.Contains(t, out.Report, "recall")
	})
}
