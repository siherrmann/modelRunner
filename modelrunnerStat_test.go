package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_GetStat(t *testing.T) {
	ctx := context.Background()
	t.Run("the format, the global scope and every principal", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		st, err := mr.GetStat(ctx, "", model.StatOptions{})
		require.NoError(t, err)
		assert.Equal(t, "store/2 tokenizer=t dim=8", st.Format)
		assert.Equal(t, int64(3), st.Global.Blocks)
		assert.Equal(t, int64(96), st.Global.Tokens)
		assert.Nil(t, st.User)
		assert.Empty(t, st.Map)
		got := map[string]int64{}
		for _, p := range st.Principals {
			got[p.Principal] = p.Store.Blocks
		}
		assert.Equal(t, map[string]int64{"group:team": 2, "user:alice": 4, "user:bob": 0}, got)
	})
	t.Run("a user's stream and the principals of the user", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		st, err := mr.GetStat(ctx, "bob", model.StatOptions{})
		require.NoError(t, err)
		require.NotNil(t, st.User)
		assert.Zero(t, st.User.Blocks)
		var ids []string
		for _, p := range st.Principals {
			ids = append(ids, p.Principal)
		}
		assert.Contains(t, ids, "group:team")
		assert.NotContains(t, ids, "user:alice")
	})
	t.Run("an unknown user is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.GetStat(ctx, "nobody", model.StatOptions{})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("the map of the global scope without a tokenizer", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		st, err := mr.GetStat(ctx, "", model.StatOptions{MapWords: 40})
		require.NoError(t, err)
		assert.Contains(t, st.Map, "- ")
		assert.Contains(t, st.Map, "t9")
	})
	t.Run("the map of a user's stream", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		st, err := mr.GetStat(ctx, "alice", model.StatOptions{MapWords: 40})
		require.NoError(t, err)
		assert.Contains(t, st.Map, "t1")
	})
	t.Run("the map needs the memory to itself", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		m, err := mr.memory()
		require.NoError(t, err)
		_, release, err := m.hold()
		require.NoError(t, err)
		defer release()
		_, err = mr.GetStat(ctx, "", model.StatOptions{MapWords: 40})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("negative map words are invalid", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.GetStat(ctx, "", model.StatOptions{MapWords: -1})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("an unknown model is not found", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.GetStat(ctx, "", model.StatOptions{Model: "nope"})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("the map closes an open turn runtime and the next turn opens it again", func(t *testing.T) {
		mr := openMemory(t, t.TempDir())
		addTinyLLM(t, mr, "llm")
		set := &model.CompletionSet{Model: "llm", User: "alice", MaxTokens: 2, Items: []model.Completion{{Prompt: "abc def"}}}
		_, err := mr.createMemoryCompletion(ctx, set, nil)
		require.NoError(t, err)
		st, err := mr.GetStat(ctx, "alice", model.StatOptions{MapWords: 20, Model: "llm"})
		require.NoError(t, err)
		require.NotNil(t, st.User)
		m, err := mr.memory()
		require.NoError(t, err)
		assert.Nil(t, m.end)
		_, err = mr.createMemoryCompletion(ctx, set, nil)
		assert.NoError(t, err)
	})
}

func Test_memory_stat(t *testing.T) {
	mr, _ := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("without words there is no map", func(t *testing.T) {
			st, err := m.stat(mgr, "alice", 0, tokenText)
			require.NoError(t, err)
			assert.Equal(t, int64(4), st.User.Blocks)
			assert.Empty(t, st.Map)
		})
		t.Run("a directory without a format file fails", func(t *testing.T) {
			_, err := (&memory{dir: t.TempDir()}).stat(mgr, "", 0, tokenText)
			assert.Error(t, err)
		})
		return nil
	}))
}

func Test_orientationMap(t *testing.T) {
	mr, dir := memoryRunner(t, seedTeam)
	m, err := mr.memory()
	require.NoError(t, err)
	require.NoError(t, m.do(func(mgr *store.Manager) error {
		t.Run("the ingest hook of the global scope is put back", func(t *testing.T) {
			called := false
			mgr.Global().IngestHook = func(models.Document, []models.Ref, []*models.Block) { called = true }
			out, err := orientationMap(mgr, dir, "", nil, 30, tokenText)
			require.NoError(t, err)
			assert.NotEmpty(t, out)
			mgr.Global().IngestHook(models.Document{}, nil, nil)
			assert.True(t, called)
		})
		t.Run("the hook of a user's scope is put back", func(t *testing.T) {
			sc, err := mgr.PrincipalScope("user:alice")
			require.NoError(t, err)
			out, err := orientationMap(mgr, dir, "alice", sc, 30, tokenText)
			require.NoError(t, err)
			assert.NotEmpty(t, out)
			assert.Nil(t, sc.IngestHook)
		})
		return nil
	}))
}

func Test_storeStat(t *testing.T) {
	t.Run("the sizes of a scope", func(t *testing.T) {
		got := storeStat(models.Stats{Blocks: 1, Tokens: 2, Runs: 3, DiskBytes: 4, Epoch: 5, WALBytes: 9})
		assert.Equal(t, model.StoreStat{Blocks: 1, Tokens: 2, Runs: 3, DiskBytes: 4, Epoch: 5}, got)
	})
}

func Test_tokenText(t *testing.T) {
	t.Run("tokens are written as their ids", func(t *testing.T) {
		assert.Equal(t, "t1 t22 t333", tokenText([]int32{1, 22, 333}))
	})
	t.Run("no tokens are no text", func(t *testing.T) {
		assert.Empty(t, tokenText(nil))
	})
}
