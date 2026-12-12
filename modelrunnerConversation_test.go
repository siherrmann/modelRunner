package modelrunner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_DeleteConversation(t *testing.T) {
	ctx := context.Background()
	t.Run("the user's stream is deleted, the group keeps what the user wrote", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		_, err := mr.UpdateMember(ctx, &model.Member{Principal: "team", User: "bob", Role: model.ROLE_ADMIN})
		require.NoError(t, err)
		require.NoError(t, mr.DeleteConversation(ctx, "alice"))
		_, err = mr.GetPrincipal(ctx, "user:alice")
		assert.ErrorIs(t, err, model.ErrNotFound)
		p, err := mr.GetPrincipal(ctx, "team")
		require.NoError(t, err)
		assert.Equal(t, int64(2), p.Blocks)
	})
	t.Run("the last admin of a group keeps the conversation", func(t *testing.T) {
		mr, _ := memoryRunner(t, seedTeam)
		assert.ErrorIs(t, mr.DeleteConversation(ctx, "alice"), model.ErrInvalid)
	})
	t.Run("the conversation of a turn runtime is deleted", func(t *testing.T) {
		mr := openMemory(t, t.TempDir())
		addTinyLLM(t, mr, "llm")
		_, err := mr.createMemoryCompletion(ctx, &model.CompletionSet{Model: "llm", User: "alice", MaxTokens: 2, Items: []model.Completion{{Prompt: "abc def"}}}, nil)
		require.NoError(t, err)
		require.NoError(t, mr.DeleteConversation(ctx, "alice"))
		_, err = mr.GetStat(ctx, "alice", model.StatOptions{})
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
	t.Run("a directory without a store is not found", func(t *testing.T) {
		assert.ErrorIs(t, openMemory(t, t.TempDir()).DeleteConversation(ctx, "alice"), model.ErrNotFound)
	})
}
