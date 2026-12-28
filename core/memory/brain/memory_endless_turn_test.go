package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

func TestEndless_Chat(t *testing.T) {
	t.Run("a turn with a system line reports its decode statistics", func(t *testing.T) {
		e, _ := tinyTextMemory(t, gpuer.PLATFORM_CPU, t.TempDir(), 60)
		defer func() { _ = e.Close() }()
		r, err := e.Chat(context.Background(), "alice", tinyWord(20, 1), ChatOptions{MaxTokens: 3, System: "be brief", Speculative: []string{}})
		require.NoError(t, err)
		assert.NotEmpty(t, r.Answer)
		assert.Greater(t, r.Stats.DecodeTokens, 0)
		assert.LessOrEqual(t, r.Stats.DecodeTokens, 3)
	})
}

func TestEndless_DeleteConversation(t *testing.T) {
	t.Run("no active context acts as a group afterwards", func(t *testing.T) {
		e, _ := tinyTextMemory(t, gpuer.PLATFORM_CPU, t.TempDir(), 60)
		defer func() { _ = e.Close() }()
		require.NoError(t, e.Append(context.Background(), "alice", []int32{1}))
		require.NoError(t, e.Activate("alice"))
		e.acting = []string{"group:crew"}
		require.NoError(t, e.DeleteConversation("alice"))
		assert.Empty(t, e.acting)
		assert.NoDirExists(t, e.userDirOf("alice"))
	})
}
