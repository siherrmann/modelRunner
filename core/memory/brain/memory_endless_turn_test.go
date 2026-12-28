package brain

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/models"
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
	t.Run("a message that does not fit the context is an error and leaves no trace", func(t *testing.T) {
		e := tinyMemory(t)
		_, err := e.Chat(context.Background(), "alice", tinyWord(2000, 1), ChatOptions{MaxTokens: 3})
		assert.ErrorContains(t, err, "the context holds")
		assert.Zero(t, e.StreamTokens())
	})
	t.Run("a cancelled turn is an error and leaves no trace", func(t *testing.T) {
		e := tinyMemory(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := e.Chat(ctx, "alice", "hello", ChatOptions{MaxTokens: 3})
		assert.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, e.StreamTokens())
	})
	t.Run("old turns leave the prompt when the context is full", func(t *testing.T) {
		e := tinyMemory(t)
		for i := 0; i < 20; i++ {
			require.NoError(t, e.AppendTurns("alice", [][2]string{{tinyWord(60, i), tinyWord(60, 50+i)}}))
		}
		r, err := e.Chat(context.Background(), "alice", tinyWord(20, 99), ChatOptions{MaxTokens: 3})
		require.NoError(t, err)
		assert.LessOrEqual(t, r.Prompt+3, 1024)
		assert.Positive(t, e.stm.HotStart)
		assert.Len(t, e.stm.Turns, 21, "the stream keeps them")
	})
	t.Run("a group the user is no member of is refused", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		_, err := e.Chat(context.Background(), "alice", "hello", ChatOptions{MaxTokens: 2, Groups: []string{"crew"}})
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("an exchange cannot be shared into a foreign group", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		_, err := e.Chat(context.Background(), "alice", "hello", ChatOptions{MaxTokens: 2, ShareTo: []string{"crew"}})
		assert.Error(t, err)
		st, err := e.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Zero(t, st.Blocks)
	})
	t.Run("a sampled turn streams its pieces", func(t *testing.T) {
		e := tinyMemory(t)
		var sb strings.Builder
		r, err := e.Chat(context.Background(), "alice", "hello", ChatOptions{MaxTokens: 4, Sampling: &text.SamplingConfig{Temperature: 0.7, TopP: 0.9}, OnToken: func(p string) { sb.WriteString(p) }})
		require.NoError(t, err)
		assert.Equal(t, r.Answer, sb.String())
		assert.Positive(t, r.TTFT)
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
	t.Run("a closed store is an error", func(t *testing.T) {
		e := openTinyText(t, tinyFlint(t), t.TempDir(), 0)
		require.NoError(t, e.Close())
		assert.Error(t, e.DeleteConversation("alice"))
	})
}

func TestEndless_ChatTokens(t *testing.T) {
	t.Run("answers like the turn of the decoded text", func(t *testing.T) {
		e := tinyMemory(t)
		ids, err := e.plainEnc("hello")
		require.NoError(t, err)
		s, err := e.MR.Tokenizer.Decode(ids)
		require.NoError(t, err)
		a, err := e.ChatTokens(context.Background(), "alice", ids, ChatOptions{MaxTokens: 3, Ephemeral: true})
		require.NoError(t, err)
		b, err := e.Chat(context.Background(), "alice", s, ChatOptions{MaxTokens: 3, Ephemeral: true})
		require.NoError(t, err)
		assert.Equal(t, b.Answer, a.Answer)
		assert.Zero(t, e.StreamTokens(), "an ephemeral turn leaves no trace")
	})
}
