package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func TestOpenEndlessAdmin(t *testing.T) {
	t.Run("opens what the runtime wrote, without a model", func(t *testing.T) {
		a, _ := crewAdmin(t)
		st, err := a.UserStats("alice")
		require.NoError(t, err)
		assert.Positive(t, st.Blocks)
		assert.Positive(t, st.Tokens)
		assert.Zero(t, a.GlobalStats().Blocks)
	})
	t.Run("a directory of an unknown format is refused", func(t *testing.T) {
		dir := t.TempDir()
		writeText(t, dir, models.FormatFile, "something else")
		_, err := OpenEndlessAdmin(dir)
		var fe *models.FormatError
		assert.ErrorAs(t, err, &fe)
	})
	t.Run("an empty directory is an error", func(t *testing.T) {
		_, err := OpenEndlessAdmin(t.TempDir())
		assert.Error(t, err)
	})
}

func TestEndlessAdmin_DeleteConversation(t *testing.T) {
	t.Run("deletes the stream and the state of the user only", func(t *testing.T) {
		a, crew := crewAdmin(t)
		require.DirExists(t, store.UserStateDir(a.dir, "alice"))
		n, err := a.DeleteConversation("alice")
		require.NoError(t, err)
		assert.Positive(t, n)
		assert.NoDirExists(t, store.UserStateDir(a.dir, "alice"))
		st, err := a.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Equal(t, crew, st.Blocks)
	})
	t.Run("a closed directory is an error", func(t *testing.T) {
		a, _ := crewAdmin(t)
		require.NoError(t, a.Close())
		_, err := a.DeleteConversation("alice")
		assert.Error(t, err)
	})
}

func TestEndlessAdmin_PrincipalStats(t *testing.T) {
	t.Run("an unknown principal is an error", func(t *testing.T) {
		a, _ := crewAdmin(t)
		_, err := a.PrincipalStats("group:nobody")
		assert.Error(t, err)
	})
}

func TestEndless_Append(t *testing.T) {
	t.Run("an empty user is refused", func(t *testing.T) {
		e := tinyMemory(t)
		assert.ErrorIs(t, e.Append(context.Background(), "", []int32{4}), models.ErrDenied)
		assert.Empty(t, e.ActingUser())
	})
	t.Run("no tokens activate nobody", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Append(context.Background(), "alice", nil))
		assert.Empty(t, e.ActingUser())
	})
	t.Run("the tokens are stored as they are", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Append(context.Background(), "alice", []int32{4, 5, 6}))
		require.NoError(t, e.Append(context.Background(), "alice", []int32{7}))
		assert.Equal(t, []int32{4, 5, 6, 7}, e.streamLog())
		assert.Equal(t, 4, e.StreamTokens())
	})
}

func TestOpenEndlessStatsOf(t *testing.T) {
	t.Run("an empty user has no stream", func(t *testing.T) {
		_, err := OpenEndlessStatsOf(tinyMemory(t), "")
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("counts the blocks of the stream of the user", func(t *testing.T) {
		e := tinyMemory(t)
		toks := make([]int32, 400)
		for i := range toks {
			toks[i] = int32(4 + i%20)
		}
		require.NoError(t, e.Append(context.Background(), "alice", toks))
		st, err := OpenEndlessStatsOf(e, "alice")
		require.NoError(t, err)
		assert.Equal(t, int64(e.StoredBlocks()), st.Blocks)
		assert.Positive(t, st.Blocks)
	})
}
