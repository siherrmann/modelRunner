package brain

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEndless_EnableDrafting(t *testing.T) {
	t.Run("a second call keeps the index", func(t *testing.T) {
		e := tinyMemory(t)
		a := tinyWord(40, 4)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{a, a}}))
		require.NoError(t, e.EnableDrafting())
		ctx, err := e.plainEnc("User: " + a[:20])
		require.NoError(t, err)
		before := e.Draft(ctx, 16).Linear(6)
		require.NotEmpty(t, before)
		require.NoError(t, e.EnableDrafting())
		assert.Equal(t, before, e.Draft(ctx, 16).Linear(6))
	})
}

func TestEndless_Draft(t *testing.T) {
	t.Run("drafts the stored continuation", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.EnableDrafting())
		a := tinyWord(40, 4)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{a, tinyWord(30, 5)}}))
		ctx, err := e.plainEnc("User: " + a[:20])
		require.NoError(t, err)
		full, err := e.plainEnc("User: " + a)
		require.NoError(t, err)
		chain := e.Draft(ctx, 16).Linear(6)
		require.NotEmpty(t, chain)
		assert.Equal(t, full[len(ctx):len(ctx)+len(chain)], chain)
	})
	t.Run("without an index there is no draft", func(t *testing.T) {
		assert.Nil(t, tinyMemory(t).Draft([]int32{4, 5, 6}, 8))
	})
}
