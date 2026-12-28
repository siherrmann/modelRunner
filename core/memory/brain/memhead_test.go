package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenMemHead(t *testing.T) {
	t.Run("the runner reads the head until it is closed", func(t *testing.T) {
		mr := tinyFlint(t)
		done, err := OpenMemHead(mr, writtenHead(t, mr))
		require.NoError(t, err)
		assert.NotNil(t, mr.MemHead)
		require.NoError(t, done())
		assert.Nil(t, mr.MemHead)
	})
	t.Run("a damaged table is an error and attaches nothing", func(t *testing.T) {
		mr := tinyFlint(t)
		_, err := OpenMemHead(mr, brokenHead(t))
		assert.Error(t, err)
		assert.Nil(t, mr.MemHead)
	})
}

func TestEndless_attachMemHead(t *testing.T) {
	t.Run("no directory attaches nothing", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.attachMemHead(""))
		assert.Nil(t, e.head)
	})
	t.Run("a damaged table is an error", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Error(t, e.attachMemHead(brokenHead(t)))
		assert.Nil(t, e.head)
	})
	t.Run("a turn runs with the attached head", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.attachMemHead(writtenHead(t, e.MR)))
		r, err := e.Chat(context.Background(), "alice", "hello", ChatOptions{MaxTokens: 3})
		require.NoError(t, err)
		assert.NotEmpty(t, r.Answer)
	})
}

func TestEndless_closeMemHead(t *testing.T) {
	t.Run("without a head the error so far stays", func(t *testing.T) {
		assert.ErrorIs(t, (&Endless{}).closeMemHead(assert.AnError), assert.AnError)
	})
	t.Run("frees the head and keeps the first error", func(t *testing.T) {
		e := tinyMemory(t)
		dir := writtenHead(t, e.MR)
		require.NoError(t, e.attachMemHead(dir))
		require.NoError(t, e.closeMemHead(nil))
		assert.Nil(t, e.head)
		require.NoError(t, e.attachMemHead(dir))
		assert.ErrorIs(t, e.closeMemHead(assert.AnError), assert.AnError)
		assert.Nil(t, e.head)
	})
}

func TestEndless_MemHead(t *testing.T) {
	t.Run("is nil while off and for a store without places", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Nil(t, e.MemHead())
		require.NoError(t, e.attachMemHead(t.TempDir()))
		assert.Nil(t, e.MemHead())
	})
	t.Run("is the head of a written store", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.attachMemHead(writtenHead(t, e.MR)))
		assert.NotNil(t, e.MemHead())
	})
}
