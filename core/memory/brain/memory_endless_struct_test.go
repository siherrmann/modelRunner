package brain

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEndless_structText(t *testing.T) {
	t.Run("is the decoded text of the block", func(t *testing.T) {
		e := tinyMemory(t)
		ids, err := e.plainEnc("harbour")
		require.NoError(t, err)
		assert.Contains(t, e.structText(ids), "harbour")
		assert.Empty(t, e.structText(nil))
	})
}

func TestEndless_uidx(t *testing.T) {
	t.Run("the structure index belongs to the active user", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Nil(t, e.uidx())
		require.NoError(t, e.Activate("alice"))
		require.NotNil(t, e.uidx())
		assert.Equal(t, "user:alice", e.uidx().PID)
	})
}
