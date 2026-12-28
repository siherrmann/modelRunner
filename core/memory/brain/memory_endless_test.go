package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestEndlessConfig_withDefaults(t *testing.T) {
	t.Run("fills only what is unset", func(t *testing.T) {
		assert.Equal(t, EndlessConfig{AdmitK: 48, RecallWindow: 80, ChunkTokens: 1024}, EndlessConfig{}.withDefaults())
		set := EndlessConfig{AdmitK: 1, RecallWindow: 2, ChunkTokens: 3}
		assert.Equal(t, set, set.withDefaults())
	})
}

func TestEndless_turnTokens(t *testing.T) {
	t.Run("grows with the exchange", func(t *testing.T) {
		e := tinyMemory(t)
		short := e.turnTokens("a", "b")
		assert.Positive(t, short)
		assert.Equal(t, short+20, e.turnTokens("a"+tinyWord(20, 1), "b"))
	})
}

func TestEndless_WriteStats(t *testing.T) {
	t.Run("counts the blocks of the streams and of the global documents", func(t *testing.T) {
		e := tinyMemory(t)
		assert.Zero(t, e.WriteStats().BlocksAppended)
		for i := 0; i < 8; i++ {
			require.NoError(t, e.AppendTurns("alice", [][2]string{{tinyWord(60, i), tinyWord(60, 50+i)}}))
		}
		in, err := e.IngestGlobal(context.Background(), []models.Document{{ID: "doc", Version: 1, Text: tinyWord(300, 9)}})
		require.NoError(t, err)
		st := e.WriteStats()
		assert.Equal(t, e.StoredBlocks(), st.BlocksAppended)
		assert.Positive(t, st.BlocksAppended)
		assert.Equal(t, in.NewBlocks, st.GlobalBlocks)
		assert.Positive(t, st.GlobalBlocks)
	})
}

func TestEndless_Suspend(t *testing.T) {
	t.Run("nobody is active afterwards and the stream comes back", func(t *testing.T) {
		e := tinyMemory(t)
		require.NoError(t, e.Suspend(), "nobody active")
		require.NoError(t, e.AppendTurns("alice", [][2]string{{"hello", "world"}}))
		log := append([]int32(nil), e.streamLog()...)
		require.NoError(t, e.Suspend())
		assert.Empty(t, e.ActingUser())
		assert.Nil(t, e.Context())
		assert.Zero(t, e.StreamTokens())
		require.NoError(t, e.Activate("alice"))
		assert.Equal(t, log, e.streamLog())
	})
}
