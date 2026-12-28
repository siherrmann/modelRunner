package brain

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestDefaultTurnOptions(t *testing.T) {
	t.Run("agree with the defaults of the memory", func(t *testing.T) {
		cfg, err := DefaultTurnOptions().Config("dir")
		require.NoError(t, err)
		assert.Equal(t, DefaultEndlessConfig("dir").withDefaults(), cfg.withDefaults())
	})
}

func TestTurnOptions_Config(t *testing.T) {
	t.Run("needs a directory", func(t *testing.T) {
		_, err := DefaultTurnOptions().Config("")
		assert.ErrorContains(t, err, "--dir DIR (the memory directory) is required")
	})
	t.Run("every knob reaches its field", func(t *testing.T) {
		cfg, err := TurnOptions{Admit: 5, NoAdmit: true, Recall: 6, Summaries: 7, Map: 8, NoThink: true, Hot: 9, Chunk: 10}.Config("dir")
		require.NoError(t, err)
		assert.Equal(t, EndlessConfig{Dir: "dir", AdmitK: 5, RecallText: 6, RecallSummaries: 7, Orientation: 8, NoThink: true, HotTokens: 9, ChunkTokens: 10}, cfg)
	})
}

func TestTurnOptions_Open(t *testing.T) {
	mr := tinyFlint(t)
	t.Run("a turn runs with the plain options", func(t *testing.T) {
		e, err := DefaultTurnOptions().Open(mr, t.TempDir())
		require.NoError(t, err)
		defer func() { _ = e.Close() }()
		assert.Zero(t, e.DraftTokens)
		r, err := e.Chat(context.Background(), "alice", "hello", ChatOptions{MaxTokens: 2})
		require.NoError(t, err)
		assert.NotEmpty(t, r.Answer)
	})
	t.Run("brain enables the drafts with the default window", func(t *testing.T) {
		o := DefaultTurnOptions()
		o.Speculative = []string{"brain"}
		e, err := o.Open(mr, t.TempDir())
		require.NoError(t, err)
		defer func() { _ = e.Close() }()
		assert.Equal(t, 8, e.DraftTokens)
		a := tinyWord(40, 4)
		require.NoError(t, e.AppendTurns("alice", [][2]string{{a, a}}))
		ctx, err := e.plainEnc("User: " + a[:20])
		require.NoError(t, err)
		assert.Positive(t, e.Draft(ctx, 8).Len())
	})
	t.Run("a given window stays", func(t *testing.T) {
		o := DefaultTurnOptions()
		o.Speculative, o.Draft = []string{"off"}, 5
		e, err := o.Open(mr, t.TempDir())
		require.NoError(t, err)
		defer func() { _ = e.Close() }()
		assert.Equal(t, 5, e.DraftTokens)
	})
	t.Run("attaches the head store", func(t *testing.T) {
		o := DefaultTurnOptions()
		o.MemHeadStore = writtenHead(t, mr)
		e, err := o.Open(mr, t.TempDir())
		require.NoError(t, err)
		assert.NotNil(t, e.MemHead())
		require.NoError(t, e.Close())
		assert.Nil(t, e.MemHead())
	})
	t.Run("a damaged head store closes the memory again", func(t *testing.T) {
		o, dir := DefaultTurnOptions(), t.TempDir()
		o.MemHeadStore = brokenHead(t)
		_, err := o.Open(mr, dir)
		require.Error(t, err)
		e, err := DefaultTurnOptions().Open(mr, dir)
		require.NoError(t, err, "the directory is free")
		assert.NoError(t, e.Close())
	})
	t.Run("no directory and a foreign directory are errors", func(t *testing.T) {
		_, err := DefaultTurnOptions().Open(mr, "")
		assert.Error(t, err)
		dir := t.TempDir()
		writeText(t, dir, models.FormatFile, "something else")
		_, err = DefaultTurnOptions().Open(mr, dir)
		assert.Error(t, err)
		assert.FileExists(t, filepath.Join(dir, models.FormatFile))
	})
}
