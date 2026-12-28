package store

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cardView is a view in which only the source hidden.txt is gone.
func cardView() *CardView {
	return NewCardView(buildIndex(map[string]string{
		"proj/a/one.txt":    "Quokkaville plan\n\nsee proj/b\n",
		"proj/b/two.txt":    "Second title\n\nQuokkaville\n",
		"proj/b/hidden.txt": "Hidden title\n\nQuokkaville\n",
	}), func(n string) bool { return n != "proj/b/hidden.txt" })
}

func TestMemory_cardFile(t *testing.T) {
	t.Run("a memory without a directory has no file", func(t *testing.T) { assert.Empty(t, ramMem().cardFile()) })
}

func TestMemory_noteCard(t *testing.T) {
	note := func(when string) *SourceCard {
		pm := &Memory{Kind: models.User, Dir: t.TempDir()}
		meta := map[string]string{}
		if when != "" {
			meta["time"] = when
		}
		pm.noteCard(models.Document{ID: "d", Version: 4, Text: "Title\n", Meta: meta}, []*models.Block{{Tokens: []int32{1, 2}}, {Tokens: []int32{3}}})
		c, _ := pm.cardIndex().Card("d", nil)
		return c
	}
	t.Run("size and version of the document", func(t *testing.T) {
		before := time.Now().UnixMilli()
		c := note("")
		require.NotNil(t, c)
		assert.Equal(t, uint32(4), c.Version)
		assert.Equal(t, int64(3), c.Tokens)
		assert.GreaterOrEqual(t, c.TimeMs, before)
	})
	t.Run("the time of the document in milliseconds", func(t *testing.T) {
		c := note("1234567890123")
		require.NotNil(t, c)
		assert.Equal(t, int64(1234567890123), c.TimeMs)
	})
	t.Run("the time of the document as RFC 3339", func(t *testing.T) {
		c := note("2022-03-05T10:00:00Z")
		require.NotNil(t, c)
		assert.Equal(t, time.Date(2022, 3, 5, 10, 0, 0, 0, time.UTC).UnixMilli(), c.TimeMs)
	})
	t.Run("an unreadable time is replaced by now", func(t *testing.T) {
		before := time.Now().UnixMilli()
		c := note("yesterday")
		require.NotNil(t, c)
		assert.GreaterOrEqual(t, c.TimeMs, before)
	})
	t.Run("a memory without a directory keeps the card in its index", func(t *testing.T) {
		pm := ramMem()
		ix := pm.cardIndex()
		pm.noteCard(models.Document{ID: "d", Text: "Title\n"}, nil)
		assert.Equal(t, 1, ix.Len())
	})
}

func TestSnapshot_Cards(t *testing.T) {
	t.Run("a memory without a store has no cards", func(t *testing.T) {
		assert.Nil(t, ramMem().Snapshot(SnapOpts{}).Cards())
	})
	t.Run("a second question at the same epoch reads the same index", func(t *testing.T) {
		e := openStructEnv(t, t.TempDir(), testCfg())
		defer e.m.Close()
		e.ingest(t, corpusDocs(1, 0, 2, 2))
		s := e.pm.LexView()
		defer s.Close()
		assert.Equal(t, 2, s.Cards().Totals().Sources)
		assert.Equal(t, 2, s.Cards().Totals().Sources)
	})
	t.Run("without a detokenizer missing cards are not built", func(t *testing.T) {
		m, dir := open(t, testCfg())
		_, _, err := m.Global().Add(mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "doc"})
		require.NoError(t, err)
		s := NewMemories(m, dir, nil).Global().LexView()
		defer s.Close()
		assert.Zero(t, s.Cards().Totals().Sources)
	})
}

func TestCsView_liveSources(t *testing.T) {
	t.Run("the stream is no document", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := contextOf(t, m, "alice").UserScope()
		_, err := sc.AppendStream([]*models.Block{mkBlock(nil, 1, 4, 10)})
		require.NoError(t, err)
		_, _, err = sc.Add(mkBlock(nil, 1, 4, 50), models.SourceMeta{Source: "doc"})
		require.NoError(t, err)
		v, err := sc.cs.acquire()
		require.NoError(t, err)
		defer v.release()
		assert.Equal(t, []string{"doc"}, v.liveSources())
	})
}

func TestCardView_ResolveSource(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) {
		assert.Equal(t, []string{"proj/b/two.txt"}, cardView().ResolveSource("two.txt"))
		assert.Empty(t, cardView().ResolveSource("hidden.txt"))
	})
}

func TestCardView_Named(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) {
		assert.Equal(t, []string{"proj/a/one.txt", "proj/b/two.txt"}, cardView().Named(".txt", 0))
	})
}

func TestCardView_Out(t *testing.T) {
	t.Run("directories the sources name", func(t *testing.T) {
		out := cardView().Out("proj/a")
		require.Len(t, out, 1)
		assert.Equal(t, "proj/b", out[0].Dir)
	})
}

func TestCardView_Where(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) {
		hits := cardView().Where("Quokkaville", 5)
		require.Len(t, hits, 2)
		assert.NotEqual(t, "proj/b/hidden.txt", hits[1].Name)
	})
}

func TestCardView_TermDF(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) { assert.Equal(t, 2, cardView().TermDF("Quokkaville")) })
}

func TestCardView_Titles(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) {
		hits := cardView().Titles("title", 5)
		require.Len(t, hits, 1)
		assert.Equal(t, "proj/b/two.txt", hits[0].Name)
	})
}

func TestCardView_Card(t *testing.T) {
	t.Run("live sources only", func(t *testing.T) {
		c, ok := cardView().Card("proj/b/two.txt")
		require.True(t, ok)
		assert.Equal(t, "Second title", c.Head[0])
		_, ok = cardView().Card("proj/b/hidden.txt")
		assert.False(t, ok)
	})
}
