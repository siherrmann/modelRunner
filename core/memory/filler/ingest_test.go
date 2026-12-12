package filler

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestDocuments(t *testing.T) {
	t.Run("stores the documents with the default worker count", func(t *testing.T) {
		f := newFiller(t, 512)
		_, sc := globalScope(t, f)
		docs := []models.Document{{ID: "a", Version: 1, Text: "alpha"}, {ID: "b", Version: 1, Text: "beta"}}
		st, err := Documents(sc, docs, f.Weave, 0)
		require.NoError(t, err)
		assert.Equal(t, 2, st.Docs)
		assert.Equal(t, 2, st.Blocks)
		assert.Equal(t, 2, st.NewBlocks)
		assert.EqualValues(t, len("[a] alpha")+len("[b] beta"), st.Tokens)
	})
}

func TestDocumentsBy(t *testing.T) {
	t.Run("calls the ingest hook in document order", func(t *testing.T) {
		f := newFiller(t, 512)
		_, sc := globalScope(t, f)
		var order []string
		sc.IngestHook = func(d models.Document, refs []models.Ref, bl []*models.Block) {
			order = append(order, d.ID)
			assert.Len(t, refs, len(bl))
		}
		docs := []models.Document{{ID: "c", Text: "c"}, {ID: "a", Text: "a"}, {ID: "b", Text: "b"}}
		st, err := DocumentsBy(sc, 0, docs, f.Weave, 2)
		require.NoError(t, err)
		assert.Equal(t, []string{"c", "a", "b"}, order)
		assert.Equal(t, 3, st.Docs)
		assert.Positive(t, st.TokensPerSec)
	})
	t.Run("no documents give empty stats", func(t *testing.T) {
		f := newFiller(t, 512)
		_, sc := globalScope(t, f)
		st, err := DocumentsBy(sc, 0, nil, f.Weave, 1)
		require.NoError(t, err)
		assert.Equal(t, 0, st.Docs)
	})
	t.Run("a weave error stops the ingest", func(t *testing.T) {
		f := newFiller(t, 512)
		_, sc := globalScope(t, f)
		boom := errors.New("boom")
		weave := func(d models.Document) ([]*models.Block, error) {
			if d.ID == "bad" {
				return nil, boom
			}
			return f.Weave(d)
		}
		st, err := DocumentsBy(sc, 0, []models.Document{{ID: "ok", Text: "x"}, {ID: "bad", Text: "y"}}, weave, 1)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "weave bad")
		assert.Equal(t, 1, st.Docs)
	})
	t.Run("a store error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		_, sc := globalScope(t, f)
		require.NoError(t, f.Mgr.Close())
		_, err := DocumentsBy(sc, 0, []models.Document{{ID: "a", Text: "x"}}, f.Weave, 1)
		assert.ErrorIs(t, err, models.ErrClosed)
	})
}

func TestInto(t *testing.T) {
	t.Run("ingests into a group the user writes in", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		c, err := f.Mgr.Context(models.Principal{User: "alice"})
		require.NoError(t, err)
		st, err := Into(c, "team", []models.Document{{ID: "d", Text: "group text"}}, f.Weave, 1)
		require.NoError(t, err)
		assert.Equal(t, 1, st.Docs)
	})
	t.Run("a target without write access is denied", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		c, err := f.Mgr.Context(models.Principal{User: "bob"})
		require.NoError(t, err)
		_, err = Into(c, "team", []models.Document{{ID: "d", Text: "x"}}, f.Weave, 1)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestIngestGlobal(t *testing.T) {
	t.Run("a global writer ingests", func(t *testing.T) {
		f := newFiller(t, 512)
		c, _ := globalScope(t, f)
		st, err := IngestGlobal(c, []models.Document{{ID: "g", Text: "global"}}, f.Weave, 1)
		require.NoError(t, err)
		assert.Equal(t, 1, st.NewBlocks)
	})
	t.Run("without the global-writer role it is denied", func(t *testing.T) {
		f := newFiller(t, 512)
		c, err := f.Mgr.Context(models.Principal{})
		require.NoError(t, err)
		_, err = IngestGlobal(c, []models.Document{{ID: "g", Text: "global"}}, f.Weave, 1)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestFiller_IngestGlobal(t *testing.T) {
	// documents are woven in order, a newer version replaces the older one, the global hook sees the tokens
	t.Run("replaces versions and feeds the draft hook", func(t *testing.T) {
		f := newFiller(t, 512)
		var observed int
		f.ObserveGlobal = func(toks []int32) { observed += len(toks) }
		docs := []models.Document{
			{ID: "a", Version: 1, Text: strings.Repeat("QQQQ ", 80), Meta: map[string]string{"title": "A"}},
			{ID: "b", Version: 1, Text: strings.Repeat("bbbb ", 80), Meta: map[string]string{"title": "B"}},
		}
		st, err := f.IngestGlobal(context.Background(), docs)
		require.NoError(t, err)
		require.Equal(t, 2, st.Docs)
		require.Greater(t, st.NewBlocks, 2)
		require.Equal(t, len(docs[0].Text)+len(docs[1].Text), observed)
		require.Equal(t, st.NewBlocks, f.Stats().GlobalBlocks)
		n0 := blocks(f.Mem.Global())
		// version 2 of "a" replaces version 1 exactly: the block count stays, the old text is gone
		st2, err := f.IngestGlobal(context.Background(), []models.Document{{ID: "a", Version: 2, Text: strings.Repeat("WWWW ", 80), Meta: map[string]string{"title": "A"}}})
		require.NoError(t, err)
		require.Equal(t, 1, st2.Docs)
		require.Equal(t, n0, blocks(f.Mem.Global()))
		sn := f.Mem.Global().LexView()
		defer sn.Close()
		require.NotEmpty(t, sn.LexSearch(tokens("W"), 3))
		require.Empty(t, sn.LexSearch(tokens("Q"), 3))
	})
	t.Run("a weave error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		f.Enc = failTok{}
		_, err := f.IngestGlobal(context.Background(), []models.Document{{ID: "a", Text: FAIL_MARK}})
		assert.ErrorIs(t, err, errTok)
		assert.Equal(t, 0, f.Stats().GlobalBlocks)
	})
}

func TestFiller_IngestInto(t *testing.T) {
	t.Run("weaves into the principal", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		c, err := f.Mgr.Context(models.Principal{User: "alice"})
		require.NoError(t, err)
		st, err := f.IngestInto(c, "group:team", []models.Document{{ID: "d", Text: "team doc", Meta: map[string]string{"title": "T"}}})
		require.NoError(t, err)
		assert.Equal(t, 1, st.Docs)
		sc, err := f.Mgr.PrincipalScope("group:team")
		require.NoError(t, err)
		assert.NotEmpty(t, sc.LexSearch(tokens("[T] team doc"), 3))
	})
	t.Run("a reader is denied", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		c, err := f.Mgr.Context(models.Principal{User: "bob"})
		require.NoError(t, err)
		_, err = f.IngestInto(c, "group:team", []models.Document{{ID: "d", Text: "x"}})
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}
