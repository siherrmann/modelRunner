package brain

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/memory/filler"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func atomsOf(origin string, seed ...int) []models.SourceAtom {
	var out []models.SourceAtom
	for i, s := range seed {
		txt := tinyWord(200, s)
		out = append(out, models.SourceAtom{Hash: "h" + txt[:12], Text: txt, Origin: origin, Seq: i})
	}
	return out
}

type fakeSource []models.SourceAtom

func (f fakeSource) Atoms(context.Context) ([]models.SourceAtom, error) { return f, nil }

// The text store is fed by SyncAtoms(want) only: new origins are woven, an unchanged set does nothing, a changed origin is replaced exactly, a vanished one is taken back.
func TestSyncAtomsIsIdempotentAndRemovable(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	e, _ := tinyTextMemory(t, gpuer.PLATFORM_CPU, dir, 0)
	defer e.Close()
	glob := []string{"global"}

	want := append(atomsOf("docs/a.md", 1, 2), atomsOf("docs/b.md", 3)...)
	rep, err := e.SyncAtoms(ctx, "", glob, want)
	require.NoError(t, err)
	require.Equal(t, 2, rep.Origins)
	require.Equal(t, 2, rep.Added)
	require.Equal(t, 3, rep.AtomsNew)
	require.Equal(t, 2, rep.Ingest.Docs)
	require.Greater(t, rep.Ingest.NewBlocks, 0)

	// the same set again: no work
	rep, err = e.SyncAtoms(ctx, "", glob, want)
	require.NoError(t, err)
	require.Equal(t, models.AtomSyncReport{Origins: 2, Unchanged: 2}, rep)

	// a changed origin is replaced
	changed := append(atomsOf("docs/a.md", 1, 4), atomsOf("docs/b.md", 3)...)
	rep, err = e.SyncAtoms(ctx, "", glob, changed)
	require.NoError(t, err)
	require.Equal(t, 1, rep.Replaced)
	require.Equal(t, 1, rep.Unchanged)
	require.Equal(t, 1, rep.AtomsNew)
	require.Equal(t, 1, rep.AtomsGone)

	// the text is retrievable (global scope) ...
	r, err := e.Chat(ctx, "carol", tinyWord(200, 4), ChatOptions{MaxTokens: 2, Ephemeral: true})
	require.NoError(t, err)
	require.True(t, r.Probed)
	require.NotEmpty(t, e.last.Results)
	require.Equal(t, models.Global, e.last.Results[0].Kind)

	// ... and a document that left the wanted set is taken back, exactly; the state survives a restart
	rep, err = e.SyncAtoms(ctx, "", glob, atomsOf("docs/b.md", 3))
	require.NoError(t, err)
	require.Equal(t, 1, rep.Removed)
	require.Equal(t, 2, rep.AtomsGone)
	rep, err = e.SyncAtoms(ctx, "", glob, atomsOf("docs/b.md", 3))
	require.NoError(t, err)
	require.Equal(t, models.AtomSyncReport{Origins: 1, Unchanged: 1}, rep)
	st, err := filler.ReadAtomState(dir)
	require.NoError(t, err)
	require.Len(t, st.Scopes["global"], 1)
	require.Contains(t, st.Scopes["global"], "docs/b.md")

	// nothing wanted: everything is taken back and the scope disappears from the state
	rep, err = e.SyncAtoms(ctx, "", glob, nil)
	require.NoError(t, err)
	require.Equal(t, 1, rep.Removed)
	st, err = filler.ReadAtomState(dir)
	require.NoError(t, err)
	require.Empty(t, st.Scopes)
}

// A sync owns the scopes it names: atoms for another scope are refused, and a sync of one scope never takes back another.
func TestSyncAtomsOwnsOnlyItsScopes(t *testing.T) {
	ctx := context.Background()
	e, _ := tinyTextMemory(t, gpuer.PLATFORM_CPU, t.TempDir(), 0)
	defer e.Close()
	_, err := e.SyncAtoms(ctx, "", []string{"global"}, atomsOf("a.md", 1))
	require.NoError(t, err)
	_, err = e.SyncAtoms(ctx, "", []string{"group:team"}, atomsOf("a.md", 1))
	require.ErrorContains(t, err, "does not own")
	rep, err := e.SyncAtoms(ctx, "", []string{"group:team"}, nil)
	require.NoError(t, err)
	require.Equal(t, 0, rep.Removed, "global stays")
	rep, err = e.SyncAtoms(ctx, "", []string{"global"}, atomsOf("a.md", 1))
	require.NoError(t, err)
	require.Equal(t, 1, rep.Unchanged)
}

var _ models.AtomSource = fakeSource(nil)

func TestEndless_SyncAtoms(t *testing.T) {
	t.Run("without the structure index the atoms are stored all the same", func(t *testing.T) {
		e := tinyMemory(t)
		createCrew(t, e)
		e.Struct = false
		atoms := atomsOf("doc", 1, 2)
		for i := range atoms {
			atoms[i].Scope = "group:crew"
		}
		_, err := e.SyncAtoms(context.Background(), "bob", []string{"group:crew"}, atoms)
		require.NoError(t, err)
		st, err := e.PrincipalStats("group:crew")
		require.NoError(t, err)
		assert.Positive(t, st.Blocks)
		assert.Nil(t, e.mem.CachedGroup("group:crew"))
	})
}
