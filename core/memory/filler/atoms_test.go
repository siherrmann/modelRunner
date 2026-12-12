package filler

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

func Test_atomStatePath(t *testing.T) {
	t.Run("atoms.json in the directory", func(t *testing.T) {
		assert.Equal(t, filepath.Join("d", "atoms.json"), atomStatePath("d"))
	})
}

func TestReadAtomState(t *testing.T) {
	t.Run("no file gives an empty state", func(t *testing.T) {
		st, err := ReadAtomState(t.TempDir())
		require.NoError(t, err)
		assert.NotNil(t, st.Scopes)
		assert.Empty(t, st.Scopes)
	})
	t.Run("reads a saved state", func(t *testing.T) {
		dir := t.TempDir()
		want := &AtomState{Scopes: map[string]map[string]*OriginState{"global": {"o": {Fp: "fp", Version: 3, Atoms: []string{"h1"}}}}}
		require.NoError(t, saveAtomState(dir, want))
		st, err := ReadAtomState(dir)
		require.NoError(t, err)
		assert.Equal(t, want, st)
	})
	t.Run("a state without scopes gets an empty map", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(atomStatePath(dir), []byte(`{"scopes":null}`), 0o644))
		st, err := ReadAtomState(dir)
		require.NoError(t, err)
		assert.NotNil(t, st.Scopes)
	})
	t.Run("broken json is an error naming the file", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(atomStatePath(dir), []byte(`{`), 0o644))
		_, err := ReadAtomState(dir)
		assert.ErrorContains(t, err, atomStatePath(dir))
	})
	t.Run("an unreadable file is an error", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(atomStatePath(dir), 0o755))
		_, err := ReadAtomState(dir)
		assert.Error(t, err)
	})
}

func Test_saveAtomState(t *testing.T) {
	t.Run("writes the state and leaves no temporary file", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, saveAtomState(dir, &AtomState{Scopes: map[string]map[string]*OriginState{}}))
		_, err := os.Stat(atomStatePath(dir))
		assert.NoError(t, err)
		_, err = os.Stat(atomStatePath(dir) + ".tmp")
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})
	t.Run("a missing directory is an error", func(t *testing.T) {
		assert.Error(t, saveAtomState(filepath.Join(t.TempDir(), "missing"), &AtomState{}))
	})
	t.Run("a directory in the way of the rename is an error", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(atomStatePath(dir), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(atomStatePath(dir), "x"), nil, 0o644))
		assert.Error(t, saveAtomState(dir, &AtomState{}))
	})
}

func Test_normScope(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"", "global"},
		{"global", "global"},
		{"team", "group:team"},
		{"group:team", "group:team"},
		{"user:alice", "user:alice"},
	} {
		t.Run(tc.in, func(t *testing.T) {
			assert.Equal(t, tc.want, normScope(tc.in))
		})
	}
}

func Test_fingerprint(t *testing.T) {
	t.Run("stable and 24 hex digits", func(t *testing.T) {
		a := fingerprint([]string{"a", "b"})
		assert.Len(t, a, 24)
		assert.Equal(t, a, fingerprint([]string{"a", "b"}))
	})
	t.Run("the separator keeps hashes apart", func(t *testing.T) {
		assert.NotEqual(t, fingerprint([]string{"ab", "c"}), fingerprint([]string{"a", "bc"}))
		assert.NotEqual(t, fingerprint([]string{"a", "b"}), fingerprint([]string{"b", "a"}))
	})
}

func TestFiller_SyncAtoms(t *testing.T) {
	ctx := context.Background()
	t.Run("adds, keeps, replaces and removes global origins", func(t *testing.T) {
		f := newFiller(t, 512)
		dir := t.TempDir()
		tg := AtomTarget{Dir: dir, Scopes: []string{"global"}}
		a2 := atom("", "docs/a.md", 2, "second part")
		a2.Meta = map[string]string{"lang": "en"}
		want := []models.SourceAtom{
			a2,
			atom("global", "docs/a.md", 1, "first part"),
			{Hash: "b1", Text: "bravo text", Origin: "b", Meta: map[string]string{"title": "Bravo", "kind": "note"}},
			{Hash: "", Text: "no hash is skipped", Origin: "x"},
			{Hash: "blank", Text: "   ", Origin: "x"},
		}
		rep, err := f.SyncAtoms(ctx, tg, want)
		require.NoError(t, err)
		assert.Equal(t, 2, rep.Origins)
		assert.Equal(t, 2, rep.Added)
		assert.Equal(t, 3, rep.AtomsNew)
		assert.Equal(t, 2, rep.Ingest.Docs)
		assert.EqualValues(t, 2, blocks(f.Mem.Global()), "one block per origin")
		st, err := ReadAtomState(dir)
		require.NoError(t, err)
		require.Contains(t, st.Scopes["global"], "docs/a.md")
		assert.Equal(t, []string{"docs/a.md#first part", "docs/a.md#second part"}, st.Scopes["global"]["docs/a.md"].Atoms)
		v0 := st.Scopes["global"]["docs/a.md"].Version

		// the same set does no work
		rep, err = f.SyncAtoms(ctx, tg, want)
		require.NoError(t, err)
		assert.Equal(t, 2, rep.Unchanged)
		assert.Equal(t, 0, rep.Ingest.Docs)
		assert.Equal(t, 0, rep.AtomsNew)

		// a changed origin is replaced with a newer version, a gone origin is taken back
		rep, err = f.SyncAtoms(ctx, tg, []models.SourceAtom{atom("", "docs/a.md", 1, "first part"), atom("", "docs/a.md", 2, "changed part")})
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Replaced)
		assert.Equal(t, 1, rep.Removed)
		assert.Equal(t, 1, rep.AtomsNew)
		assert.Equal(t, 2, rep.AtomsGone)
		st, err = ReadAtomState(dir)
		require.NoError(t, err)
		assert.Greater(t, st.Scopes["global"]["docs/a.md"].Version, v0)
		assert.NotContains(t, st.Scopes["global"], "b")
		assert.EqualValues(t, 1, blocks(f.Mem.Global()), "the replaced origin keeps one block, the gone one has none")

		// an empty want empties the scope and drops it from the state
		rep, err = f.SyncAtoms(ctx, tg, nil)
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Removed)
		st, err = ReadAtomState(dir)
		require.NoError(t, err)
		assert.NotContains(t, st.Scopes, "global")
	})
	t.Run("syncs a principal scope and calls Prepare", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		dir := t.TempDir()
		var prepared []string
		tg := AtomTarget{Dir: dir, Actor: "alice", Scopes: []string{"team"}, Prepare: func(c *store.Context, pid string) error {
			prepared = append(prepared, pid)
			return nil
		}}
		rep, err := f.SyncAtoms(ctx, tg, []models.SourceAtom{atom("team", "t.md", 0, "team words")})
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Added)
		assert.Equal(t, []string{"group:team"}, prepared)
		sc, err := f.Mgr.PrincipalScope("group:team")
		require.NoError(t, err)
		assert.NotEmpty(t, sc.LexSearch(tokens("[t.md] team words"), 3))
		// a scope that is not listed is never touched
		rep, err = f.SyncAtoms(ctx, AtomTarget{Dir: dir, Scopes: []string{"global"}}, nil)
		require.NoError(t, err)
		assert.Equal(t, 0, rep.Removed)
		// taken back from the group
		rep, err = f.SyncAtoms(ctx, tg, nil)
		require.NoError(t, err)
		assert.Equal(t, 1, rep.Removed)
		assert.Empty(t, sc.LexSearch(tokens("[t.md] team words"), 3))
	})
	t.Run("an atom without origin is an error", func(t *testing.T) {
		f := newFiller(t, 512)
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: t.TempDir(), Scopes: []string{"global"}}, []models.SourceAtom{{Hash: "h", Text: "t"}})
		assert.ErrorContains(t, err, "has no origin")
	})
	t.Run("an atom for a scope the sync does not own is an error", func(t *testing.T) {
		f := newFiller(t, 512)
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: t.TempDir(), Scopes: []string{"global"}}, []models.SourceAtom{atom("team", "o", 0, "t")})
		assert.ErrorContains(t, err, "does not own")
	})
	t.Run("a broken state file is an error", func(t *testing.T) {
		f := newFiller(t, 512)
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(atomStatePath(dir), []byte("nope"), 0o644))
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: dir, Scopes: []string{"global"}}, nil)
		assert.Error(t, err)
	})
	t.Run("a global ingest error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		f.Enc = failTok{}
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: t.TempDir(), Scopes: []string{"global"}}, []models.SourceAtom{atom("", "o", 0, FAIL_MARK)})
		assert.ErrorIs(t, err, errTok)
	})
	t.Run("a principal ingest error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: t.TempDir(), Actor: "mallory", Scopes: []string{"team"}}, []models.SourceAtom{atom("team", "o", 0, "t")})
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a forget error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		dir := t.TempDir()
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: dir, Actor: "alice", Scopes: []string{"team"}}, []models.SourceAtom{atom("team", "o", 0, "t")})
		require.NoError(t, err)
		_, err = f.SyncAtoms(ctx, AtomTarget{Dir: dir, Actor: "mallory", Scopes: []string{"team"}}, nil)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a save error is returned", func(t *testing.T) {
		f := newFiller(t, 512)
		dir := filepath.Join(t.TempDir(), "missing")
		_, err := f.SyncAtoms(ctx, AtomTarget{Dir: dir, Scopes: []string{"global"}}, []models.SourceAtom{atom("", "o", 0, "t")})
		assert.Error(t, err)
	})
}

func TestFiller_ingestPrincipal(t *testing.T) {
	docs := []models.Document{{ID: "d", Text: strings.Repeat("p", 10)}}
	t.Run("weaves as the actor", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		st, err := f.ingestPrincipal(AtomTarget{Actor: "alice"}, "group:team", docs)
		require.NoError(t, err)
		assert.Equal(t, 1, st.Docs)
	})
	t.Run("a non member is denied", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		_, err := f.ingestPrincipal(AtomTarget{Actor: "mallory"}, "group:team", docs)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
	t.Run("a Prepare error stops the ingest", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		boom := errors.New("prepare")
		_, err := f.ingestPrincipal(AtomTarget{Actor: "alice", Prepare: func(*store.Context, string) error { return boom }}, "group:team", docs)
		assert.ErrorIs(t, err, boom)
	})
	t.Run("a reader may not write", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		_, err := f.ingestPrincipal(AtomTarget{Actor: "bob"}, "group:team", docs)
		assert.ErrorIs(t, err, models.ErrDenied)
	})
}

func TestFiller_forgetOrigin(t *testing.T) {
	t.Run("forgets a global origin", func(t *testing.T) {
		f := newFiller(t, 512)
		_, err := f.IngestGlobal(context.Background(), []models.Document{{ID: "o", Text: "gone soon"}})
		require.NoError(t, err)
		require.NoError(t, f.forgetOrigin(AtomTarget{}, "global", "o"))
		assert.EqualValues(t, 0, blocks(f.Mem.Global()))
	})
	t.Run("forgets an origin of a group", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		_, err := f.ingestPrincipal(AtomTarget{Actor: "alice"}, "group:team", []models.Document{{ID: "o", Text: "gone soon"}})
		require.NoError(t, err)
		require.NoError(t, f.forgetOrigin(AtomTarget{Actor: "alice"}, "group:team", "o"))
		sc, err := f.Mgr.PrincipalScope("group:team")
		require.NoError(t, err)
		assert.Empty(t, sc.LexSearch(tokens("gone"), 3))
	})
	t.Run("a non member is denied", func(t *testing.T) {
		f := newFiller(t, 512)
		newTeam(t, f)
		assert.ErrorIs(t, f.forgetOrigin(AtomTarget{Actor: "mallory"}, "group:team", "o"), models.ErrDenied)
	})
}
