package headstore

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/memhead"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDelta_Empty(t *testing.T) {
	t.Run("nothing to do", func(t *testing.T) {
		assert.True(t, Delta{}.Empty())
	})
	t.Run("any change counts", func(t *testing.T) {
		for _, d := range []Delta{{Add: []string{"a"}}, {Restore: []string{"a"}}, {Remove: []string{"a"}}} {
			assert.False(t, d.Empty(), "%+v", d)
		}
	})
}

func TestReadTable(t *testing.T) {
	t.Run("no file", func(t *testing.T) {
		tb, err := ReadTable(t.TempDir())
		assert.NoError(t, err)
		assert.Nil(t, tb)
	})
	t.Run("reads atoms.json", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "atoms.json", []byte(`{"version":1,"model":"m|1","dim":4,"vocab":8,"head_bytes":9,"atoms":{"h":{"tag":3,"places":2,"live":true}}}`))
		tb, err := ReadTable(dir)
		require.NoError(t, err)
		assert.Equal(t, &Table{Version: 1, ModelSig: "m|1", Dim: 4, Vocab: 8, HeadBytes: 9, Atoms: map[string]*Entry{"h": {Tag: 3, Places: 2, Live: true}}}, tb)
	})
	t.Run("no atoms gives an empty map", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "atoms.json", []byte(`{"version":1}`))
		tb, err := ReadTable(dir)
		require.NoError(t, err)
		assert.NotNil(t, tb.Atoms)
	})
	t.Run("broken file", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "atoms.json", []byte(`{`))
		_, err := ReadTable(dir)
		assert.ErrorContains(t, err, "atoms.json")
	})
	t.Run("another version", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "atoms.json", []byte(`{"version":2}`))
		_, err := ReadTable(dir)
		assert.ErrorContains(t, err, "version 2")
	})
}

func TestDiff(t *testing.T) {
	t.Run("without a table everything is added, sorted", func(t *testing.T) {
		d := Diff(nil, map[string]bool{"b": true, "a": true})
		assert.Equal(t, Delta{Add: []string{"a", "b"}}, d)
	})
	t.Run("add, restore and remove", func(t *testing.T) {
		tb := &Table{Atoms: map[string]*Entry{"kept": {Live: true}, "back": {}, "gone2": {Live: true}, "gone1": {Live: true}, "dead": {}}}
		d := Diff(tb, map[string]bool{"kept": true, "back": true, "new": true})
		assert.Equal(t, Delta{Add: []string{"new"}, Restore: []string{"back"}, Remove: []string{"gone1", "gone2"}}, d)
	})
}

func TestTable_entry(t *testing.T) {
	t.Run("nil table", func(t *testing.T) {
		var tb *Table
		assert.Nil(t, tb.entry("a"))
	})
	t.Run("by hash", func(t *testing.T) {
		e := &Entry{Tag: 1}
		tb := &Table{Atoms: map[string]*Entry{"a": e}}
		assert.Same(t, e, tb.entry("a"))
		assert.Nil(t, tb.entry("b"))
	})
}

func TestTable_needsHead(t *testing.T) {
	for _, c := range []struct {
		name  string
		entry Entry
		want  bool
	}{
		{"live with places", Entry{Tag: 1, Live: true}, true},
		{"live without a place", Entry{Live: true}, false},
		{"retracted", Entry{Tag: 1}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, (&Table{Atoms: map[string]*Entry{"a": &c.entry}}).needsHead())
		})
	}
}

func TestTable_Live(t *testing.T) {
	t.Run("nil table", func(t *testing.T) {
		var tb *Table
		a, p := tb.Live()
		assert.Zero(t, a+p)
	})
	t.Run("live atoms and their places", func(t *testing.T) {
		tb := &Table{Atoms: map[string]*Entry{"a": {Places: 3, Live: true}, "b": {Places: 4, Live: true}, "c": {Places: 100}}}
		a, p := tb.Live()
		assert.Equal(t, 2, a)
		assert.Equal(t, 7, p)
	})
}

func TestSigOfFile(t *testing.T) {
	t.Run("base name and size", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "m.gguf", []byte("12345"))
		sig, err := SigOfFile(filepath.Join(dir, "m.gguf"))
		require.NoError(t, err)
		assert.Equal(t, "m.gguf|5", sig)
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := SigOfFile(filepath.Join(t.TempDir(), "none"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestNewHead(t *testing.T) {
	mr := tinyRunner(t)
	build := func(t *testing.T, dir string) (memhead.Params, bool) {
		h, ctx, explicit, err := newHead(mr, 100, dir)
		require.NoError(t, err)
		t.Cleanup(func() { _ = h.Close() })
		require.NotNil(t, ctx.Driver)
		return h.GetParams(), explicit
	}
	t.Run("default parameters", func(t *testing.T) {
		p, explicit := build(t, t.TempDir())
		assert.False(t, explicit)
		assert.Equal(t, memhead.DefaultParams(), p)
	})
	t.Run("params.json", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "params.json", []byte(`{"KbE":3}`))
		p, explicit := build(t, dir)
		assert.True(t, explicit)
		assert.EqualValues(t, 3, p.KbE)
		assert.Equal(t, memhead.DefaultParams().Kappa, p.Kappa, "fields not named keep their default")
	})
	t.Run("broken params.json", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, dir, "params.json", []byte(`{`))
		_, _, _, err := newHead(mr, 100, dir)
		assert.ErrorContains(t, err, "params.json")
	})
	t.Run("model without head geometry", func(t *testing.T) {
		_, _, _, err := newHead(&llm.ModelRunner{}, 100, t.TempDir())
		assert.ErrorContains(t, err, "geometry")
	})
	t.Run("model without a device", func(t *testing.T) {
		g := mr.Gpuer
		mr.Gpuer = nil
		defer func() { mr.Gpuer = g }()
		_, _, _, err := newHead(mr, 100, t.TempDir())
		assert.ErrorContains(t, err, "no device")
	})
}

func TestOpen(t *testing.T) {
	mr := tinyRunner(t)
	// written is a closed store holding atomA and atomB.
	written := func(t *testing.T) string {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		require.NoError(t, s.Close())
		return s.o.Dir
	}
	editTable := func(t *testing.T, dir string, edit func(*Table)) {
		tb, err := ReadTable(dir)
		require.NoError(t, err)
		edit(tb)
		b, err := json.Marshal(tb)
		require.NoError(t, err)
		writeFile(t, dir, "atoms.json", b)
	}
	t.Run("no directory", func(t *testing.T) {
		_, err := Open(mr, Options{})
		assert.ErrorContains(t, err, "no directory")
	})
	t.Run("a new store is empty and has the defaults", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		assert.Equal(t, MaxPlaces, s.o.MaxPlaces)
		assert.Equal(t, 32, s.o.BatchAtoms)
		assert.Equal(t, 1024, s.o.MaxAtomTokens)
		assert.Empty(t, s.Table().Atoms)
		assert.Equal(t, tinySig, s.Table().ModelSig)
		assert.Nil(t, s.Head())
	})
	t.Run("loads what was saved", func(t *testing.T) {
		s := openStore(t, mr, Options{Dir: written(t)})
		a, p := s.Table().Live()
		assert.Equal(t, 2, a)
		n, _ := s.Len()
		assert.EqualValues(t, p, n)
	})
	t.Run("Reset drops the old head", func(t *testing.T) {
		s := openStore(t, mr, Options{Dir: written(t), ModelSig: "other|1", Reset: true})
		assert.Empty(t, s.Table().Atoms)
		assert.NoFileExists(t, filepath.Join(s.o.Dir, "head.bin"))
		assert.NoFileExists(t, filepath.Join(s.o.Dir, "atoms.json"))
	})
	t.Run("another model is refused", func(t *testing.T) {
		_, err := Open(mr, Options{Dir: written(t), ModelSig: "other|1"})
		assert.ErrorIs(t, err, ErrModelChanged)
	})
	t.Run("a reader without a signature is accepted", func(t *testing.T) {
		s, err := Open(mr, Options{Dir: written(t)})
		require.NoError(t, err)
		require.NoError(t, s.Close())
	})
	t.Run("another dimension is refused", func(t *testing.T) {
		dir := written(t)
		editTable(t, dir, func(tb *Table) { tb.Dim++ })
		_, err := Open(mr, Options{Dir: dir, ModelSig: tinySig})
		assert.ErrorIs(t, err, ErrModelChanged)
	})
	t.Run("head.bin missing although atoms are live", func(t *testing.T) {
		dir := written(t)
		require.NoError(t, os.Remove(filepath.Join(dir, "head.bin")))
		_, err := Open(mr, Options{Dir: dir, ModelSig: tinySig})
		assert.ErrorContains(t, err, "head.bin is missing")
	})
	t.Run("a table without places needs no head.bin", func(t *testing.T) {
		dir := written(t)
		require.NoError(t, os.Remove(filepath.Join(dir, "head.bin")))
		editTable(t, dir, func(tb *Table) { tb.Atoms = map[string]*Entry{"short": {Live: true}} })
		s := openStore(t, mr, Options{Dir: dir})
		assert.Len(t, s.Table().Atoms, 1)
	})
	t.Run("interrupted write: sizes disagree", func(t *testing.T) {
		dir := written(t)
		editTable(t, dir, func(tb *Table) { tb.HeadBytes++ })
		_, err := Open(mr, Options{Dir: dir, ModelSig: tinySig})
		assert.ErrorContains(t, err, "interrupted write")
	})
	t.Run("damaged head.bin", func(t *testing.T) {
		dir := written(t)
		fi, err := os.Stat(filepath.Join(dir, "head.bin"))
		require.NoError(t, err)
		writeFile(t, dir, "head.bin", make([]byte, fi.Size()))
		_, err = Open(mr, Options{Dir: dir, ModelSig: tinySig})
		assert.ErrorContains(t, err, "load")
	})
	t.Run("params.json wins over the saved parameters", func(t *testing.T) {
		dir := written(t)
		writeFile(t, dir, "params.json", []byte(`{"KbE":3}`))
		s := openStore(t, mr, Options{Dir: dir})
		assert.EqualValues(t, 3, s.Params().KbE)
	})
}

func TestStore_Head(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("nil while empty, set after a write, nil after everything is retracted", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		assert.Nil(t, s.Head())
		syncAtoms(t, s, atomA, atomB)
		assert.Same(t, s.h, s.Head())
		syncAtoms(t, s)
		assert.Nil(t, s.Head())
	})
	// an atom shorter than two tokens is live but has no place
	t.Run("nil when no live atom has a place", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		st := syncAtoms(t, s, Atom{"short", ""})
		require.Equal(t, 1, st.Skipped)
		assert.Nil(t, s.Head(), "a store without a live place must hand out no head")
	})
}

func TestStore_Table(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("the bookkeeping of the atoms", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		e := s.Table().Atoms["a"]
		require.NotNil(t, e)
		assert.Equal(t, Entry{Tag: tagOf("a"), Places: places(t, s, atomA), Live: true}, *e)
	})
}

func TestStore_Params(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("the parameters of the head", func(t *testing.T) {
		assert.Equal(t, memhead.DefaultParams(), openStore(t, mr, Options{}).Params())
	})
}

func TestStore_Len(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("live places and device bytes", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		n, _ := s.Len()
		assert.Zero(t, n)
		syncAtoms(t, s, atomA, atomB)
		n, bytes := s.Len()
		assert.EqualValues(t, places(t, s, atomA)+places(t, s, atomB), n)
		assert.Positive(t, bytes)
	})
}

func TestStore_Close(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("saves nothing and may be repeated", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		s.dirty = true
		assert.NoError(t, s.Close())
		assert.NoError(t, s.Close())
		assert.NoFileExists(t, filepath.Join(s.o.Dir, "atoms.json"))
	})
}

func TestTagOf(t *testing.T) {
	t.Run("stable, distinct and never zero", func(t *testing.T) {
		assert.Equal(t, tagOf("a"), tagOf("a"))
		assert.NotEqual(t, tagOf("a"), tagOf("b"))
		assert.NotZero(t, tagOf("")&(1<<63), "the high bit marks the tags of the store")
	})
}

// the store is the difference engine of the graph. A returns after B; deleting A takes exactly its places back (the scoring of a text is the same as before A was
// written), writing the same atoms again changes nothing, and nothing of a retracted atom stays on the disk.
func TestStore_Sync(t *testing.T) {
	mr := tinyRunner(t)
	ctx := context.Background()
	t.Run("idempotent and retractable", func(t *testing.T) {
		s := openStore(t, mr, Options{BatchAtoms: 3})
		dir := s.o.Dir
		base1 := []Atom{atomB, atomC}
		all := []Atom{atomB, atomC, atomA}
		st := syncAtoms(t, s, base1...)
		require.Equal(t, 2, st.Added)
		base := scoreOf(t, s, atomA.Text, true)

		st = syncAtoms(t, s, all...)
		require.Equal(t, 1, st.Added)
		require.Equal(t, 2, st.Kept)
		with := scoreOf(t, s, atomA.Text, true)
		require.Greater(t, mean(with), mean(base), "writing A did not raise the log-probability of its own text")
		fi, err := os.Stat(filepath.Join(dir, "head.bin"))
		require.NoError(t, err)

		st = syncAtoms(t, s, all...)
		assert.Zero(t, st.Added+st.Restored+st.Removed, "second sync of the same set")

		st = syncAtoms(t, s, base1...)
		require.Equal(t, 1, st.Removed)
		assert.InDeltaSlice(t, base, scoreOf(t, s, atomA.Text, true), 2e-3, "retraction is not exact")
		after, err := os.Stat(filepath.Join(dir, "head.bin"))
		require.NoError(t, err)
		assert.Less(t, after.Size(), fi.Size(), "the places of a deleted atom stay on disk")
		tb, err := ReadTable(dir)
		require.NoError(t, err)
		assert.Len(t, tb.Atoms, 2)
		assert.Nil(t, tb.Atoms["a"])

		require.NoError(t, s.Close())
		s = openStore(t, mr, Options{Dir: dir})
		assert.InDeltaSlice(t, base, scoreOf(t, s, atomA.Text, true), 2e-3, "the reloaded store differs")
		syncAtoms(t, s, all...)
		assert.InDeltaSlice(t, with, scoreOf(t, s, atomA.Text, true), 2e-3, "A written again does not give the earlier state")

		syncAtoms(t, s)
		assert.Nil(t, s.Head(), "a store without live atoms must hand out no head")
	})
	t.Run("a returning atom is restored, not written again", func(t *testing.T) {
		big := []Atom{atomA, atomB, {"d", "abababababcdcdcdcdcd"}, {"e", "efefefefefghghghghgh"}, {"f", "ijijijijijklklklklkl"}}
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, append(big, atomC)...)
		st := syncAtoms(t, s, big...) // one of six: too few dead places to compact
		require.False(t, st.Compacted)
		st = syncAtoms(t, s, append(big, atomC)...)
		assert.Equal(t, 1, st.Restored)
		assert.Zero(t, st.Added)
	})
	t.Run("a head with mostly dead places is compacted", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		st := syncAtoms(t, s, atomA)
		assert.True(t, st.Compacted)
		dead, _ := s.h.Dead()
		assert.Zero(t, dead)
	})
	t.Run("statistics", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		st := syncAtoms(t, s, atomA, atomB, atomA, Atom{"short", ""})
		assert.Equal(t, 3, st.Wanted, "equal hashes count once")
		assert.Equal(t, 2, st.Added)
		assert.Equal(t, 1, st.Skipped)
		assert.Equal(t, places(t, s, atomA)+places(t, s, atomB), st.Places)
		assert.Positive(t, st.Dur)
	})
	// the centring vector needs 32 rows; a small corpus must still be indexable
	t.Run("a first sync of one short atom", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		st, err := s.Sync(ctx, []Atom{atomA})
		require.NoError(t, err)
		assert.Equal(t, 1, st.Added)
	})
	// "retract first: it frees the room an addition may need"
	t.Run("a replacement fits into a full head", func(t *testing.T) {
		probe := openStore(t, mr, Options{})
		s := openStore(t, mr, Options{MaxPlaces: places(t, probe, atomA) + places(t, probe, atomB)})
		syncAtoms(t, s, atomA, atomB)
		st := syncAtoms(t, s, atomA, atomC)
		assert.Zero(t, st.LeftOut)
		assert.Equal(t, 1, st.Added)
	})
	t.Run("needs the model signature", func(t *testing.T) {
		s, err := Open(mr, Options{Dir: t.TempDir()})
		require.NoError(t, err)
		defer s.Close()
		_, err = s.Sync(ctx, []Atom{atomA})
		assert.ErrorContains(t, err, "signature")
	})
	t.Run("cancelled context", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		c, cancel := context.WithCancel(ctx)
		cancel()
		_, err := s.Sync(c, []Atom{atomA, atomB})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestStore_compact(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("drops the dead places and their entries", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		e := s.t.Atoms["b"]
		require.NoError(t, s.h.Retract(s.ctx, e.Tag))
		e.Live, s.dirty = false, true
		require.NoError(t, s.compact())
		dead, _ := s.h.Dead()
		assert.Zero(t, dead)
		n, _ := s.h.Len()
		assert.EqualValues(t, places(t, s, atomA), n)
		assert.NotContains(t, s.t.Atoms, "b")
		assert.Contains(t, s.t.Atoms, "a")
	})
	t.Run("nothing on disk yet", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		assert.NoError(t, s.compact())
	})
}

func TestStore_Save(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("an unchanged store writes nothing", func(t *testing.T) {
		s := openStore(t, mr, Options{Dir: filepath.Join(t.TempDir(), "sub")})
		require.NoError(t, s.Save())
		assert.NoDirExists(t, s.o.Dir)
	})
	t.Run("without places there is a table and no head.bin", func(t *testing.T) {
		s := openStore(t, mr, Options{Dir: filepath.Join(t.TempDir(), "sub")})
		writeDir := s.o.Dir
		require.NoError(t, os.MkdirAll(writeDir, 0o755))
		writeFile(t, writeDir, "head.bin", []byte("stale"))
		s.t.Atoms["short"] = &Entry{Live: true}
		s.dirty = true
		require.NoError(t, s.Save())
		assert.NoFileExists(t, filepath.Join(writeDir, "head.bin"))
		tb, err := ReadTable(writeDir)
		require.NoError(t, err)
		assert.Zero(t, tb.HeadBytes)
		assert.Contains(t, tb.Atoms, "short")
		assert.False(t, s.dirty)
	})
	t.Run("only live atoms reach the disk, with the size of head.bin", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		s.t.Atoms["dead"] = &Entry{Tag: 1}
		s.dirty = true
		require.NoError(t, s.Save())
		tb, err := ReadTable(s.o.Dir)
		require.NoError(t, err)
		assert.NotContains(t, tb.Atoms, "dead")
		assert.Contains(t, s.t.Atoms, "dead", "the entry stays in memory")
		fi, err := os.Stat(filepath.Join(s.o.Dir, "head.bin"))
		require.NoError(t, err)
		assert.Equal(t, fi.Size(), tb.HeadBytes)
		assert.NoFileExists(t, filepath.Join(s.o.Dir, "head.bin.tmp"))
		assert.NoFileExists(t, filepath.Join(s.o.Dir, "atoms.json.tmp"))
	})
}

func TestStore_write(t *testing.T) {
	mr := tinyRunner(t)
	ctx := context.Background()
	t.Run("nothing", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		var st Stats
		require.NoError(t, s.write(ctx, nil, &st))
		assert.Equal(t, Stats{}, st)
		assert.False(t, s.dirty)
	})
	t.Run("an atom shorter than two tokens has no place", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		var st Stats
		require.NoError(t, s.write(ctx, []Atom{{"short", ""}}, &st))
		assert.Equal(t, 1, st.Skipped)
		assert.Equal(t, &Entry{Live: true}, s.t.Atoms["short"])
	})
	t.Run("long atoms are cut", func(t *testing.T) {
		s := openStore(t, mr, Options{MaxAtomTokens: 18})
		var st Stats
		require.NoError(t, s.write(ctx, []Atom{atomA, atomB}, &st))
		assert.Equal(t, 34, st.Places)
	})
	t.Run("several batches", func(t *testing.T) {
		s := openStore(t, mr, Options{BatchAtoms: 2})
		var st Stats
		require.NoError(t, s.write(ctx, []Atom{atomA, atomB, atomC}, &st))
		assert.Equal(t, 3, st.Added)
	})
	// every atom is either added or left out, also when the head fills up inside a batch
	t.Run("a full head leaves atoms out", func(t *testing.T) {
		s := openStore(t, mr, Options{MaxPlaces: 40})
		var st Stats
		require.NoError(t, s.write(ctx, []Atom{atomA, atomB, atomC}, &st))
		assert.True(t, s.full)
		assert.LessOrEqual(t, st.Places, 40)
		assert.Equal(t, 3, st.Added+st.LeftOut)
	})
}

func TestStore_prefill(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("each atom at its offset", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		ta, tb := encode(t, s, atomA.Text), encode(t, s, atomB.Text)
		na, d := len(ta)-1, mr.HeadInfo().Dim
		rows := func(n int, runs ...atomRun) []byte {
			buf, err := s.drv.Alloc(int64(n*d) * 4)
			require.NoError(t, err)
			defer s.drv.Free(buf)
			require.NoError(t, s.prefill(context.Background(), runs, buf, d))
			raw := make([]byte, n*d*4)
			require.NoError(t, s.drv.MemcpyD2H(raw, buf))
			return raw
		}
		a := atomRun{a: atomA, toks: ta, rows: na}
		b := atomRun{a: atomB, toks: tb, off: na, rows: len(tb) - 1}
		both := rows(na+b.rows, a, b)
		b.off = 0
		assert.NotEqual(t, both[:na*d*4], both[na*d*4:])
		floats := func(raw []byte) []float32 {
			x := make([]float32, len(raw)/4)
			_, err := binary.Decode(raw, binary.LittleEndian, x)
			require.NoError(t, err)
			return x
		}
		assert.InDeltaSlice(t, floats(rows(na, a)), floats(both[:na*d*4]), 1e-3)
		assert.InDeltaSlice(t, floats(rows(b.rows, b)), floats(both[na*d*4:]), 1e-3)
	})
}

func TestStore_fixCentre(t *testing.T) {
	mr := tinyRunner(t)
	d := mr.HeadInfo().Dim
	// 1 row: the smallest batch; 40 rows: enough without the fill text
	for _, n := range []int{1, minCentreRows - 1, minCentreRows, 40} {
		t.Run(fmt.Sprintf("%d rows", n), func(t *testing.T) {
			s := openStore(t, mr, Options{})
			buf, err := s.drv.Alloc(int64(n*d) * 4)
			require.NoError(t, err)
			defer s.drv.Free(buf)
			require.NoError(t, s.drv.MemcpyH2D(buf, make([]byte, n*d*4)))
			require.NoError(t, s.fixCentre(context.Background(), buf, n, d))
			assert.True(t, s.h.CentreFixed())
			live, _ := s.h.Len()
			assert.Zero(t, live, "the sample must not be stored")
		})
	}
}

func TestStore_writeBatch(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("fixes the centre and writes each atom under its tag", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		ta, tb := encode(t, s, atomA.Text), encode(t, s, atomB.Text)
		batch := []atomRun{{a: atomA, toks: ta, rows: len(ta) - 1}, {a: atomB, toks: tb, off: len(ta) - 1, rows: len(tb) - 1}}
		total, d := len(ta)+len(tb)-2, mr.HeadInfo().Dim
		buf, err := s.drv.Alloc(int64(total*d) * 4)
		require.NoError(t, err)
		defer s.drv.Free(buf)
		var st Stats
		require.NoError(t, s.writeBatch(context.Background(), batch, buf, total, d, &st))
		assert.True(t, s.h.CentreFixed())
		assert.Equal(t, 2, st.Added)
		assert.Equal(t, total, st.Places)
		assert.Equal(t, map[uint64]bool{tagOf("a"): true, tagOf("b"): true}, s.h.Tags())
		assert.True(t, s.dirty)
	})
}

func TestBatchSink_Prefill(t *testing.T) {
	mr := tinyRunner(t)
	drv := mr.Gpuer.Driver
	const d = 2
	alloc := func(t *testing.T, x []float32) backend.DevicePtr {
		p, err := drv.Alloc(int64(len(x)) * 4)
		require.NoError(t, err)
		t.Cleanup(func() { _ = drv.Free(p) })
		b := make([]byte, 0, len(x)*4)
		b, err = binary.Append(b, binary.LittleEndian, x)
		require.NoError(t, err)
		require.NoError(t, drv.MemcpyH2D(p, b))
		return p
	}
	sinkOf := func(t *testing.T) (*batchSink, backend.DevicePtr) {
		runs := []atomRun{{toks: []int32{5, 6, 7}, rows: 2}, {toks: []int32{8, 9}, off: 2, rows: 1}}
		return &batchSink{g: drv, buf: alloc(t, make([]float32, 3*d)), d: d, runs: runs, next: make([]int, 2)}, alloc(t, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
	}
	t.Run("copies each row to the place of its atom, skips the last position and padding", func(t *testing.T) {
		b, h := sinkOf(t)
		// rows: seq 1 pos 0, seq 0 pos 0, seq 1 pos 1 (last token), seq 0 pos 1, seq 0 pos 2 (last token)
		require.NoError(t, b.Prefill(backend.DriverContext{}, h, 5, d, []int{1, 0, 1, 0, 0}, []int32{0, 0, 1, 1, 2}, []int32{8, 5, 9, 6, 7}))
		assert.Equal(t, []int{2, 1}, b.next)
		raw := make([]byte, 3*d*4)
		require.NoError(t, drv.MemcpyD2H(raw, b.buf))
		got := make([]float32, 3*d)
		_, err := binary.Decode(raw, binary.LittleEndian, got)
		require.NoError(t, err)
		assert.Equal(t, []float32{3, 4, 7, 8, 1, 2}, got)
	})
	t.Run("a sequence outside the batch", func(t *testing.T) {
		for _, seq := range []int{-1, 2} {
			b, h := sinkOf(t)
			assert.ErrorContains(t, b.Prefill(backend.DriverContext{}, h, 1, d, []int{seq}, []int32{0}, []int32{5}), fmt.Sprintf("sequence %d", seq))
		}
	})
	t.Run("a token that is not the atom's", func(t *testing.T) {
		b, h := sinkOf(t)
		assert.ErrorContains(t, b.Prefill(backend.DriverContext{}, h, 1, d, []int{0}, []int32{0}, []int32{9}), "holds token 9")
	})
}

func TestStore_Describe(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("one line", func(t *testing.T) {
		s := openStore(t, mr, Options{})
		syncAtoms(t, s, atomA, atomB)
		n := places(t, s, atomA) + places(t, s, atomB)
		assert.Contains(t, s.Describe(), fmt.Sprintf("2 atoms, %d places (%d live on the device, ", n, n))
		assert.Contains(t, s.Describe(), "model "+tinySig)
		assert.NotContains(t, s.Describe(), "\n")
	})
}

func TestStore_Runner(t *testing.T) {
	mr := tinyRunner(t)
	t.Run("the runner it was opened with", func(t *testing.T) {
		assert.Same(t, mr, openStore(t, mr, Options{}).Runner())
	})
}

func TestStore_Generate(t *testing.T) {
	mr := tinyRunner(t)
	ctx := context.Background()
	s := openStore(t, mr, Options{})
	prompt := encode(t, s, atomA.Text[:8])
	t.Run("an empty head is the model", func(t *testing.T) {
		with, err := s.Generate(ctx, [][]int32{prompt}, 4, true)
		require.NoError(t, err)
		without, err := s.Generate(ctx, [][]int32{prompt}, 4, false)
		require.NoError(t, err)
		require.Len(t, with, 1)
		assert.NotEmpty(t, with[0])
		assert.Equal(t, without, with)
	})
	t.Run("the head continues a stored text", func(t *testing.T) {
		syncAtoms(t, s, atomA, atomB)
		without, err := s.Generate(ctx, [][]int32{prompt}, 4, false)
		require.NoError(t, err)
		with, err := s.Generate(ctx, [][]int32{prompt}, 4, true)
		require.NoError(t, err)
		assert.Equal(t, []string{atomA.Text[8:12]}, with)
		assert.NotEqual(t, without, with)
	})
}

const tinySig = "tiny|1"

// atoms of the toy alphabet; each has 20 letters, so two of them are enough to fix the centring vector (>= 32 places).
var (
	atomA = Atom{"a", "abcdefghijklmnopqrst"}
	atomB = Atom{"b", "tsrqponmlkjihgfedcba"}
	atomC = Atom{"c", "qazwsxedcrfvtgbyhnuj"}
)

// tinyRunner loads a small synthetic model on the CPU.
func tinyRunner(t *testing.T) *llm.ModelRunner {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}

// openStore opens a store of o.Dir (a new temporary directory if empty) with the signature of the tiny model.
func openStore(t *testing.T, mr *llm.ModelRunner, o Options) *Store {
	t.Helper()
	if o.Dir == "" {
		o.Dir = t.TempDir()
	}
	if o.ModelSig == "" {
		o.ModelSig = tinySig
	}
	s, err := Open(mr, o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = s.Close() })
	return s
}

func syncAtoms(t *testing.T, s *Store, atoms ...Atom) Stats {
	t.Helper()
	st, err := s.Sync(context.Background(), atoms)
	require.NoError(t, err)
	return st
}

func encode(t *testing.T, s *Store, text string) []int32 {
	t.Helper()
	toks, err := s.mr.Tokenizer.Encode(text, true, false)
	require.NoError(t, err)
	return toks
}

// places is the number of places the atom takes: one per token but the last.
func places(t *testing.T, s *Store, a Atom) int { return len(encode(t, s, a.Text)) - 1 }

func scoreOf(t *testing.T, s *Store, text string, head bool) []float64 {
	t.Helper()
	r, err := s.ScoreSeqs(context.Background(), [][]int32{encode(t, s, text)}, head)
	require.NoError(t, err)
	return r[0]
}

func mean(x []float64) (s float64) {
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

func writeFile(t *testing.T, dir, name string, data []byte) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(dir, name), data, 0o644))
}
