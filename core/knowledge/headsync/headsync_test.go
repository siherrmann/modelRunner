package headsync

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// TABLE_JSON is a head store table (version 1) with two live atoms (a, b) and a dead one (c), written without a model.
const TABLE_JSON = `{"version":1,"model":"m.gguf|7","dim":4,"vocab":8,"head_bytes":0,"atoms":{
 "a":{"tag":1,"places":3,"live":true},
 "b":{"tag":2,"places":5,"live":true},
 "c":{"tag":3,"places":2,"live":false}}}`

// writeTable writes an atoms.json of the head store format (version 1) without a model.
func writeTable(t *testing.T, dir, body string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(dir, 0o755))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "atoms.json"), []byte(body), 0o644))
}

// tinyModel writes the toy checkpoint of the llm tests (a few KiB, CPU platform) and returns its path.
func tinyModel(t *testing.T) string {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	return path
}

// tinyRunner loads the toy checkpoint on the CPU platform; the runner is closed at the end of the test.
func tinyRunner(t *testing.T, path string) *llm.ModelRunner {
	t.Helper()
	mr, err := knowledge.OpenRunner(path, "cpu", 64<<20)
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}

// tinyAtoms are atoms long enough for the toy tokenizer (one token per letter) to give the head store the rows it needs.
var tinyAtoms = []Atom{
	{Hash: "t1", Text: "the quick brown fox jumps over the lazy dog and runs into the forest"},
	{Hash: "t2", Text: "pack my box with five dozen liquor jugs before the night falls again"},
}

func TestSignature(t *testing.T) {
	t.Run("NameAndSize", func(t *testing.T) {
		model := filepath.Join(t.TempDir(), "m.gguf")
		require.NoError(t, os.WriteFile(model, []byte("1234567"), 0o644))
		sig, err := Signature(model)
		require.NoError(t, err)
		assert.Equal(t, "m.gguf|7", sig)
	})
	t.Run("MissingFile", func(t *testing.T) {
		_, err := Signature(filepath.Join(t.TempDir(), "missing.gguf"))
		require.Error(t, err)
	})
}

func TestReadState(t *testing.T) {
	t.Run("NoStore", func(t *testing.T) {
		st, err := ReadState(t.TempDir())
		require.NoError(t, err)
		assert.Nil(t, st, "no store: nil state")
	})
	t.Run("Table", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		st, err := ReadState(dir)
		require.NoError(t, err)
		a, p := st.Counts()
		assert.Equal(t, 2, a)
		assert.Equal(t, 8, p)
		assert.True(t, st.Dead["c"])
		assert.Equal(t, "m.gguf|7", st.ModelSig)
	})
	t.Run("BrokenTable", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, "{")
		_, err := ReadState(dir)
		require.Error(t, err)
	})
}

func Test_stateOf(t *testing.T) {
	t.Run("LiveAndDead", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		st, err := ReadState(dir)
		require.NoError(t, err)
		assert.Equal(t, map[string]bool{"a": true, "b": true}, st.Live)
		assert.Equal(t, map[string]bool{"c": true}, st.Dead)
		assert.Equal(t, 8, st.Places)
	})
}

func TestDiff(t *testing.T) {
	t.Run("NoState", func(t *testing.T) {
		d := Diff(nil, map[string]bool{"x": true})
		assert.Equal(t, []string{"x"}, d.Add)
		assert.Empty(t, d.Restore)
		assert.Empty(t, d.Remove)
	})
	t.Run("AddRestoreRemove", func(t *testing.T) {
		s := &State{Live: map[string]bool{"a": true, "b": true}, Dead: map[string]bool{"c": true}}
		d := Diff(s, map[string]bool{"a": true, "c": true, "d": true})
		assert.Equal(t, []string{"d"}, d.Add)
		assert.Equal(t, []string{"c"}, d.Restore)
		assert.Equal(t, []string{"b"}, d.Remove)
	})
}

func TestPending(t *testing.T) {
	t.Run("NeedsNoDevice", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		d, st, err := Pending(dir, []string{"a", "c", "d"})
		require.NoError(t, err)
		require.NotNil(t, st)
		assert.Equal(t, []string{"d"}, d.Add)
		assert.Equal(t, []string{"c"}, d.Restore)
		assert.Equal(t, []string{"b"}, d.Remove)
		assert.False(t, d.Empty())

		d, _, err = Pending(dir, []string{"a", "b"})
		require.NoError(t, err)
		assert.True(t, d.Empty())
	})
	t.Run("BrokenTable", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, "{")
		_, _, err := Pending(dir, []string{"a"})
		require.Error(t, err)
	})
}

func Test_hashSet(t *testing.T) {
	t.Run("Set", func(t *testing.T) {
		assert.Equal(t, map[string]bool{"a": true, "b": true}, hashSet([]string{"a", "b", "a"}))
	})
	t.Run("Empty", func(t *testing.T) {
		assert.Empty(t, hashSet(nil))
	})
}

func TestOpen(t *testing.T) {
	t.Run("NeedsModelAndDir", func(t *testing.T) {
		_, err := Open(context.Background(), Options{})
		require.Error(t, err)
		_, err = Open(context.Background(), Options{Model: "m.gguf"})
		require.Error(t, err)
	})
	t.Run("MissingModelFile", func(t *testing.T) {
		_, err := Open(context.Background(), Options{Model: filepath.Join(t.TempDir(), "missing.gguf"), Dir: t.TempDir()})
		require.Error(t, err)
	})
	t.Run("TinyModel", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Platform: "cpu", Dir: t.TempDir(), KVBudgetBytes: 64 << 20})
		require.NoError(t, err)
		assert.True(t, h.own, "the runner was opened here")
		a, p := h.State().Counts()
		assert.Equal(t, 0, a)
		assert.Equal(t, 0, p)
		assert.NoError(t, h.Close())
	})
}

func Test_openWith(t *testing.T) {
	t.Run("UnknownPlatform", func(t *testing.T) {
		_, err := openWith(Options{Model: "m.gguf", Platform: "no-such-platform", Dir: t.TempDir()}, "m.gguf|1")
		require.Error(t, err)
	})
	t.Run("DefaultBudget", func(t *testing.T) {
		path := tinyModel(t)
		sig, err := Signature(path)
		require.NoError(t, err)
		h, err := openWith(Options{Model: path, Platform: "cpu", Dir: t.TempDir()}, sig)
		require.NoError(t, err)
		assert.True(t, h.own)
		assert.NoError(t, h.Close())
	})
	t.Run("BorrowedRunner", func(t *testing.T) {
		path := tinyModel(t)
		mr := tinyRunner(t, path)
		h, err := openWith(Options{Model: path, Dir: t.TempDir(), Runner: mr}, "x")
		require.NoError(t, err)
		assert.False(t, h.own, "a borrowed runner is not closed by Close")
		assert.Same(t, mr, h.mr)
		assert.NoError(t, h.Close())
	})
	t.Run("OtherModelOwnRunner", func(t *testing.T) {
		path := tinyModel(t)
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		_, err := openWith(Options{Model: path, Platform: "cpu", Dir: dir, KVBudgetBytes: 64 << 20}, "other|1")
		require.Error(t, err)
		assert.ErrorIs(t, err, ErrModelChanged)
	})
	t.Run("OtherStoreErrorBorrowedRunner", func(t *testing.T) {
		path := tinyModel(t)
		mr := tinyRunner(t, path)
		dir := t.TempDir()
		writeTable(t, dir, `{"version":99}`)
		_, err := openWith(Options{Model: path, Dir: dir, Runner: mr}, "x")
		require.Error(t, err)
		assert.False(t, errors.Is(err, ErrModelChanged))
	})
}

func TestHead_State(t *testing.T) {
	t.Run("AfterSync", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: tinyRunner(t, path)})
		require.NoError(t, err)
		defer h.Close()
		_, err = h.Sync(context.Background(), tinyAtoms)
		require.NoError(t, err)
		st := h.State()
		assert.Equal(t, map[string]bool{"t1": true, "t2": true}, st.Live)
		assert.Greater(t, st.Places, 0)
	})
}

func TestHead_MemHead(t *testing.T) {
	t.Run("EmptyStoreIsTheModelAlone", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: tinyRunner(t, path)})
		require.NoError(t, err)
		defer h.Close()
		assert.Nil(t, h.MemHead())
	})
	t.Run("LivePlaces", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: tinyRunner(t, path)})
		require.NoError(t, err)
		defer h.Close()
		_, err = h.Sync(context.Background(), tinyAtoms)
		require.NoError(t, err)
		assert.NotNil(t, h.MemHead())
	})
}

func TestHead_Sync(t *testing.T) {
	t.Run("WriteKeepRetractRestore", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: tinyRunner(t, path)})
		require.NoError(t, err)
		defer h.Close()
		ctx := context.Background()
		r, err := h.Sync(ctx, tinyAtoms)
		require.NoError(t, err)
		assert.Equal(t, 2, r.Added)
		assert.Equal(t, 2, r.LiveAtoms)
		assert.Greater(t, r.LivePlaces, 0)

		r, err = h.Sync(ctx, []Atom{{Hash: "t1"}, {Hash: "t2"}})
		require.NoError(t, err, "live atoms need no text")
		assert.Equal(t, 2, r.Kept)
		assert.Equal(t, 0, r.Added)

		r, err = h.Sync(ctx, []Atom{{Hash: "t1"}})
		require.NoError(t, err)
		assert.Equal(t, 1, r.Removed)
		assert.Equal(t, 1, r.LiveAtoms)

		// a retraction may compact the table, so the returning atom carries its text: it is restored or written again
		r, err = h.Sync(ctx, tinyAtoms)
		require.NoError(t, err)
		assert.Equal(t, 1, r.Restored+r.Added)
		assert.Equal(t, 2, r.LiveAtoms)
	})
	t.Run("NewAtomWithoutText", func(t *testing.T) {
		path := tinyModel(t)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: tinyRunner(t, path)})
		require.NoError(t, err)
		defer h.Close()
		_, err = h.Sync(context.Background(), []Atom{{Hash: "new"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "has no text")
	})
}

func TestHead_Close(t *testing.T) {
	t.Run("OwnRunner", func(t *testing.T) {
		h, err := Open(context.Background(), Options{Model: tinyModel(t), Platform: "cpu", Dir: t.TempDir(), KVBudgetBytes: 64 << 20})
		require.NoError(t, err)
		assert.NoError(t, h.Close())
	})
	t.Run("BorrowedRunnerStaysOpen", func(t *testing.T) {
		path := tinyModel(t)
		mr := tinyRunner(t, path)
		h, err := Open(context.Background(), Options{Model: path, Dir: t.TempDir(), Runner: mr})
		require.NoError(t, err)
		require.NoError(t, h.Close())
		_, err = mr.Tokenizer.Encode("abc", true, false)
		assert.NoError(t, err)
	})
}

func TestSyncHead(t *testing.T) {
	t.Run("NeedsDir", func(t *testing.T) {
		_, err := SyncHead(context.Background(), Options{}, nil)
		require.Error(t, err)
	})
	t.Run("BrokenTable", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, "{")
		_, err := SyncHead(context.Background(), Options{Dir: dir}, nil)
		require.Error(t, err)
	})
	t.Run("MissingModelFile", func(t *testing.T) {
		_, err := SyncHead(context.Background(), Options{Dir: t.TempDir(), Model: filepath.Join(t.TempDir(), "missing.gguf")}, nil)
		require.Error(t, err)
	})
	t.Run("NothingToDoLoadsNoModel", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		// no Model at all: the head is current, so nothing is needed
		r, err := SyncHead(context.Background(), Options{Dir: dir}, []Atom{{Hash: "a"}, {Hash: "b"}})
		require.NoError(t, err)
		assert.True(t, r.Current)
		assert.Equal(t, 2, r.LiveAtoms)
		assert.Equal(t, 2, r.Kept)
		assert.Equal(t, 8, r.LivePlaces)
	})
	t.Run("NothingWantedNoStore", func(t *testing.T) {
		r, err := SyncHead(context.Background(), Options{Dir: t.TempDir()}, nil)
		require.NoError(t, err)
		assert.True(t, r.Current)
	})
	t.Run("ChangeNeedsModel", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		_, err := SyncHead(context.Background(), Options{Dir: dir}, []Atom{{Hash: "a"}, {Hash: "z", Text: "new"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "Options.Model")
	})
	t.Run("NothingWantedDeletesTheStoreWithoutModel", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "memhead")
		writeTable(t, dir, TABLE_JSON)
		r, err := SyncHead(context.Background(), Options{Dir: dir}, nil)
		require.NoError(t, err)
		assert.Equal(t, 2, r.Removed)
		_, serr := os.Stat(dir)
		assert.True(t, errors.Is(serr, os.ErrNotExist), "the store directory is gone")
	})
	t.Run("OtherModelIsRefused", func(t *testing.T) {
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		model := filepath.Join(t.TempDir(), "other.gguf")
		require.NoError(t, os.WriteFile(model, []byte("xx"), 0o644))
		_, err := SyncHead(context.Background(), Options{Dir: dir, Model: model}, []Atom{{Hash: "a"}})
		require.Error(t, err)
		assert.True(t, errors.Is(err, ErrModelChanged), err.Error())
	})
	t.Run("WritesOnTinyModel", func(t *testing.T) {
		path := tinyModel(t)
		dir := t.TempDir()
		o := Options{Model: path, Platform: "cpu", Dir: dir, KVBudgetBytes: 64 << 20}
		r, err := SyncHead(context.Background(), o, tinyAtoms)
		require.NoError(t, err)
		assert.Equal(t, 2, r.Added)
		assert.Equal(t, 2, r.LiveAtoms)
		r, err = SyncHead(context.Background(), o, []Atom{{Hash: "t1"}, {Hash: "t2"}})
		require.NoError(t, err)
		assert.True(t, r.Current, "the same set again loads nothing")
	})
	t.Run("ResetRewritesOtherModelStore", func(t *testing.T) {
		path := tinyModel(t)
		dir := t.TempDir()
		writeTable(t, dir, TABLE_JSON)
		r, err := SyncHead(context.Background(), Options{Model: path, Platform: "cpu", Dir: dir, Reset: true, KVBudgetBytes: 64 << 20}, tinyAtoms)
		require.NoError(t, err)
		assert.Equal(t, 2, r.Added)
		assert.Equal(t, 2, r.LiveAtoms)
	})
	t.Run("OpenError", func(t *testing.T) {
		path := tinyModel(t)
		_, err := SyncHead(context.Background(), Options{Model: path, Platform: "no-such-platform", Dir: t.TempDir()}, tinyAtoms)
		require.Error(t, err)
	})
}

func TestState_Counts(t *testing.T) {
	t.Run("Nil", func(t *testing.T) {
		var s *State
		a, p := s.Counts()
		assert.Equal(t, 0, a)
		assert.Equal(t, 0, p)
	})
	t.Run("LiveAtomsAndPlaces", func(t *testing.T) {
		a, p := (&State{Live: map[string]bool{"a": true}, Places: 4}).Counts()
		assert.Equal(t, 1, a)
		assert.Equal(t, 4, p)
	})
}

func TestDelta_Empty(t *testing.T) {
	t.Run("Empty", func(t *testing.T) {
		assert.True(t, Delta{}.Empty())
	})
	t.Run("NotEmpty", func(t *testing.T) {
		assert.False(t, Delta{Add: []string{"a"}}.Empty())
		assert.False(t, Delta{Restore: []string{"a"}}.Empty())
		assert.False(t, Delta{Remove: []string{"a"}}.Empty())
	})
}

var (
	atomsA = []Atom{
		{"a1", "The capital of the republic of Zorblatt is the city of Quendor, which lies on the river Vesh and has about nine thousand inhabitants."},
		{"a2", "Professor Ilmarine Kestrel discovered the mineral florenthite in 1974 while surveying the northern ridge of the Tarn mountains."},
	}
	atomsB = []Atom{
		{"b1", "A simple way to keep tomatoes fresh is to store them at room temperature, away from direct sunlight, and to eat them within a few days."},
		{"b2", "The committee meets on the first Tuesday of every month to review the budget and to decide which projects will receive funding next year."},
		{"b3", "Rivers carry water from the hills to the sea, and along the way they shape valleys, move sand and stones, and give homes to many animals."},
	}
)

// modelFor returns the SmolVLM text backbone of the repo cache; it skips the calling test unless CODER_E2E=1 and the file is there.
func modelFor(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	p := filepath.Join("..", "..", "..", ".cache", "SmolVLM-256M-Instruct-Q8_0.gguf")
	if fi, err := os.Stat(p); err != nil || fi.Size() < 1<<20 {
		t.Skipf("%s not in .cache", p)
	}
	return p
}

func score(t *testing.T, h *Head, text string, withHead bool) []float64 {
	t.Helper()
	toks, err := h.mr.Tokenizer.Encode(text, true, false)
	require.NoError(t, err)
	r, err := h.st.ScoreSeqs(context.Background(), [][]int32{toks}, withHead)
	require.NoError(t, err)
	return r[0]
}

func maxDiff(a, b []float64) (m float64) {
	for i := range a {
		m = math.Max(m, math.Abs(a[i]-b[i]))
	}
	return
}

func mean(x []float64) (s float64) {
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

// TestRealWriteRepeatRetract runs the contract on the SmolVLM text backbone on the CPU platform (CODER_E2E=1): write B, write A+B, the same set again
// changes nothing (and a one-shot SyncHead of the same set does not even load the model), retract A takes its places back exactly, A returning is written again (the retraction compacts the table).
func TestRealWriteRepeatRetract(t *testing.T) {
	model := modelFor(t)
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()
	o := Options{Model: model, Platform: "cpu", Dir: dir, BatchAtoms: 3, KVBudgetBytes: 1 << 30}
	h, err := Open(ctx, o)
	require.NoError(t, err)
	probe := atomsA[0].Text

	r, err := h.Sync(ctx, atomsB)
	require.NoError(t, err)
	assert.Equal(t, 3, r.Added)
	base := score(t, h, probe, true)

	both := append(append([]Atom{}, atomsB...), atomsA...)
	r, err = h.Sync(ctx, both)
	require.NoError(t, err)
	assert.Equal(t, 2, r.Added)
	assert.Equal(t, 3, r.Kept)
	with := score(t, h, probe, true)
	assert.Greater(t, mean(with), mean(base)+1, "writing A1 raises the log-probability of its own text")

	r, err = h.Sync(ctx, both)
	require.NoError(t, err)
	assert.Equal(t, 0, r.Added+r.Restored+r.Removed, "the same set again writes nothing")

	r, err = h.Sync(ctx, atomsB)
	require.NoError(t, err)
	assert.Equal(t, 2, r.Removed)
	after := score(t, h, probe, true)
	d := maxDiff(after, base)
	t.Logf("retract A: max |d logp| vs the state before A = %.3g", d)
	assert.Less(t, d, 2e-3, "retraction is exact up to float rounding")
	require.NoError(t, h.Close())

	// one-shot, nothing to change: the model is not loaded (no Model needed)
	r, err = SyncHead(ctx, Options{Dir: dir}, atomsB)
	require.NoError(t, err)
	assert.True(t, r.Current)

	// A returns: the retraction compacted the store (the dead atoms left the table), so A is written again and needs its text
	r, err = SyncHead(ctx, o, both)
	require.NoError(t, err)
	assert.Equal(t, 2, r.Added)
	assert.Equal(t, 5, r.LiveAtoms)
}
