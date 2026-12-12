package headstore

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// modelFor returns the small model file of the end-to-end test, the SmolVLM text backbone of the repo cache, or skips when the cache does not hold it.
func modelFor(t *testing.T) string {
	t.Helper()
	p := filepath.Join("..", "..", "..", ".cache", "SmolVLM-256M-Instruct-Q8_0.gguf")
	if fi, err := os.Stat(p); err != nil || fi.Size() < 1<<20 {
		t.Skipf("no model file for the head store test at %s", p)
	}
	return p
}

func openRunner(t *testing.T) (*llm.ModelRunner, string) {
	t.Helper()
	path := modelFor(t)
	pl, err := gpuer.ParsePlatform("cpu")
	if err != nil {
		t.Fatal(err)
	}
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: pl, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, KVBudgetBytes: 1 << 30})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mr.Close() })
	sig, _ := SigOfFile(path)
	return mr, sig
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

func scoreOf(t *testing.T, s *Store, text string, head bool) []float64 {
	t.Helper()
	toks, err := s.mr.Tokenizer.Encode(text, true, false)
	if err != nil {
		t.Fatal(err)
	}
	r, err := s.ScoreSeqs(context.Background(), [][]int32{toks}, head)
	if err != nil {
		t.Fatal(err)
	}
	return r[0]
}

func maxDiff(a, b []float64) float64 {
	m := 0.0
	for i := range a {
		m = math.Max(m, math.Abs(a[i]-b[i]))
	}
	return m
}

func mean(x []float64) (s float64) {
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

// TestSyncIdempotentAndRetractable: the store is the difference engine of the graph. A returns after B; deleting A takes exactly its places back (the scoring of a text is
// the same as before A was written), writing the same atoms again changes nothing, and nothing of a retracted atom stays on the disk.
func TestSyncIdempotentAndRetractable(t *testing.T) {
	mr, sig := openRunner(t)
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()
	s, err := Open(mr, Options{Dir: dir, ModelSig: sig, BatchAtoms: 3})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	probe := atomsA[0].Text
	st, err := s.Sync(ctx, atomsB)
	if err != nil || st.Added != 3 {
		t.Fatalf("sync B: %+v %v", st, err)
	}
	base := scoreOf(t, s, probe, true) // B only
	fresh := scoreOf(t, s, probe, false)
	// the head does something to unrelated text (A is not in): bounded, and not the model alone
	t.Logf("B only: mean logp of A1 text with head %.4f, model alone %.4f", mean(base), mean(fresh))

	st, err = s.Sync(ctx, append(append([]Atom{}, atomsB...), atomsA...))
	if err != nil || st.Added != 2 || st.Kept != 3 {
		t.Fatalf("sync A+B: %+v %v", st, err)
	}
	with := scoreOf(t, s, probe, true)
	if mean(with) <= mean(base)+1 {
		t.Fatalf("writing A1 did not raise the log-probability of its own text: %.4f -> %.4f", mean(base), mean(with))
	}
	t.Logf("A in: mean logp of A1 text %.4f -> %.4f", mean(base), mean(with))
	sizeWith := fileSize(t, filepath.Join(dir, "head.bin"))

	// idempotent: the same wanted set does nothing, not even a model call
	st, err = s.Sync(ctx, append(append([]Atom{}, atomsB...), atomsA...))
	if err != nil || st.Added+st.Restored+st.Removed != 0 {
		t.Fatalf("second sync of the same set: %+v %v", st, err)
	}

	// delete A: exact retraction
	st, err = s.Sync(ctx, atomsB)
	if err != nil || st.Removed != 2 {
		t.Fatalf("retract A: %+v %v", st, err)
	}
	after := scoreOf(t, s, probe, true)
	d := maxDiff(after, base)
	t.Logf("after retracting A: max |d logp| vs. the state before A = %.3g", d)
	if d > 2e-3 {
		t.Fatalf("retraction is not exact: %.3g", d)
	}
	if sizeAfter := fileSize(t, filepath.Join(dir, "head.bin")); sizeAfter >= sizeWith {
		t.Fatalf("head.bin did not shrink after the retraction (%d -> %d): the places of a deleted atom stay on disk", sizeWith, sizeAfter)
	}
	if tb, _ := ReadTable(dir); tb == nil || len(tb.Atoms) != 3 || tb.Atoms["a1"] != nil {
		t.Fatalf("table after retraction: %+v", tb)
	}

	// reload from disk: the same state
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	s, err = Open(mr, Options{Dir: dir, ModelSig: sig})
	if err != nil {
		t.Fatal(err)
	}
	re := scoreOf(t, s, probe, true)
	if d := maxDiff(re, base); d > 2e-3 {
		t.Fatalf("reloaded store differs from the state before A by %.3g", d)
	}
	// A returns (a document added again): written again, effective again
	if _, err = s.Sync(ctx, append(append([]Atom{}, atomsB...), atomsA...)); err != nil {
		t.Fatal(err)
	}
	if d := maxDiff(scoreOf(t, s, probe, true), with); d > 2e-3 {
		t.Fatalf("A written again does not give the earlier state: %.3g", d)
	}
	// another model is refused
	if _, err := Open(mr, Options{Dir: dir, ModelSig: "other|1"}); err == nil {
		t.Fatal("a head of another model was opened")
	}
	// everything gone: an empty head is the model
	if _, err = s.Sync(ctx, nil); err != nil {
		t.Fatal(err)
	}
	if s.Head() != nil {
		t.Fatal("a store without live atoms must hand out no head")
	}
}

func fileSize(t *testing.T, p string) int64 {
	t.Helper()
	fi, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	return fi.Size()
}
