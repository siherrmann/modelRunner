package worker

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// fakeGen is a Generator that answers by prefill (the test needs known model output; there is no real-data equivalent).
type fakeGen struct{ calls []string }

func (g *fakeGen) Generate(_ context.Context, prompt, prefill string, _ int) (string, error) {
	g.calls = append(g.calls, prefill)
	switch prefill {
	case "Summary:":
		return "<think>hmm</think> two sentences. here.", nil
	default:
		return "alpha = 1\n- beta = 2", nil
	}
}

func TestModelSummarizerCleansAndAddsFactLines(t *testing.T) {
	g := &fakeGen{}
	s := ModelSummarizer{Gen: g, Ctx: context.Background(), Max: 8}
	r, err := s.Summarize([]string{"first passage", "second passage"})
	if err != nil || r != "two sentences. here." {
		t.Fatalf("summary %q, %v", r, err)
	}
	s.FactLines = true
	r, _ = s.Summarize([]string{"first passage"})
	if !strings.Contains(r, "\nFacts:\n- alpha = 1") || len(g.calls) != 3 {
		t.Fatalf("fact lines missing: %q (calls %v)", r, g.calls)
	}
	if cleanGenerated("We need to think") != "" || cleanGenerated("<think>x") != "" {
		t.Error("thinking aloud must be rejected")
	}
}

func TestIdleWorkerWithoutIndexAndCompactorOnCleanStore(t *testing.T) {
	dir := t.TempDir()
	mgr, err := store.OpenManager(dir, store.Config{Tokenizer: "worker-test"})
	if err != nil {
		t.Fatal(err)
	}
	defer mgr.Close()
	ms := store.NewMemories(mgr, dir, nil)
	w := &IdleWorker{Gen: &fakeGen{}, Global: ms.Global()}
	if _, err := w.Summarize(context.Background(), true, 1, 4); err == nil {
		t.Error("a memory without structure index must refuse summaries")
	}
	if _, err := w.Summarize(context.Background(), false, 1, 4); err == nil {
		t.Error("no active user must refuse summaries")
	}
	if u, g := w.Pending(); u != 0 || g != 0 {
		t.Errorf("pending %d %d", u, g)
	}
	var c Compactor
	for i := 0; i < 2; i++ { // the second pass skips the unchanged epoch
		if n, err := c.Tick(nil, ms.Global()); err != nil || n != 0 {
			t.Fatalf("compact %d: %v", n, err)
		}
	}
}

type fakeSlots struct {
	loaded  map[string]string
	removed []string
	used    []string
	loads   []string
}

func (f *fakeSlots) Loaded() map[string]string { return f.loaded }
func (f *fakeSlots) Remove(role string)        { f.removed = append(f.removed, role) }
func (f *fakeSlots) RemovePrincipalsExcept(keep []string) {
	for r := range f.loaded {
		if pid, ok := adapter.RolePrincipal(r); ok && !contains2(keep, pid) {
			delete(f.loaded, r)
		}
	}
}
func (f *fakeSlots) Load(_ *AdapterRegistry, role string) error {
	f.loads = append(f.loads, role)
	f.loaded[role] = "x"
	return nil
}
func (f *fakeSlots) UsePrincipals(acting []string) error { f.used = acting; return nil }

func contains2(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

func TestPrincipalAdaptersDropsAndSkipsWithoutActiveCheckpoint(t *testing.T) {
	reg := NewAdapterRegistry(t.TempDir())
	slots := &fakeSlots{loaded: map[string]string{adapter.PrincipalRole("group:other"): "old"}}
	pa := PrincipalAdapters{Slots: slots, Reg: reg}
	if err := pa.Apply([]string{"group:a", "user:alice"}); err != nil {
		t.Fatal(err)
	}
	if len(slots.loads) != 0 || fmt.Sprint(slots.used) != "[group:a user:alice]" || len(slots.loaded) != 0 {
		t.Fatalf("loads %v used %v loaded %v", slots.loads, slots.used, slots.loaded)
	}
	if len(slots.removed) != 2 { // no active checkpoint: both roles are cleared
		t.Fatalf("removed %v", slots.removed)
	}
}
