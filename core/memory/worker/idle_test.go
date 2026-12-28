package worker

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/memory/models"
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

// scriptedGen is a Generator that fails or answers with fixed texts, in order.
type scriptedGen struct {
	texts   []string
	errs    []error
	prompts []string
}

func (g *scriptedGen) Generate(ctx context.Context, prompt, _ string, _ int) (string, error) {
	i := len(g.prompts)
	g.prompts = append(g.prompts, prompt)
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if i < len(g.errs) && g.errs[i] != nil {
		return "", g.errs[i]
	}
	return g.texts[i], nil
}

func TestModelSummarizer_Summarize(t *testing.T) {
	ctx := context.Background()
	t.Run("a cancelled context is an error", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		_, err := ModelSummarizer{Gen: &scriptedGen{}, Ctx: cctx}.Summarize([]string{"passage"})
		assert.ErrorIs(t, err, context.Canceled)
	})
	t.Run("a model that only reasons leaves the start of the group", func(t *testing.T) {
		g := &scriptedGen{texts: []string{"We need to summarize this."}}
		r, err := ModelSummarizer{Gen: g, Ctx: ctx}.Summarize([]string{"the  crane\nlifts", "second"})
		require.NoError(t, err)
		assert.Equal(t, "the crane lifts", r)
	})
	t.Run("the start of a long group is cut", func(t *testing.T) {
		g := &scriptedGen{texts: []string{""}}
		r, err := ModelSummarizer{Gen: g, Ctx: ctx}.Summarize([]string{strings.Repeat("word ", 200)})
		require.NoError(t, err)
		assert.Equal(t, strings.Repeat("word ", 60), r)
	})
	t.Run("passages beyond 900 words are left out of the prompt", func(t *testing.T) {
		g := &scriptedGen{texts: []string{"sum"}}
		_, err := ModelSummarizer{Gen: g, Ctx: ctx}.Summarize([]string{strings.Repeat("alpha ", 500), strings.Repeat("beta ", 500)})
		require.NoError(t, err)
		assert.Contains(t, g.prompts[0], "alpha")
		assert.NotContains(t, g.prompts[0], "beta")
	})
	t.Run("a first passage beyond 900 words gives its start", func(t *testing.T) {
		g := &scriptedGen{texts: []string{"sum"}}
		_, err := ModelSummarizer{Gen: g, Ctx: ctx}.Summarize([]string{strings.Repeat("alpha ", 1000)})
		require.NoError(t, err)
		assert.Equal(t, 900, strings.Count(g.prompts[0], "alpha"))
	})
	t.Run("a failed fact pass keeps the summary", func(t *testing.T) {
		g := &scriptedGen{texts: []string{"sum"}, errs: []error{nil, errors.New("busy")}}
		r, err := ModelSummarizer{Gen: g, Ctx: ctx, FactLines: true}.Summarize([]string{"passage"})
		require.NoError(t, err)
		assert.Equal(t, "sum", r)
	})
}

// topicMemory is an in-RAM memory whose blocks form topics that wait for a summary.
func topicMemory(t *testing.T) *store.Memory {
	t.Helper()
	pm := store.NewRAMMemory(store.NewStructure(vec.NewHashEmbedder(64), store.DefaultStructConfig()))
	pm.Dir = t.TempDir()
	r := rand.New(rand.NewSource(5))
	topics := []string{"harbour", "orchard", "foundry", "library", "glacier", "market"}
	w := pm.AcquireWriter()
	defer w.Close()
	b := w.Begin(0)
	for i := 0; i < 120; i++ {
		var sb strings.Builder
		for j := 0; j < 40; j++ {
			fmt.Fprintf(&sb, "%s%d common%d ", topics[(i/6)%len(topics)], r.Intn(30), r.Intn(8))
		}
		b.Block(models.Ref(1000+i), sb.String())
	}
	_, err := b.Commit()
	require.NoError(t, err)
	return pm
}

func TestIdleWorker_Summarize(t *testing.T) {
	ctx := context.Background()
	t.Run("the summaries of the user's topics are written and appended to the file", func(t *testing.T) {
		pm := topicMemory(t)
		reactivated := 0
		w := &IdleWorker{Gen: &fakeGen{}, User: pm, Reactivate: func() { reactivated++ }}
		before, _ := w.Pending()
		require.Greater(t, before, 1)
		n, err := w.Summarize(ctx, false, 1, 0)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		assert.Equal(t, 1, reactivated)
		after, _ := w.Pending()
		assert.Equal(t, before-1, after)
		b, err := os.ReadFile(pm.File("summaries.jsonl"))
		require.NoError(t, err)
		assert.Contains(t, string(b), "two sentences. here.")
	})
	t.Run("the override replaces the model", func(t *testing.T) {
		g := &fakeGen{}
		w := &IdleWorker{Gen: g, Global: topicMemory(t), Override: ModelSummarizer{Gen: &scriptedGen{texts: []string{"other"}}, Ctx: ctx}}
		n, err := w.Summarize(ctx, true, 1, 8)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		assert.Empty(t, g.calls)
	})
	t.Run("a cancelled context writes nothing", func(t *testing.T) {
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		pm := topicMemory(t)
		n, err := (&IdleWorker{Gen: &scriptedGen{}, Global: pm}).Summarize(cctx, true, 3, 8)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, n)
		assert.NoFileExists(t, pm.File("summaries.jsonl"))
	})
}

func TestIdleWorker_Pending(t *testing.T) {
	t.Run("user and global are counted apart", func(t *testing.T) {
		pm := topicMemory(t)
		u, g := (&IdleWorker{Global: pm}).Pending()
		assert.Zero(t, u)
		assert.Positive(t, g)
		u2, g2 := (&IdleWorker{User: pm}).Pending()
		assert.Equal(t, g, u2)
		assert.Zero(t, g2)
	})
}

func TestCompactor_Tick(t *testing.T) {
	e := newTeamEnv(t)
	sc, err := e.mgr.PrincipalScope("team")
	require.NoError(t, err)
	g := &store.Memory{PID: teamPID, Kind: models.Group, Scope: sc}
	var c Compactor
	t.Run("several runs are merged into one", func(t *testing.T) {
		e.write(t, "alice", "team", 100)
		require.NoError(t, sc.Flush())
		e.write(t, "alice", "team", 200)
		require.NoError(t, sc.Flush())
		require.Equal(t, 2, sc.Stats().Runs)
		n, err := c.Tick(g)
		require.NoError(t, err)
		assert.Equal(t, 2, n)
		assert.Equal(t, 1, sc.Stats().Runs)
		assert.Equal(t, int64(2), sc.Blocks())
	})
	t.Run("deleted blocks leave the disk", func(t *testing.T) {
		ref := e.write(t, "alice", "team", 300)
		_, err := sc.ForgetRefs([]models.Ref{ref})
		require.NoError(t, err)
		require.Positive(t, sc.Stats().Tombstones)
		_, err = c.Tick(g)
		require.NoError(t, err)
		assert.Zero(t, sc.Stats().Tombstones)
	})
	t.Run("a store that cannot be compacted is an error", func(t *testing.T) {
		e.write(t, "alice", "team", 400)
		ref := e.write(t, "alice", "team", 500)
		_, err := sc.ForgetRefs([]models.Ref{ref})
		require.NoError(t, err)
		require.NoError(t, sc.Close())
		_, err = new(Compactor).Tick(g)
		assert.Error(t, err)
	})
}

func TestRunWhenIdle(t *testing.T) {
	t.Run("a long pause runs the step", func(t *testing.T) {
		ran := make(chan struct{}, 1)
		stop := RunWhenIdle(context.Background(), time.Minute, func() time.Time { return time.Now().Add(-time.Hour) }, func(context.Context) {
			select {
			case ran <- struct{}{}:
			default:
			}
		})
		defer stop()
		select {
		case <-ran:
		case <-time.After(20 * time.Second):
			assert.Fail(t, "the step did not run")
		}
	})
	t.Run("a recent turn keeps it waiting", func(t *testing.T) {
		asked := make(chan struct{}, 8)
		ran := false
		stop := RunWhenIdle(context.Background(), time.Minute, func() time.Time { asked <- struct{}{}; return time.Now() }, func(context.Context) { ran = true })
		select {
		case <-asked:
		case <-time.After(20 * time.Second):
		}
		stop()
		assert.False(t, ran)
	})
}
