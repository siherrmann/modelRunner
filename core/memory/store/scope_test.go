package store

import (
	"bytes"
	"fmt"
	"io/fs"
	"math/rand"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func open(t *testing.T, cfg Config) (*Manager, string) {
	t.Helper()
	dir := t.TempDir()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m, dir
}

// fill stores n blocks of blockTok tokens (block i holds tokens tok+100*i ...), source doc<i%7>.
func fill(t *testing.T, sc *Scope, n int, tok int32) []models.Ref {
	t.Helper()
	var refs []models.Ref
	for i := 0; i < n; i++ {
		b := mkBlock(nil, i%7, blockTok, tok+int32(i*100))
		ref, _, err := sc.Add(b, models.SourceMeta{Source: fmt.Sprintf("doc%d", i%7), Version: 1})
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, ref)
	}
	return refs
}

// query tokens that hit block i of a fill(.., tok) range.
func tokQ(tok int32, i int) []int32 { return []int32{tok + int32(i*100) + 1, tok + int32(i*100) + 2} }

func hasRef(hits []models.LexHit, r models.Ref) bool {
	for _, h := range hits {
		if h.Ref == r {
			return true
		}
	}
	return false
}

func TestIsolationAndACL(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	fill(t, m.Global(), 40, 0)
	alice, _ := m.Context(models.Principal{User: "alice"})
	bob, _ := m.Context(models.Principal{User: "bob"})
	ra := fill(t, alice.UserScope(), 30, 5000)
	fill(t, bob.UserScope(), 30, 9000)
	for _, hs := range bob.LexSearchAll(tokQ(5000, 3), 50) {
		if hasRef(hs.Hits, ra[3]) {
			t.Fatal("bob found alice's block")
		}
	}
	if _, err := bob.ReadBlock(ra[0]); err != models.ErrDenied {
		t.Fatalf("bob read alice's block: %v", err)
	}
	if _, err := bob.PromoteToGlobal(ra[:1], func(models.PromotionRequest) bool { return true }); err != models.ErrDenied {
		t.Fatalf("promoting a foreign block: %v", err)
	}
	if _, err := m.Context(models.Principal{User: "../etc"}); err == nil {
		t.Fatal("path-like user id accepted")
	}
	if _, err := bob.GlobalWriter(); err != models.ErrDenied {
		t.Fatal("global write without role")
	}
	if _, err := m.DeleteUser(models.Principal{User: "bob"}, "alice"); err != models.ErrDenied {
		t.Fatal("bob may not delete alice")
	}
	// global ACL: only group med sees the global scope
	_ = m.SetGlobalACL([]string{"med"})
	anon, _ := m.Context(models.Principal{User: "carol"})
	for _, hs := range anon.LexSearchAll(tokQ(0, 5), 50) {
		if hs.Kind == models.Global {
			t.Fatal("global visible without the group")
		}
	}
	doc, _ := m.Context(models.Principal{User: "dora", Groups: []string{"med"}})
	seen := false
	for _, hs := range doc.LexSearchAll(tokQ(0, 5), 50) {
		seen = seen || hs.Kind == models.Global && len(hs.Hits) > 0
	}
	if !seen {
		t.Fatal("group member does not see global")
	}
}

type sinkFunc func([]uint64)

func (f sinkFunc) Forgotten(i []uint64) { f(i) }

// TestForgetAcrossRunsAndReopen: a source is forgotten from blocks that live in several sealed runs; the answer survives a reopen.
func TestForgetAcrossRunsAndReopen(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 2500 // many small runs
	var gone []uint64
	var mu sync.Mutex
	cfg.Sink = sinkFunc(func(ids []uint64) { mu.Lock(); gone = append(gone, ids...); mu.Unlock() })
	m, dir := open(t, cfg)
	g := m.Global()
	refs := fill(t, g, 300, 0) // doc0..doc6 round robin over 300 blocks
	if g.Stats().Runs < 2 {
		t.Fatalf("expected several runs, got %+v", g.Stats())
	}
	n, err := g.ForgetSource("doc3")
	if err != nil {
		t.Fatal(err)
	}
	if n < 40 || g.Blocks() != int64(300-n) {
		t.Fatalf("forgot %d, blocks %d", n, g.Blocks())
	}
	mu.Lock()
	if len(gone) != n {
		t.Fatalf("sink saw %d of %d", len(gone), n)
	}
	mu.Unlock()
	check := func(g *Scope) {
		for i := 0; i < 300; i++ {
			hits := g.LexSearch(tokQ(0, i), 3)
			if i%7 == 3 {
				for _, h := range hits {
					for _, id := range gone {
						if uint64(h.Ref) == id {
							t.Fatal("retrieved a forgotten block")
						}
					}
				}
				if g.Live(refs[i]) {
					t.Fatalf("block %d should be gone", i)
				}
			} else if !hasRef(hits, refs[i]) {
				t.Fatalf("block %d not found", i)
			}
		}
	}
	check(g)
	m.Close()
	m2, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	if m2.Global().Blocks() != int64(300-n) {
		t.Fatalf("after reopen: %d blocks", m2.Global().Blocks())
	}
	check(m2.Global())
}

func TestDeleteUserGDPRAndPromotion(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 4000
	var forgotten atomic.Int64
	cfg.Sink = sinkFunc(func(ids []uint64) { forgotten.Add(int64(len(ids))) })
	m, dir := open(t, cfg)
	ctx, _ := m.Context(models.Principal{User: "erin"})
	refs := fill(t, ctx.UserScope(), 100, 0)
	// not approved
	if _, err := ctx.PromoteToGlobal(refs[:3], func(models.PromotionRequest) bool { return false }); err != models.ErrNotAppro {
		t.Fatalf("got %v", err)
	}
	if m.Global().Blocks() != 0 {
		t.Fatal("blocks promoted without approval")
	}
	var seen models.PromotionRequest
	n, err := ctx.PromoteToGlobal(refs[:3], func(pr models.PromotionRequest) bool { seen = pr; return true })
	if err != nil || n == 0 || len(seen.Blocks) != 3 {
		t.Fatalf("promote: %d %v %+v", n, err, seen)
	}
	// another user now finds the promoted knowledge
	other, _ := m.Context(models.Principal{User: "frank"})
	found := false
	for _, hs := range other.LexSearchAll(tokQ(0, 1), 5) {
		found = found || hs.Kind == models.Global && len(hs.Hits) > 0
	}
	if !found {
		t.Fatal("promoted block not visible to others")
	}
	udir := filepath.Join(dir, "users", userTag("erin"))
	if _, err := os.Stat(udir); err != nil {
		t.Fatal(err)
	}
	cnt, err := m.DeleteUser(models.Principal{User: "erin"}, "erin")
	if err != nil || cnt != 100 {
		t.Fatalf("delete: %d %v", cnt, err)
	}
	if _, err := os.Stat(udir); !os.IsNotExist(err) {
		t.Fatal("user directory still exists")
	}
	if forgotten.Load() < 100 {
		t.Fatalf("sink saw %d retractions", forgotten.Load())
	}
	if m.Global().Blocks() != 0 {
		t.Fatalf("promoted blocks remain: %d", m.Global().Blocks())
	}
	// nothing of erin remains on disk anywhere
	filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err == nil && bytes.Contains([]byte(p), []byte(userTag("erin"))) {
			t.Fatalf("leftover %s", p)
		}
		return nil
	})
}

func TestExportUser(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	ctx, _ := m.Context(models.Principal{User: "gil"})
	fill(t, ctx.UserScope(), 80, 0)
	var buf bytes.Buffer
	if err := m.ExportUser(models.Principal{User: "gil"}, "gil", &buf); err != nil {
		t.Fatal(err)
	}
	if buf.Len() < 3000 {
		t.Fatalf("export too small: %d", buf.Len())
	}
	if err := m.ExportUser(models.Principal{User: "mallory"}, "gil", &buf); err != models.ErrDenied {
		t.Fatal("foreign export allowed")
	}
}

func TestQuotaAndStream(t *testing.T) {
	cfg := testCfg()
	cfg.Quota = models.Quota{MaxBlocks: 20}
	m, _ := open(t, cfg)
	ctx, _ := m.Context(models.Principal{User: "hal"})
	var bl []*models.Block
	for i := 0; i < 25; i++ {
		bl = append(bl, mkBlock(nil, i%3, 16, int32(i*100)))
	}
	refs, err := ctx.AppendStream(bl)
	if err != models.ErrQuota || len(refs) != 20 {
		t.Fatalf("quota: %d refs, err %v", len(refs), err)
	}
	if ctx.UserScope().StreamPos() != 20*16 {
		t.Fatalf("stream pos %d", ctx.UserScope().StreamPos())
	}
}

func TestReplaceSourceVersions(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	g := m.Global()
	mk := func(topics ...int) []*models.Block {
		var bl []*models.Block
		for _, tp := range topics {
			bl = append(bl, mkBlock(nil, tp, 16, int32(tp*100)))
		}
		return bl
	}
	if _, _, err := g.ReplaceSource("d", 1, mk(1, 2, 3)); err != nil {
		t.Fatal(err)
	}
	added, removed, err := g.ReplaceSource("d", 2, mk(1, 2, 4))
	if err != nil || added != 1 || removed != 1 || g.Blocks() != 3 {
		t.Fatalf("added %d removed %d blocks %d err %v", added, removed, g.Blocks(), err)
	}
}

// TestCrashRecoveryFromCopy: the directory is copied while the store is open and unsealed (what a killed process leaves: runs of earlier seals plus the
// WAL); the copy opens, replays the WAL and holds every block.
func TestCrashRecoveryFromCopy(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 6000
	m, dir := open(t, cfg)
	ctx, _ := m.Context(models.Principal{User: "ivy"})
	refs := fill(t, ctx.UserScope(), 130, 0)
	if st := ctx.UserScope().Stats(); st.Runs == 0 || st.TailBatches == 0 {
		t.Fatalf("the copy should hold runs and a tail: %+v", st)
	}
	dst := t.TempDir()
	filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, p)
		if d.IsDir() {
			return os.MkdirAll(filepath.Join(dst, rel), 0o755)
		}
		if filepath.Base(p) == lockFile {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		return os.WriteFile(filepath.Join(dst, rel), b, 0o644)
	})
	m2, err := OpenManager(dst, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	ctx2, _ := m2.Context(models.Principal{User: "ivy"})
	if got := ctx2.UserScope().Blocks(); got != 130 {
		t.Fatalf("recovered %d of 130 blocks", got)
	}
	for _, i := range []int{0, 60, 129} {
		if _, err := ctx2.ReadBlock(refs[i]); err != nil {
			t.Fatalf("block %d: %v", i, err)
		}
		if !hasRef(ctx2.UserScope().LexSearch(tokQ(0, i), 3), refs[i]) {
			t.Fatalf("block %d not searchable", i)
		}
	}
}

func TestConcurrentReadWrite(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 5000
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(10))
	ctx, _ := m.Context(models.Principal{User: "jo"})
	fill(t, m.Global(), 200, 0)
	var stop atomic.Bool
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; !stop.Load(); i++ {
				for _, hs := range ctx.LexSearchAll(tokQ(0, (i+w)%200), 8) {
					for _, h := range hs.Hits {
						if _, err := ctx.ReadBlock(h.Ref); err != nil {
							if sc, e2 := ctx.ScopeOfRef(h.Ref); e2 == nil && sc.Live(h.Ref) {
								t.Errorf("read %v: %v", h.Ref, err)
								return
							}
						}
					}
				}
			}
		}(w)
	}
	for i := 0; i < 300; i++ {
		b := mkBlock(nil, i%10, 16, int32(50000+i*50+r.Intn(3)*0))
		if _, _, err := ctx.UserScope().Add(b, models.SourceMeta{Source: "stream", Pos0: i * 16}); err != nil {
			t.Fatal(err)
		}
		if i%50 == 0 {
			ctx.UserScope().ForgetSource("nothing")
		}
	}
	stop.Store(true)
	wg.Wait()
	if got := ctx.UserScope().Blocks(); got != 300 {
		t.Fatalf("blocks %d", got)
	}
}

func TestScope_Kind(t *testing.T) {
	t.Run("global and person", func(t *testing.T) {
		m, _ := open(t, testCfg())
		assert.Equal(t, models.Global, m.Global().Kind())
		assert.Equal(t, models.User, contextOf(t, m, "alice").UserScope().Kind())
	})
}

func TestScope_StreamPos(t *testing.T) {
	t.Run("continues behind the last live block after a restart", func(t *testing.T) {
		dir := t.TempDir()
		m, err := OpenManager(dir, testCfg())
		require.NoError(t, err)
		c := contextOf(t, m, "alice")
		assert.Zero(t, c.UserScope().StreamPos())
		_, err = c.AppendStream([]*models.Block{mkBlock(nil, 1, 10, 10), mkBlock(nil, 1, 6, 50)})
		require.NoError(t, err)
		assert.Equal(t, int64(16), c.UserScope().StreamPos())
		require.NoError(t, m.Close())
		m, err = OpenManager(dir, testCfg())
		require.NoError(t, err)
		defer m.Close()
		assert.Equal(t, int64(16), contextOf(t, m, "alice").UserScope().StreamPos())
	})
}

func TestScope_checkQuota(t *testing.T) {
	t.Run("a store above its byte limit takes nothing more", func(t *testing.T) {
		cfg := testCfg()
		cfg.Quota.MaxBytes = 1
		m, _ := open(t, cfg)
		sc := contextOf(t, m, "alice").UserScope()
		fill(t, sc, 1, 10)
		require.Greater(t, sc.DiskBytes(), int64(1))
		_, _, err := sc.Add(mkBlock(nil, 1, 4, 90), models.SourceMeta{Source: "s"})
		assert.ErrorIs(t, err, models.ErrQuota)
		assert.Equal(t, int64(1), sc.Blocks())
		fill(t, m.Global(), 2, 10) // the global scope has no quota
	})
}

func TestScope_DiskBytes(t *testing.T) {
	t.Run("the sealed runs count", func(t *testing.T) {
		m, _ := open(t, testCfg())
		fill(t, m.Global(), 5, 10)
		require.NoError(t, m.Global().Flush())
		var want int64
		for _, r := range m.Global().cs.cur.runs {
			want += r.run.Bytes
		}
		assert.Positive(t, want)
		assert.Equal(t, want+m.Global().cs.wal.Bytes(), m.Global().DiskBytes())
	})
}

func TestScope_writerErr(t *testing.T) {
	m, _ := open(t, testCfg())
	sc := m.Global()
	ref := fill(t, sc, 1, 10)[0]
	require.NoError(t, m.Close())
	b := mkBlock(nil, 1, 4, 90)
	for name, call := range map[string]func() error{
		"Add":           func() error { _, _, err := sc.Add(b, models.SourceMeta{Source: "s"}); return err },
		"AppendStream":  func() error { _, err := sc.AppendStream([]*models.Block{b}); return err },
		"ReplaceSource": func() error { _, _, err := sc.ReplaceSource("s", 1, []*models.Block{b}); return err },
		"ForgetRefs":    func() error { _, err := sc.ForgetRefs([]models.Ref{ref}); return err },
		"ForgetSource":  func() error { _, err := sc.ForgetSource("doc0"); return err },
		"ReadBlock":     func() error { _, err := sc.ReadBlock(ref); return err },
	} {
		t.Run(name+" on a closed scope", func(t *testing.T) { assert.ErrorIs(t, call(), models.ErrClosed) })
	}
	t.Run("a mark on a closed scope has no epoch", func(t *testing.T) { assert.Zero(t, sc.Mark(0, 1)) })
	t.Run("a closed scope lists no blocks", func(t *testing.T) { assert.Empty(t, sc.allRefs()) })
}

func TestScope_Add(t *testing.T) {
	t.Run("a refused block changes nothing and does not block the next one", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := m.Global()
		for _, b := range []*models.Block{{}, {Tokens: make([]int32, 5000)}} {
			_, _, err := sc.Add(b, models.SourceMeta{Source: "s"})
			assert.Error(t, err)
		}
		assert.Zero(t, sc.Epoch())
		_, isNew, err := sc.Add(mkBlock(nil, 1, 4, 10), models.SourceMeta{Source: "s"})
		require.NoError(t, err)
		assert.True(t, isNew)
	})
}

func TestScope_ReplaceSourceRefsBy(t *testing.T) {
	t.Run("a version with a refused block keeps the old one", func(t *testing.T) {
		m, _ := open(t, testCfg())
		sc := m.Global()
		_, _, refs, err := sc.ReplaceSourceRefs("d", 1, []*models.Block{mkBlock(nil, 1, 4, 10)})
		require.NoError(t, err)
		_, removed, _, err := sc.ReplaceSourceRefs("d", 2, []*models.Block{mkBlock(nil, 1, 4, 50), {}})
		assert.Error(t, err)
		assert.Zero(t, removed)
		assert.True(t, sc.Live(refs[0]))
	})
}

func TestScope_ForgetRefs(t *testing.T) {
	m, _ := open(t, testCfg())
	refs := fill(t, m.Global(), 2, 10)
	t.Run("a block of another scope", func(t *testing.T) {
		_, err := m.Global().ForgetRefs([]models.Ref{refs[0], models.RefOf(7, 1)})
		assert.ErrorIs(t, err, models.ErrDenied)
		assert.True(t, m.Global().Live(refs[0]))
	})
	t.Run("a block that is gone already", func(t *testing.T) {
		n, err := m.Global().ForgetRefs(refs[:1])
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		ep := m.Global().Epoch()
		n, err = m.Global().ForgetRefs(refs[:1])
		require.NoError(t, err)
		assert.Zero(t, n)
		assert.Equal(t, ep, m.Global().Epoch())
		assert.Len(t, fill(t, m.Global(), 1, 900), 1, "the writer lock is free")
	})
}

func TestScope_ReadBlock(t *testing.T) {
	m, _ := open(t, testCfg())
	refs := fill(t, m.Global(), 1, 10)
	t.Run("another scope", func(t *testing.T) {
		_, err := m.Global().ReadBlock(models.RefOf(7, refs[0].Block()))
		assert.ErrorIs(t, err, models.ErrDenied)
		assert.False(t, m.Global().Live(models.RefOf(7, refs[0].Block())))
	})
	t.Run("an unknown block", func(t *testing.T) {
		_, err := m.Global().ReadBlock(models.RefOf(0, 99))
		assert.ErrorContains(t, err, "not found")
	})
}
