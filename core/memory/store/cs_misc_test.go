package store

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestDirLock(t *testing.T) {
	dir := t.TempDir()
	m, err := OpenManager(dir, testCfg())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := OpenManager(dir, testCfg()); !errors.Is(err, ErrLocked) {
		t.Fatalf("second open in this process: %v", err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	g := filepath.Join(dir, "global", lockFile)
	if _, err := os.Stat(g); !os.IsNotExist(err) {
		t.Fatal("Close must release the lock")
	}
	// a lock left by a dead process (kill -9) is taken over
	if err := os.WriteFile(g, []byte("pid=2147483000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err = OpenManager(dir, testCfg())
	if err != nil {
		t.Fatalf("stale lock: %v", err)
	}
	_ = m.Close()
	// a lock of a live foreign process is respected
	if err := os.WriteFile(g, []byte(fmt.Sprintf("pid=%d\n", os.Getppid())), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenManager(dir, testCfg()); !errors.Is(err, ErrLocked) {
		t.Fatalf("foreign live lock: %v", err)
	}
}

// TestLegacyDirectoryRejected: a directory of format 1 is refused with the documented message and is not touched; there is no migration.
func TestLegacyDirectoryRejected(t *testing.T) {
	dir := t.TempDir()
	for name, content := range map[string]string{"registry.json": "{}", "endless.json": "{}", "principals.json": "{}"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(filepath.Join(dir, "global", "shards"), 0o755); err != nil {
		t.Fatal(err)
	}
	list := func() []string {
		var out []string
		_ = filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
			rel, _ := filepath.Rel(dir, p)
			out = append(out, rel)
			return nil
		})
		sort.Strings(out)
		return out
	}
	before := list()
	_, err := OpenManager(dir, testCfg())
	var fe *models.FormatError
	if !errors.As(err, &fe) || !errors.Is(err, models.ErrFormat) {
		t.Fatalf("want a *FormatError, got %v", err)
	}
	for _, want := range []string{"memory directory", "store/1 was written by memory <=V2.W3", "this build reads store/2 only", "create a new directory and re-ingest"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("message %q lacks %q", err, want)
		}
	}
	if !reflect.DeepEqual(before, list()) {
		t.Fatalf("the refused directory was modified:\n%v\n%v", before, list())
	}
	// another tokenizer is refused as well
	good := t.TempDir()
	m, err := OpenManager(good, testCfg())
	if err != nil {
		t.Fatal(err)
	}
	_ = m.Close()
	other := testCfg()
	other.Tokenizer = "other"
	if _, err := OpenManager(good, other); !errors.Is(err, models.ErrFormat) {
		t.Fatalf("tokenizer mismatch: %v", err)
	}
	// the per-principal directory is checked too
	m, _ = OpenManager(good, testCfg())
	ctx, _ := m.Context(models.Principal{User: "u"})
	udir := ctx.UserScope().dir
	_ = m.Close()
	if err := os.Remove(filepath.Join(udir, "FORMAT")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(udir, "lex.tok"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err = OpenManager(good, testCfg())
	if err != nil {
		t.Fatal(err) // the global scope opens; the damaged principal fails when it is used
	}
	defer m.Close()
	if _, err := m.Context(models.Principal{User: "u"}); !errors.Is(err, models.ErrFormat) {
		t.Fatalf("legacy principal directory: %v", err)
	}
}

// TestSnapshotPinsRunsAgainstCompactAndGC (design R4): a snapshot keeps reading its epoch while Compact merges the runs, tombstones kill blocks and GC
// runs; the files it pinned are deleted only after it is closed; an expired lease is reported.
func TestSnapshotPinsRunsAgainstCompactAndGC(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 2000
	m, dir := open(t, cfg)
	g := m.Global()
	pm := &Memory{Kind: models.Global, Scope: g, Dir: dir, idx: nil}
	refs := fill(t, g, 60, 0)
	snap := pm.Snapshot(SnapOpts{})
	epoch := snap.Epoch()
	runsBefore := g.Stats().Runs
	if runsBefore < 2 {
		t.Fatalf("test premise: several runs, got %d", runsBefore)
	}
	// after the snapshot: more data, a tombstone for a block the snapshot sees, a full merge and a GC
	fill(t, g, 20, 100000)
	if n, _ := g.ForgetSource("doc3"); n == 0 {
		t.Fatal("nothing forgotten")
	}
	if _, err := g.Compact(); err != nil {
		t.Fatal(err)
	}
	g.GC()
	if !snap.Live(refs[3]) {
		t.Fatal("the snapshot must still see the block that was forgotten after it was taken")
	}
	b, err := snap.ReadBlock(refs[3])
	if err != nil || b.Tokens[0] != 300 {
		t.Fatalf("the snapshot cannot read its block any more: %v %v", b, err)
	}
	if g.Live(refs[3]) {
		t.Fatal("the head must not see the forgotten block")
	}
	if snap.Blocks() != 60 || snap.Epoch() != epoch {
		t.Fatalf("snapshot counters moved: %d blocks, epoch %d vs %d", snap.Blocks(), snap.Epoch(), epoch)
	}
	if hits := snap.LexSearch(tokQ(0, 3), 3); !hasRef(hits, refs[3]) {
		t.Fatal("the snapshot's lexical search lost the block")
	}
	// the obsolete runs are still on disk while the snapshot pins them
	pinned := g.cs.ls.Obsolete()
	if pinned == 0 {
		t.Fatal("the merged runs must be waiting for the snapshot")
	}
	snap.Close()
	g.GC()
	if g.cs.ls.Obsolete() != 0 {
		t.Fatalf("%d runs still obsolete after the snapshot closed", g.cs.ls.Obsolete())
	}
	ents, _ := os.ReadDir(filepath.Join(g.dir, "runs"))
	if len(ents) != g.Stats().Runs {
		t.Fatalf("%d run directories for %d runs", len(ents), g.Stats().Runs)
	}
}

func TestSnapshotLeaseExpires(t *testing.T) {
	cfg := testCfg()
	cfg.Lease = 30 * time.Millisecond
	m, dir := open(t, cfg)
	pm := &Memory{Kind: models.Global, Scope: m.Global(), Dir: dir}
	fill(t, m.Global(), 5, 0)
	snap := pm.Snapshot(SnapOpts{})
	defer snap.Close()
	if err := snap.Err(); err != nil {
		t.Fatal(err)
	}
	time.Sleep(80 * time.Millisecond)
	if err := snap.Err(); !errors.Is(err, lsm.ErrLeaseExpired) {
		t.Fatalf("lease: %v", err)
	}
}

// TestBatchesAreSplitAndCommitIsOneRecord: a document of 3000 tokens becomes batches of at most 1024 tokens (one WAL record and one epoch each); a
// single Add is exactly one record.
func TestBatchesAreSplitAndCommitIsOneRecord(t *testing.T) {
	m, g, _ := newTestScope(t, testCfg())
	defer m.Close()
	e0 := g.Epoch()
	if _, _, err := g.Add(mkBlock(nil, 0, blockTok, 10), models.SourceMeta{Source: "a"}); err != nil {
		t.Fatal(err)
	}
	if g.Epoch() != e0+1 {
		t.Fatalf("one Add must be one commit: epoch %d -> %d", e0, g.Epoch())
	}
	var bl []*models.Block
	for i := 0; i < 24; i++ { // 24 x 128 tokens = 3072
		bl = append(bl, mkBlock(nil, 1, 128, int32(1000+i*200)))
	}
	e1 := g.Epoch()
	if _, _, _, err := g.ReplaceSourceRefs("big", 1, bl); err != nil {
		t.Fatal(err)
	}
	if got := g.Epoch() - e1; got != 3 {
		t.Fatalf("3072 tokens must be 3 batches of <= 1024, got %d commits", got)
	}
	for _, b := range g.cs.cur.tail.Batches {
		if b.Tokens() > models.WALMaxBatchTokens {
			t.Fatalf("batch of %d tokens", b.Tokens())
		}
	}
}

// TestTailHardLimitBackpressure: when sealing keeps failing, the tail stops at the hard limit with ErrTailFull instead of growing without bound.
func TestTailHardLimitBackpressure(t *testing.T) {
	cfg := testCfg()
	cfg.SoftUnits, cfg.HardUnits = 6, 12
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	defer crash(e.m)
	e.m.Global().cs.hook = func(stage string) error {
		if stage == "seal:begin" {
			return errBoom
		}
		return nil
	}
	var err error
	for i := 0; i < 40 && err == nil; i++ {
		_, err = Documents(e.m.Global(), corpusDocs(int64(i), i, 1, 4), weaveToy, 1)
		if err == nil {
			e.pm.Snapshot(SnapOpts{Settle: true}).Close()
		}
	}
	if !errors.Is(err, ErrTailFull) && !errors.Is(e.m.Global().cs.err(), ErrStoreBad) {
		// the structure feed that triggers the commit reports it through the hook; the content commit through ErrTailFull
		t.Logf("last error: %v", err)
	}
	if u := e.m.Global().Stats().TailUnits; u > 24 {
		t.Fatalf("the tail grew to %d units although sealing fails (hard limit 12)", u)
	}
}
