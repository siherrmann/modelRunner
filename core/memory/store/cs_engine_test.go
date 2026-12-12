package store

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func newTestScope(t *testing.T, cfg Config) (*Manager, *Scope, string) {
	t.Helper()
	dir := t.TempDir()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return m, m.Global(), dir
}

func docBlocks(doc, n int) []*models.Block {
	var bl []*models.Block
	for i := 0; i < n; i++ {
		bl = append(bl, mkBlock(nil, doc, blockTok, int32(1000*doc+blockTok*i)))
	}
	return bl
}

// TestEngineAddReadReopen: writes, a BM25 search, a clean close (which seals), reopen without replay, same answers.
func TestEngineAddReadReopen(t *testing.T) {
	cfg := testCfg()
	m, g, dir := newTestScope(t, cfg)
	for d := 1; d <= 5; d++ {
		if _, _, _, err := g.ReplaceSourceRefs(fmt.Sprintf("doc%d", d), 1, docBlocks(d, 6)); err != nil {
			t.Fatal(err)
		}
	}
	q := []int32{3000 + 2*blockTok + 1, 3000 + 2*blockTok + 2}
	h1 := g.LexSearch(q, 3)
	if len(h1) == 0 {
		t.Fatal("no lexical hit")
	}
	b, err := g.ReadBlock(h1[0].Ref)
	if err != nil || b.Tokens[0] != 3000+2*blockTok {
		t.Fatalf("hit block %v err %v", b, err)
	}
	if g.Blocks() != 30 || g.Tokens() != 30*blockTok {
		t.Fatalf("blocks %d tokens %d", g.Blocks(), g.Tokens())
	}
	ep := g.Epoch()
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	m, err = OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g = m.Global()
	st := g.Stats()
	if st.TailBatches != 0 || st.Runs == 0 || g.Epoch() != ep {
		t.Fatalf("after a clean close nothing must be replayed: %+v epoch %d want %d", st, g.Epoch(), ep)
	}
	h2 := g.LexSearch(q, 3)
	if fmt.Sprint(h1) != fmt.Sprint(h2) {
		t.Fatalf("hits changed over reopen:\n%v\n%v", h1, h2)
	}
	if g.Blocks() != 30 {
		t.Fatalf("blocks %d", g.Blocks())
	}
}

// TestEngineCrashReplay: a process killed after the commits (no seal) leaves the WAL; the reopen replays it and sees the same state.
func TestEngineCrashReplay(t *testing.T) {
	cfg := testCfg()
	m, g, dir := newTestScope(t, cfg)
	for d := 1; d <= 3; d++ {
		if _, _, _, err := g.ReplaceSourceRefs(fmt.Sprintf("doc%d", d), 1, docBlocks(d, 4)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := g.ForgetSource("doc2"); err != nil {
		t.Fatal(err)
	}
	q := []int32{1000 + blockTok + 1}
	want := g.LexSearch(q, 5)
	wantEp := g.Epoch()
	crash(m)
	m2, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	g2 := m2.Global()
	if st := g2.Stats(); st.TailBatches == 0 {
		t.Fatalf("expected a replayed tail: %+v", st)
	}
	if g2.Epoch() != wantEp || g2.Blocks() != 8 {
		t.Fatalf("epoch %d (want %d) blocks %d (want 8)", g2.Epoch(), wantEp, g2.Blocks())
	}
	if got := g2.LexSearch(q, 5); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("hits differ after replay:\n%v\n%v", got, want)
	}
	if got := g2.LexSearch([]int32{2000 + 1}, 5); len(got) != 0 {
		t.Fatalf("a forgotten document is still searchable: %v", got)
	}
}

func TestEngineDedupAndProvenance(t *testing.T) {
	m, g, _ := newTestScope(t, testCfg())
	defer m.Close()
	b := mkBlock(nil, 1, blockTok, 100)
	r1, new1, err := g.Add(b, models.SourceMeta{Source: "a", Version: 1, Writer: 1})
	if err != nil || !new1 {
		t.Fatal(err, new1)
	}
	r2, new2, err := g.Add(b, models.SourceMeta{Source: "b", Version: 1, Writer: 2})
	if err != nil || new2 || r2 != r1 {
		t.Fatalf("dedup: %v %v %v", r2, new2, err)
	}
	if g.Blocks() != 1 {
		t.Fatalf("blocks %d", g.Blocks())
	}
	var kinds []models.ProvKind
	_ = g.Provenance(func(p models.ProvRec) bool { kinds = append(kinds, p.Kind); return true })
	if fmt.Sprint(kinds) != fmt.Sprint([]models.ProvKind{models.ProvNew, models.ProvDup}) {
		t.Fatalf("provenance %v", kinds)
	}
	if n, _ := g.ForgetSource("a"); n != 1 {
		t.Fatalf("forget a = %d (the block is gone for every source)", n)
	}
	if g.Blocks() != 0 || g.Live(r1) {
		t.Fatal("block must be dead")
	}
}

func TestFormatStore2Directory(t *testing.T) {
	m, _, dir := newTestScope(t, testCfg())
	defer m.Close()
	b, err := os.ReadFile(filepath.Join(dir, "FORMAT"))
	if err != nil || string(b) != "gpuer-memory store/2 tokenizer=test dim=64\n" {
		t.Fatalf("FORMAT %q %v", b, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "global", "LOCK")); err != nil {
		t.Fatal("global scope must hold its LOCK:", err)
	}
	if _, err := OpenManager(dir, testCfg()); err == nil {
		t.Fatal("a second open of the same directory must fail")
	}
}

// TestEngineSealCompactDrop: small tails seal often; four level-0 runs merge into one; a forgotten document leaves the disk at Compact.
func TestEngineSealCompactDrop(t *testing.T) {
	cfg := testCfg()
	cfg.SoftBytes = 1500
	m, g, dir := newTestScope(t, cfg)
	for d := 1; d <= 30; d++ {
		if _, _, _, err := g.ReplaceSourceRefs(fmt.Sprintf("doc%d", d), 1, docBlocks(d, 3)); err != nil {
			t.Fatal(err)
		}
	}
	st := g.Stats()
	if st.Runs < 2 || st.Runs > 12 {
		t.Fatalf("runs %d: seals/compaction policy off", st.Runs)
	}
	lv := map[int]int{}
	for _, r := range g.cs.cur.runs {
		lv[r.run.Level]++
	}
	if lv[0] >= 4 {
		t.Fatalf("level-0 runs not merged: %v", lv)
	}
	if n, err := g.ForgetSource("doc7"); err != nil || n != 3 {
		t.Fatalf("forget: %d %v", n, err)
	}
	q := []int32{7000 + 1}
	if hits := g.LexSearch(q, 3); len(hits) != 0 {
		t.Fatalf("forgotten doc is searchable: %v", hits)
	}
	if _, err := g.Compact(); err != nil {
		t.Fatal(err)
	}
	if st := g.Stats(); st.Runs != 1 {
		t.Fatalf("after Compact: %d runs", st.Runs)
	}
	var stored int64
	for _, r := range g.cs.cur.runs {
		stored += r.meta.Blocks
		if r.has(fDead) {
			t.Fatal("a full merge keeps no tombstones")
		}
	}
	if stored != 87 {
		t.Fatalf("the runs hold %d blocks, want 87 (the forgotten document must be physically gone)", stored)
	}
	if hits := g.LexSearch([]int32{8000 + 1}, 3); len(hits) == 0 {
		t.Fatal("live doc lost by compaction")
	}
	want := g.LexSearch([]int32{8000 + 1}, 3)
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g = m.Global()
	if got := g.LexSearch([]int32{8000 + 1}, 3); fmt.Sprint(got) != fmt.Sprint(want) || g.Blocks() != 87 {
		t.Fatalf("after reopen: %v blocks %d", got, g.Blocks())
	}
	// the dead tokens are gone from every file of the directory
}
