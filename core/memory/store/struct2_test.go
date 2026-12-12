package store

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// structCfg seals the structure often: a seal after ~20 units, a merge after 3 runs.
func structCfg() Config {
	cfg := testCfg()
	cfg.SoftUnits = 20
	cfg.CompactRuns = 3
	return cfg
}

// TestStructureManyRunsCompactReopen: the structure goes through several seals and merges (units, edges, hierarchy and words in several runs); the
// reopened structure is bit-identical, the page heads add up to the unit count, and the number of runs stays bounded.
func TestStructureManyRunsCompactReopen(t *testing.T) {
	cfg := structCfg()
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	for d := 0; d < 12; d++ {
		e.ingest(t, corpusDocs(int64(d), d, 1, 8))
	}
	e.queries(t)
	sc := e.m.Global()
	if sc.cs.seals.Load() < 3 {
		t.Fatalf("expected several seals: %d", sc.cs.seals.Load())
	}
	sig := structSig(e.pm.idx)
	nUnits := e.pm.idx.bi.M.NumUnits()
	if err := e.m.Close(); err != nil {
		t.Fatal(err)
	}
	e2 := openStructEnv(t, dir, cfg)
	if got := structSig(e2.pm.idx); got != sig {
		t.Fatal("structure differs after reopen from several runs")
	}
	if st := e2.m.Global().Stats(); st.TailBatches != 0 {
		t.Fatalf("nothing to replay after a clean close: %+v", st)
	}
	h, _, err := e2.m.Global().StructureHead()
	if err != nil {
		t.Fatal(err)
	}
	if int(h.Units()) != nUnits {
		t.Fatalf("the page heads count %d units, the structure has %d", h.Units(), nUnits)
	}
	if _, err := e2.m.Global().Compact(); err != nil {
		t.Fatal(err)
	}
	if st := e2.m.Global().Stats(); st.Runs != 1 {
		t.Fatalf("one run after Compact: %+v", st)
	}
	if err := e2.m.Close(); err != nil {
		t.Fatal(err)
	}
	e3 := openStructEnv(t, dir, cfg)
	defer e3.m.Close()
	if structSig(e3.pm.idx) != sig {
		t.Fatal("structure differs after Compact + reopen")
	}
	h, _, _ = e3.m.Global().StructureHead()
	if int(h.Units()) != nUnits {
		t.Fatalf("merged heads count %d units, want %d", h.Units(), nUnits)
	}
}

// TestStructureDirtyCrash: a crash while words are fed but not settled (open unit) keeps the word stream and the segmenter exactly; the boundaries after
// the settle equal those of a run that never crashed.
func TestStructureDirtyCrash(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	e.ingest(t, corpusDocs(3, 0, 5, 6)) // fed, never settled
	if !e.pm.idx.bi.dirty {
		t.Fatal("the test needs an unsettled structure")
	}
	sig := structSig(e.pm.idx)
	crash(e.m)
	e2 := openStructEnv(t, dir, cfg)
	if structSig(e2.pm.idx) != sig {
		t.Fatal("unsettled structure differs after the crash")
	}
	ref := openStructEnv(t, t.TempDir(), cfg)
	ref.ingest(t, corpusDocs(3, 0, 5, 6))
	e2.queries(t) // settles
	ref.queries(t)
	if fmt.Sprint(boundaries(e2.pm.idx)) != fmt.Sprint(boundaries(ref.pm.idx)) {
		t.Fatal("unit boundaries after crash + settle differ from the run that never crashed")
	}
	_ = ref.m.Close()
	_ = e2.m.Close()
}

// TestStructureSummariesAndLearnPersist: summary units and the edges the feedback learned are part of the persisted structure.
func TestStructureSummariesAndLearnPersist(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	e.ingest(t, corpusDocs(5, 0, 14, 8))
	e.queries(t)
	recs, err := e.pm.RunSummaries(&fakeSum{}, 4, nil)
	if err != nil || len(recs) == 0 {
		t.Fatalf("summaries: %d %v", len(recs), err)
	}
	snap := e.pm.Snapshot(SnapOpts{Settle: true})
	if len(snap.Summaries("w105 w110", 3)) == 0 {
		t.Log("no summary activated by the probe query (fine)")
	}
	snap.Close()
	var keys []uint64
	for _, r := range e.m.Global().allRefs()[:3] {
		keys = append(keys, uint64(r))
	}
	if _, err := e.pm.Maintenance().ApplyCoRetrieval([]models.CoRetrieval{co(7, true, keys...)}, LearnOpts{}); err != nil {
		t.Fatal(err)
	}
	pending := e.pm.Snapshot(SnapOpts{}).PendingSummaries()
	sig := structSig(e.pm.idx)
	crash(e.m)
	e2 := openStructEnv(t, dir, cfg)
	if structSig(e2.pm.idx) != sig {
		t.Fatal("summaries / learned edges lost in the WAL replay")
	}
	if e2.pm.Snapshot(SnapOpts{}).PendingSummaries() != pending {
		t.Fatal("pending summaries differ")
	}
	nSum := len(e2.pm.idx.bi.M.sumUnits)
	if nSum != len(recs) {
		t.Fatalf("%d summary units after the replay, %d written", nSum, len(recs))
	}
	if err := e2.m.Close(); err != nil {
		t.Fatal(err)
	}
	e3 := openStructEnv(t, dir, cfg)
	defer e3.m.Close()
	if structSig(e3.pm.idx) != sig {
		t.Fatal("summaries / learned edges lost across a seal")
	}
}

// fileContains reports whether any file below dir contains needle.
func fileContains(t *testing.T, dir, needle string) string {
	t.Helper()
	var hit string
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || hit != "" {
			return nil
		}
		if b, err := os.ReadFile(p); err == nil && bytes.Contains(b, []byte(needle)) {
			hit = p
		}
		return nil
	})
	return hit
}

// TestRevertDropsStructureAndText: a contributor rollback in a group tombstones the blocks, purges the structure built over them and compacts: the removed
// text (its words) is on no file any more; the live content is found through the purged structure (nothing is rebuilt).
func TestRevertDropsStructureAndText(t *testing.T) {
	for _, seal := range []bool{true, false} {
		t.Run(fmt.Sprintf("sealed=%v", seal), func(t *testing.T) { revertDropsStructure(t, seal) })
	}
}

// revertDropsStructure runs the rollback with the structure sealed in a run first, or with the units still in the unsealed tail.
func revertDropsStructure(t *testing.T, seal bool) {
	cfg := testCfg()
	dir := t.TempDir()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ms := NewMemories(m, dir, structText)
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	if err := m.CreatePrincipal(root, "team", "boss"); err != nil {
		t.Fatal(err)
	}
	for _, u := range []string{"alice", "mallory"} {
		if err := m.CreateMember(root, "team", u, models.MemberWriter, true); err != nil {
			t.Fatal(err)
		}
	}
	m.SetRollbackStages(models.RollbackStage{Name: "derived", Run: func(p *models.RollbackPlan) error { return ms.Maintenance().Revert(p, nil) }})
	ca, _ := m.Context(models.Principal{User: "alice", Acting: []string{"team"}})
	cm, _ := m.Context(models.Principal{User: "mallory", Acting: []string{"team"}})
	if _, err := ms.Group(ca, "group:team"); err != nil {
		t.Fatal(err)
	}
	mkDoc := func(id string, base int32) models.Document {
		var toks []int32
		for i := 0; i < 8*32; i++ {
			toks = append(toks, base+int32(i%53))
		}
		docTokens[id] = toks
		return models.Document{ID: id, Version: 1}
	}
	if _, err := Into(ca, "group:team", []models.Document{mkDoc("good", 300)}, weaveToy, 1); err != nil {
		t.Fatal(err)
	}
	if _, err := Into(cm, "group:team", []models.Document{mkDoc("evil", 70000)}, weaveToy, 1); err != nil {
		t.Fatal(err)
	}
	g, _ := ms.Group(ca, "group:team")
	snap := g.Snapshot(SnapOpts{Settle: true})
	if len(snap.Query("w70001 w70002 w70003", 4)) == 0 {
		t.Fatal("mallory's text must be retrievable before the rollback")
	}
	snap.Close()
	sc := g.Scope
	if seal {
		if err := sc.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	if fileContains(t, sc.dir, "w70001") == "" {
		t.Fatal("test premise: the vocabulary of the structure holds mallory's words on disk")
	}
	plan, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory", Reason: "hacked"})
	if err != nil || plan.Blocks != 8 {
		t.Fatalf("rollback: %+v %v", plan, err)
	}
	if hit := fileContains(t, sc.dir, "w70001"); hit != "" {
		t.Fatalf("the removed words are still on disk: %s", hit)
	}
	// the rebuilt structure finds the live content and nothing of the removed one
	ms.DropGroup("group:team")            // what the brain does in the onDone hook
	g2, err := ms.Group(ca, "group:team") // the purged structure is attached again (nothing is rebuilt)
	if err != nil {
		t.Fatal(err)
	}
	snap = g2.Snapshot(SnapOpts{Settle: true})
	defer snap.Close()
	removed := map[uint64]bool{}
	for _, r := range plan.Refs {
		removed[r] = true
	}
	for _, h := range snap.Query("w70001 w70002 w70003", 8) {
		if removed[h.Key] {
			t.Fatal("a removed block is still retrievable")
		}
	}
	if len(snap.Query("w301 w302 w303", 4)) == 0 {
		t.Fatal("live content lost")
	}
}
