package store

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// The crash matrix of the content engine on REAL runs (design 3.6: "Prozess an jeder Manifest-Stufe beenden -> Wiederanlauf ohne Verlust abgeschlossener
// Batches, kein halber Batch sichtbar"). Two matrices:
//
//  1. TestCrashMatrixFaultFS: the whole workload (ingest with structure, forget, explicit seal, compaction, close) runs on a FaultFS over the real file
//     system; the process "dies" before every mutating file-system operation (clean and with a torn write); the directory is reopened with the real
//     file system and checked.
//  2. TestCrashAtEveryStage: the stages of Seal / Compact (after the files, after the run was moved, after the manifest edit, ...) are killed one by one.
//
// What is checked after every crash: the directory opens; every document whose ingest returned is complete and searchable, a forgotten document stays
// forgotten; the structure covers every live block (catch-up) and is consistent; the runs on disk are exactly the manifest's; a further write and a
// clean close and reopen work.

var errBoom = errors.New("injected crash")

type engineWork struct {
	acked     []string // documents whose ingest returned nil
	forgotten map[string]bool
}

func engineCfg(fsys lsm.FS) Config {
	cfg := testCfg()
	cfg.SoftUnits = 8
	cfg.CompactRuns = 3
	cfg.FS = fsys
	return cfg
}

func engineDoc(i int) models.Document {
	return corpusDocs(int64(100+i), i, 1, 6)[0] // id doc<i>
}

// engineWorkload runs the workload; step is called after each phase (the stage test uses it to stop at a dead process). It returns the manager (nil if
// the open failed) and what was acknowledged.
func engineWorkload(dir string, cfg Config, dead func() bool) (*Manager, engineWork) {
	w := engineWork{forgotten: map[string]bool{}}
	m, err := OpenManager(dir, cfg)
	if err != nil {
		return nil, w
	}
	ms := NewMemories(m, dir, structText)
	if err := ms.OpenGlobalIndex(); err != nil {
		return m, w
	}
	stop := func() bool { return dead != nil && dead() }
	for i := 0; i < 9 && !stop(); i++ {
		d := engineDoc(i)
		if _, err := Documents(m.Global(), []models.Document{d}, weaveToy, 1); err != nil {
			return m, w
		}
		w.acked = append(w.acked, d.ID)
		pm := ms.Global()
		if i%2 == 1 && !stop() {
			pm.Snapshot(SnapOpts{Settle: true}).Close()
		}
		if i == 4 && !stop() {
			if _, err := m.Global().ForgetSource("doc1"); err == nil {
				w.forgotten["doc1"] = true
			}
		}
		if i == 6 && !stop() {
			_ = m.Global().Flush()
			_, _ = m.Global().Compact()
		}
	}
	if !stop() {
		_ = m.Close()
	}
	return m, w
}

func verifyEngineCrash(t *testing.T, dir string, w engineWork, what string) {
	t.Helper()
	m, err := OpenManager(dir, engineCfg(nil))
	if err != nil {
		t.Fatalf("%s: reopen: %v", what, err)
	}
	sc := m.Global()
	for _, id := range w.acked {
		ids, _ := sc.sourceIDs(id, -1)
		if w.forgotten[id] {
			if len(ids) != 0 {
				t.Fatalf("%s: forgotten %s has %d live blocks", what, id, len(ids))
			}
			continue
		}
		if len(ids) != 6 {
			t.Fatalf("%s: acknowledged %s has %d of 6 blocks", what, id, len(ids))
		}
		b, err := sc.ReadBlock(sc.cs.ref(ids[0]))
		if err != nil || len(b.Tokens) != 32 {
			t.Fatalf("%s: block of %s unreadable: %v", what, id, err)
		}
		if hits := sc.LexSearch(b.Tokens[1:3], 5); !hasRef(hits, sc.cs.ref(ids[0])) {
			t.Fatalf("%s: block of %s not searchable", what, id)
		}
	}
	ms := NewMemories(m, dir, structText)
	if err := ms.OpenGlobalIndex(); err != nil {
		t.Fatalf("%s: structure: %v", what, err)
	}
	x := ms.Global().idx
	for _, r := range sc.allRefs() {
		if !x.bi.M.hasBlock(uint64(r)) {
			t.Fatalf("%s: live block %v missing in the structure after the catch-up", what, r)
		}
	}
	mm := x.bi.M
	i := 0
	mm.EachUnit(func(u *models.Unit) bool {
		if int(u.ID) != i || u.Start >= 0 && (u.End > mm.Tokens() || u.Start >= u.End || len(u.Words) != u.End-u.Start) {
			t.Fatalf("%s: unit %d inconsistent: %+v", what, i, u)
		}
		i++
		return true
	})
	if i != mm.NumUnits() {
		t.Fatalf("%s: %d units visited, the structure has %d", what, i, mm.NumUnits())
	}
	if sc.cs.nLive != sc.Blocks() {
		t.Fatalf("%s: counters", what)
	}
	// the runs on disk are exactly the manifest's, nothing is left in tmp/
	man := sc.cs.ls.Current()
	want := map[string]bool{}
	for _, r := range man.Runs {
		want[fmt.Sprintf("%08d", r.ID)] = true
	}
	ents, _ := os.ReadDir(filepath.Join(sc.dir, "runs"))
	for _, e := range ents {
		if !want[e.Name()] {
			t.Fatalf("%s: orphan run %s after open", what, e.Name())
		}
	}
	if tmp, _ := os.ReadDir(filepath.Join(sc.dir, "tmp")); len(tmp) != 0 {
		t.Fatalf("%s: tmp/ not cleaned", what)
	}
	// the recovered store is writable: one more document, a clean close, a reopen
	before := sc.Blocks()
	d := engineDoc(50)
	if _, err := Documents(sc, []models.Document{d}, weaveToy, 1); err != nil {
		t.Fatalf("%s: write after recovery: %v", what, err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("%s: close after recovery: %v", what, err)
	}
	m2, err := OpenManager(dir, engineCfg(nil))
	if err != nil {
		t.Fatalf("%s: second reopen: %v", what, err)
	}
	defer m2.Close()
	if m2.Global().Blocks() != before+6 {
		t.Fatalf("%s: %d blocks after the second reopen, want %d", what, m2.Global().Blocks(), before+6)
	}
}

func TestCrashMatrixFaultFS(t *testing.T) {
	// dry run: how many mutating file-system operations does the workload have?
	dry := lsm.NewFaultFS(lsm.OSFS{})
	dm, _ := engineWorkload(t.TempDir(), engineCfg(dry), nil)
	_ = dm
	ops := dry.Ops()
	if ops < 100 {
		t.Fatalf("workload too small for a matrix: %d operations", ops)
	}
	// every 6th crash point (about 30 s; every point was run once: 734 points, 165 s, 0 failures on 2026-10-27)
	step := 6
	if testing.Short() {
		step = 17
	}
	points, failures := 0, 0
	for _, torn := range []bool{false, true} {
		for n := 1; n <= ops+1; n += step {
			dir := t.TempDir()
			ff := lsm.NewFaultFS(lsm.OSFS{})
			ff.CrashAt(n, torn)
			m, w := engineWorkload(dir, engineCfg(ff), nil)
			if m != nil {
				crash(m)
			}
			points++
			func() {
				defer func() {
					if t.Failed() {
						failures++
						t.Logf("crash at op %d (torn=%v) failed: ops so far %v", n, torn, ff.Log)
					}
				}()
				verifyEngineCrash(t, dir, w, fmt.Sprintf("crash before op %d torn=%v", n, torn))
			}()
			if t.Failed() {
				t.FailNow()
			}
		}
	}
	t.Logf("crash matrix: %d crash points over %d file-system operations (clean and torn), %d failures", points, ops, failures)
}

func TestCrashAtEveryStage(t *testing.T) {
	stages := []string{"seal:begin", "seal:files", "seal:run", "seal:edit", "seal:done", "compact:blocks", "compact:files", "compact:run", "compact:done"}
	for _, stage := range stages {
		stage := stage
		t.Run(stage, func(t *testing.T) {
			dir := t.TempDir()
			dead, fired := false, 0
			cfg := engineCfg(nil)
			// the hook sits on the global scope; the first time the stage is reached the process "dies": nothing runs any more, the manager is dropped
			mm, w := engineWorkloadHooked(dir, cfg, func(s string) error {
				if dead {
					return errBoom
				}
				if s == stage {
					dead = true
					fired++
					return errBoom
				}
				return nil
			}, func() bool { return dead })
			if fired == 0 {
				t.Fatalf("stage %s was never reached by the workload", stage)
			}
			if mm != nil {
				crash(mm)
			}
			verifyEngineCrash(t, dir, w, "crash at stage "+stage)
		})
	}
}

// engineWorkloadHooked is engineWorkload with a stage hook on the global scope.
func engineWorkloadHooked(dir string, cfg Config, hook func(string) error, dead func() bool) (*Manager, engineWork) {
	w := engineWork{forgotten: map[string]bool{}}
	m, err := OpenManager(dir, cfg)
	if err != nil {
		return nil, w
	}
	m.Global().cs.hook = hook
	ms := NewMemories(m, dir, structText)
	if err := ms.OpenGlobalIndex(); err != nil {
		return m, w
	}
	for i := 0; i < 12 && !dead(); i++ {
		d := engineDoc(i)
		if _, err := Documents(m.Global(), []models.Document{d}, weaveToy, 1); err != nil {
			return m, w
		}
		w.acked = append(w.acked, d.ID)
		if i%2 == 1 && !dead() {
			ms.Global().Snapshot(SnapOpts{Settle: true}).Close()
		}
		if i == 4 && !dead() {
			if _, err := m.Global().ForgetSource("doc1"); err == nil {
				w.forgotten["doc1"] = true
			}
		}
	}
	return m, w
}
