package store

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Crash tests of the WAL + manifest protocol (memory V2, W4.3). The manifest lives on lsm.MemFS behind a lsm.FaultFS (crash model: unsynced data and
// directory entries are lost; the process dies before an arbitrary file-system operation, optionally with a torn write). The WAL is a real seglog
// directory (seglog writes through the OS; its torn-write behaviour is covered byte by byte in wal_test.go). The "run" that a seal installs is
// abstract: it is the manifest epoch, i.e. "epochs 1..M are in the runs".
//
// Invariants after every crash point:
//   - the manifest is one whole generation (epoch M, WAL position P) and M >= the last seal that returned,
//   - Replay(P, M) succeeds, applies M+1..L without a hole, and L is exactly the last acknowledged epoch: every completed batch is there,
//   - the unacknowledged in-flight batch of the torn variants is not visible, not even in part,
//   - the replayed blocks are the ones that were written (block id == epoch in this workload).

const crashLsmDir = "m"

type crashRun struct {
	acked      models.Epoch // last epoch whose Append returned
	sealed     models.Epoch // last seal whose Edit returned nil
	sealTried  models.Epoch // epoch of the seal in flight when the process died
	crashedErr error
}

// crashWorkload appends 8 batches and seals every third one. truncateFirst is the WRONG order (delete WAL segments before the manifest names the new
// position): it exists only to show that the right order matters.
func crashWorkload(fsys lsm.FS, walDir string, truncateFirst bool, r *crashRun) error {
	st, err := lsm.Open(lsm.Options{FS: fsys, Dir: crashLsmDir, Sleep: func(time.Duration) {}})
	if err != nil {
		return err
	}
	defer st.Close()
	w, err := OpenWAL(walDir, WALOptions{})
	if err != nil {
		return err
	}
	defer w.Close()
	cur := st.Current()
	x, err := models.DecodeStoreExtra(cur.Extra)
	if err != nil {
		return err
	}
	if _, err := w.Replay(x.WAL, models.Epoch(cur.Epoch), nil); err != nil {
		return err
	}
	for i := 1; i <= 8; i++ {
		ep, end, err := w.Append(walBatch(i))
		if err != nil {
			return err
		}
		r.acked = ep
		if i%3 != 0 {
			continue
		}
		w.Rotate()
		seal := func() error {
			r.sealTried = ep
			_, err := st.Edit(func(m *lsm.Manifest) error {
				m.Epoch = uint64(ep)
				return m.SetExtra(models.StoreExtra{WAL: end, TombstoneEpoch: 0, AffinityGen: 1})
			})
			if err == nil {
				r.sealed = ep
			}
			return err
		}
		if truncateFirst {
			if _, err := w.Truncate(end); err != nil {
				return err
			}
			if err := seal(); err != nil {
				return err
			}
		} else {
			if err := seal(); err != nil {
				return err
			}
			if _, err := w.Truncate(end); err != nil {
				return err
			}
		}
	}
	return nil
}

// crashRecover reopens manifest and WAL after the crash and checks the invariants; it returns an error text instead of failing so the wrong-order
// variant can count violations.
func crashRecover(mem *lsm.MemFS, walDir string, r *crashRun, torn bool) error {
	mem.Crash()
	st, err := lsm.Open(lsm.Options{FS: mem, Dir: crashLsmDir, Sleep: func(time.Duration) {}})
	if err != nil {
		return fmt.Errorf("reopen manifest: %w", err)
	}
	defer st.Close()
	cur := st.Current()
	x, err := models.DecodeStoreExtra(cur.Extra)
	if err != nil {
		return fmt.Errorf("extra: %w", err)
	}
	m := models.Epoch(cur.Epoch)
	if m < r.sealed || (m > r.sealed && m != r.sealTried) {
		return fmt.Errorf("manifest epoch %d, last returned seal %d, seal in flight %d", m, r.sealed, r.sealTried)
	}
	if m > 0 && x.WAL == (models.WALPos{}) {
		return fmt.Errorf("manifest epoch %d without a WAL position (epoch and Extra must change in ONE generation)", m)
	}
	if torn {
		// an unacknowledged batch whose write was cut in the middle
		w, err := OpenWAL(walDir, WALOptions{})
		if err != nil {
			return err
		}
		if _, err := w.Replay(x.WAL, m, nil); err != nil {
			w.Close()
			return fmt.Errorf("replay before the torn append: %w", err)
		}
		ep, end, err := w.Append(walBatch(99))
		w.Close()
		if err != nil {
			return err
		}
		if ep != r.acked+1 {
			return fmt.Errorf("in-flight batch got epoch %d after acked %d", ep, r.acked)
		}
		seg := filepath.Join(walDir, fmt.Sprintf("%08d.seg", end.Seg))
		fi, err := os.Stat(seg)
		if err != nil {
			return err
		}
		if err := os.Truncate(seg, fi.Size()-int64(end.Off)/3-1); err != nil {
			return err
		}
	}
	w, err := OpenWAL(walDir, WALOptions{})
	if err != nil {
		return err
	}
	defer w.Close()
	tl, res, err := w.ReplayTail(x.WAL, m, 0)
	if err != nil {
		return fmt.Errorf("replay from %v after epoch %d: %w", x.WAL, m, err)
	}
	last := m
	if res.Batches > 0 {
		last = res.Last
	}
	if last != r.acked {
		return fmt.Errorf("manifest %d + replay %d batches reach epoch %d, but epoch %d was acknowledged", m, res.Batches, last, r.acked)
	}
	for i, b := range tl.Blocks {
		if b.ID != models.BlockID(m)+models.BlockID(i)+1 {
			return fmt.Errorf("tail block %d has id %d, want %d", i, b.ID, int(m)+i+1)
		}
	}
	if ep, _, err := w.Append(walBatch(50)); err != nil || ep != last+1 {
		return fmt.Errorf("append after recovery: epoch %d err %v", ep, err)
	}
	return nil
}

func runCrashMatrix(t *testing.T, truncateFirst bool) (points, bad int, first error) {
	t.Helper()
	// dry run: number of file-system operations of the manifest side
	dry := lsm.NewFaultFS(lsm.NewMemFS())
	var dr crashRun
	if err := crashWorkload(dry, t.TempDir(), truncateFirst, &dr); err != nil {
		t.Fatalf("dry run: %v", err)
	}
	if dr.acked != 8 || dr.sealed != 6 {
		t.Fatalf("dry run acked %d sealed %d", dr.acked, dr.sealed)
	}
	for n := 1; n <= dry.Ops(); n++ {
		for _, torn := range []bool{false, true} {
			mem := lsm.NewMemFS()
			ffs := lsm.NewFaultFS(mem)
			ffs.CrashAt(n, torn)
			walDir := t.TempDir()
			var r crashRun
			err := crashWorkload(ffs, walDir, truncateFirst, &r)
			if !ffs.Dead() {
				t.Fatalf("crash point %d not reached (workload err %v)", n, err)
			}
			points++
			if rerr := crashRecover(mem, walDir, &r, torn); rerr != nil {
				bad++
				if first == nil {
					first = fmt.Errorf("crash before fs op %d (torn write %v, acked %d, sealed %d): %w", n, torn, r.acked, r.sealed, rerr)
				}
			}
		}
	}
	return
}

// TestWALCrashEveryManifestStage kills the process before every file-system operation of every manifest edit (and with a torn write at it), plus an
// unacknowledged cut batch in the WAL, then recovers: all completed batches are there, none is half visible.
func TestWALCrashEveryManifestStage(t *testing.T) {
	points, bad, first := runCrashMatrix(t, false)
	if bad != 0 {
		t.Fatalf("%d of %d crash points violate the invariants; first: %v", bad, points, first)
	}
	t.Logf("%d crash points (every fs operation of the manifest side x {clean, torn write}), 0 violations", points)
}

// TestWALTruncateBeforeManifestLosesBatches is the mutation check of the protocol: deleting WAL segments BEFORE the manifest names the new position
// loses acknowledged batches at some crash point, which the recovery check detects (so the check is not vacuous).
func TestWALTruncateBeforeManifestLosesBatches(t *testing.T) {
	points, bad, first := runCrashMatrix(t, true)
	if bad == 0 {
		t.Fatalf("the wrong order (truncate, then manifest) survived all %d crash points: the crash test does not detect lost batches", points)
	}
	t.Logf("wrong order: %d of %d crash points lose or corrupt data, e.g. %v", bad, points, first)
}

// TestWALInjectedErrors: a failing manifest edit (the process lives on) leaves WAL and manifest consistent; the seal can be retried.
func TestWALInjectedErrors(t *testing.T) {
	mem := lsm.NewMemFS()
	ffs := lsm.NewFaultFS(mem)
	st, err := lsm.Open(lsm.Options{FS: ffs, Dir: crashLsmDir, Sleep: func(time.Duration) {}})
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	w, _, _ := openRecovered(t, t.TempDir())
	defer w.Close()
	var end models.WALPos
	for i := 1; i <= 3; i++ {
		_, end, err = w.Append(walBatch(i))
		if err != nil {
			t.Fatal(err)
		}
	}
	boom := errors.New("disk full")
	ffs.FailAt(1, 1000, boom, "") // every following operation fails
	_, err = st.Edit(func(m *lsm.Manifest) error { m.Epoch = 3; return m.SetExtra(models.StoreExtra{WAL: end}) })
	if err == nil {
		t.Fatal("edit survived a failing file system")
	}
	if st.Current().Epoch != 0 {
		t.Fatalf("a failed edit changed the manifest: epoch %d", st.Current().Epoch)
	}
	ffs.FailAt(0, 0, nil, "")
	if _, err := w.Replay(models.WALPos{}, 0, nil); err != nil || w.Last() != 3 {
		t.Fatalf("WAL after a failed seal: last %d err %v", w.Last(), err)
	}
}
