package store

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/seglog"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Content WAL writer of store/2 (memory V2, W4.3; design 3.4, W4.0/W4.1 measurements). Wired in W4.4 (cs_engine.go): the content engine of every scope appends one record per batch and replays the tail at open.
//
// The WAL is a gpuer/storage/seglog with Align 1 (no 4 KiB padding: a chat turn is 1.4-2.2 KB), Sync on every append and 32 MiB segments. ONE record is
// ONE batch (models.WALBatch). seglog's record header (magic, length, CRC32C of the payload, CRC32C of the header) is the commit mark: Append returns
// after the fsync, so an acknowledged batch survives a crash, and a crash during the write leaves a torn record that Scan drops - there is no
// half-visible batch. A crashed process never writes into the old tail again: seglog.Open seals every existing segment and the next Append starts a
// new one, so a torn tail stays where it is and the epochs simply continue in the next segment.
//
// Protocol with the manifest (the W4.4 code follows it; wal_crash_test.go runs it under fault injection):
//
//  1. Append(batch) -> (epoch E, end position P)         acknowledged = durable
//  2. seal: write the run for epochs <= E, then lsm Edit{Epoch: E, Extra.WAL: P}          ONE manifest generation
//  3. only after step 2 returned: Truncate(P) deletes the segments before P
//
// Open: manifest -> Replay(Extra.WAL, manifest.Epoch) applies every batch after the manifest epoch; a crash between 2 and 3 only leaves segments that
// replay skips by position, a crash before 2 completes leaves the old position and replay re-applies the batches (the run was never installed).

// WALOptions configure the content WAL.
type WALOptions struct {
	// SegmentBytes is the segment size (default 32 MiB: a soft tail of 2^16 units is ~20 MiB, a sealed tail is one segment to delete).
	SegmentBytes int64
	// FloorSeg is the lowest segment number the next record may get. Segment numbers must keep growing over restarts: the manifest names a position
	// (segment, offset), and a log whose segments were all truncated would otherwise start at 0 again and write BEHIND that position (replay would skip
	// the records). OpenWAL creates an empty segment file with this number when the directory holds none at or above it.
	FloorSeg uint32
}

// WAL errors.
var (
	// ErrWALNotRecovered: Append before Replay (the WAL does not know the last epoch yet).
	ErrWALNotRecovered = errors.New("store: WAL was not replayed before the first append")
	// ErrWALGap: a batch is missing between two intact ones (damage in the middle of a segment, a deleted segment, or a manifest that does not match
	// the WAL). The memory must not open silently with a hole.
	ErrWALGap = errors.New("store: gap in the WAL epoch sequence")
	// ErrWALBadRecord: an intact (CRC-correct) record that does not decode as a batch.
	ErrWALBadRecord = errors.New("store: WAL record does not decode")
)

// WAL is the content WAL of one memory. One writer (the filler's lease, W4.4); the methods are serialised by a mutex anyway.
type WAL struct {
	mu        sync.Mutex
	dir       string
	log       *seglog.Log
	opts      WALOptions
	last      models.Epoch // last committed epoch (valid after Replay)
	recovered bool
	closed    bool
}

// OpenWAL opens (creating) the WAL in dir. Call Replay before the first Append.
func OpenWAL(dir string, o WALOptions) (*WAL, error) {
	if o.SegmentBytes <= 0 {
		o.SegmentBytes = 32 << 20
	}
	if o.FloorSeg > 0 {
		if err := ensureSegmentAtLeast(dir, o.FloorSeg); err != nil {
			return nil, err
		}
	}
	l, err := seglog.Open(dir, seglog.Options{SegmentBytes: o.SegmentBytes, Align: 1, Sync: true})
	if err != nil {
		return nil, err
	}
	return &WAL{dir: dir, log: l, opts: o}, nil
}

// Last is the last committed epoch (after Replay or Append).
func (w *WAL) Last() models.Epoch {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.last
}

// Append assigns the next epoch to b, writes it as ONE record and fsyncs. It returns the epoch and the position just behind the record (the value for
// Extra.WAL when a run containing this batch is installed). b itself is not modified. On error nothing is visible and the epoch is not consumed.
func (w *WAL) Append(b *models.WALBatch) (models.Epoch, models.WALPos, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return 0, models.WALPos{}, errors.New("store: WAL closed")
	}
	if !w.recovered {
		return 0, models.WALPos{}, ErrWALNotRecovered
	}
	c := *b
	c.Begin.Epoch = w.last + 1
	payload, err := models.EncodeWALBatch(&c)
	if err != nil {
		return 0, models.WALPos{}, err
	}
	loc, err := w.log.Append(models.WALKindBatch, payload)
	if err != nil {
		return 0, models.WALPos{}, fmt.Errorf("store: WAL append: %w", err)
	}
	w.last = c.Begin.Epoch
	if loc.Off == 0 { // a new segment file: make its directory entry durable (the manifest may name a position inside it)
		_ = lsm.OSFS{}.SyncDir(w.dir)
	}
	return w.last, models.WALPos{Seg: loc.Seg, Off: loc.Off + intconv.To[uint64](loc.Span(1))}, nil
}

// Truncate deletes the sealed segments that lie completely before pos (a segment that pos reaches the end of counts as before it; call it only after the manifest that names pos is installed). It returns the
// number of segments removed. The segment that holds unconsumed bytes at or after pos stays.
func (w *WAL) Truncate(pos models.WALPos) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	n := 0
	for _, si := range w.log.Segments() {
		if !si.Sealed || !(si.Seg < pos.Seg || (si.Seg == pos.Seg && intconv.To[int64](pos.Off) >= si.Size)) {
			continue
		}
		if err := w.log.CompactSegment(si.Seg, func(seglog.Record) bool { return false }, func(old, nw seglog.Loc) error { return nil }); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// Rotate closes the active segment so the next Append starts a new one (the tail of a sealed run can then be deleted as whole segments).
func (w *WAL) Rotate() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.log.Seal()
}

// Bytes is the size of all segments on disk.
func (w *WAL) Bytes() int64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.log.Stats().DiskBytes
}

// Close closes the log (appended batches are already durable).
func (w *WAL) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil
	}
	w.closed = true
	return w.log.Close()
}

// ensureSegmentAtLeast makes sure dir holds a segment file numbered >= floor (an empty one if none does), so the log numbers its next segment above it.
func ensureSegmentAtLeast(dir string, floor uint32) error {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return err
	}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, e := range ents {
		name := e.Name()
		if strings.HasSuffix(name, ".seg") {
			if n, err := strconv.ParseUint(strings.TrimSuffix(name, ".seg"), 10, 32); err == nil && uint32(n) >= floor {
				return nil
			}
		}
	}
	f, err := os.OpenFile(filepath.Join(dir, fmt.Sprintf("%08d.seg", floor)), os.O_CREATE|os.O_WRONLY, 0o600) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return lsm.OSFS{}.SyncDir(dir)
}
