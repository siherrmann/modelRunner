package store

import (
	"errors"
	"strings"
	"sync/atomic"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// memory_access.go (W2.6): the three ways to touch the memory of ONE principal (plans/memory-v2-store-design.md 3.1, 3.3):
//
//	Writer       exclusive; feeds blocks to the structure index and marks the end of a turn (the filler's side). One lease per Memory.
//	Snapshot     a consistent read view for callers and workers. Settle (closing the open unit of the emergent memory, the "lazy flush") is
//	             done HERE and nowhere else: Memory.Snapshot(SnapOpts{Settle: true}) does what the six read methods of the former
//	             BlockIndex did one by one. Reading never writes any more.
//	Maintenance  short single-writer edits of the worker (Learn, AddSummary, RunSummaries, the success-gated feedback, Revert).
//
// Naming (W3.5): the per-principal type is Memory, as the design says; the emergent type that used to hold the name is the Structure (structure.go). Deviation
// from the design signature: Snapshot() returns no error (it pins the runs of the content store, which cannot fail for a store that is open).
//
// Isolation of the structure is by lock per call, not by version: a Snapshot sees the live index (the content it reads is pinned and epoch-filtered). That is why
// the contract of design R4 holds: take the snapshot per read phase and CLOSE it before any Maintenance write of the same memory; the check below counts
// violations.

// ErrWriterBusy is returned by Memory.Writer while another Writer of the same memory is open.
var ErrWriterBusy = errors.New("store: the memory already has an open Writer")

// StaleSnapshotReads counts reads on a Snapshot that was closed or whose memory was changed by Maintenance after it was taken (design R4): the tests
// of the store and the brain require it to stay zero.
var StaleSnapshotReads atomic.Int64

// SnapOpts selects how a Snapshot is taken.
type SnapOpts struct {
	// Settle closes the open unit of the structure index first, so everything fed so far can be retrieved. Callers and monitors set it;
	// scans that only need closed units (and the replay of stored side files) do not.
	Settle bool
}

// HasIndex reports whether the principal has a structure index (false = structure off).
func (pm *Memory) HasIndex() bool { return pm != nil && pm.idx != nil }

// ---- Writer ----

// Writer is the exclusive write handle of a Memory. It must be closed.
type Writer struct {
	pm *Memory
}

// Writer opens the exclusive Writer; a second call while one is open returns ErrWriterBusy.
func (pm *Memory) Writer() (*Writer, error) {
	if !pm.wlease.TryLock() {
		return nil, ErrWriterBusy
	}
	return &Writer{pm: pm}, nil
}

// AcquireWriter is Writer for the in-process producers (ingest hook, turn sealing, share): it waits for the lease instead of failing, so
// producers that used to be serialised by the index mutex stay serialised.
func (pm *Memory) AcquireWriter() *Writer {
	pm.wlease.Lock()
	return &Writer{pm: pm}
}

// Close releases the lease (idempotent).
func (w *Writer) Close() {
	if w != nil && w.pm != nil {
		w.pm.wlease.Unlock()
		w.pm = nil
	}
}

// Begin starts a batch attributed to the member (the writer id of the Context).
func (w *Writer) Begin(member uint32) *Batch { return &Batch{w: w, member: member} }

// Batch is a group of writes of one Writer: blocks, then (optionally) the mark that ends the turn.
type Batch struct {
	w      *Writer
	member uint32
	mark   bool
	pos    uint64
	done   bool
}

// Block feeds the text of one stored block (in stream order) to the structure index; a ref that is already present is ignored. It is a
// no-op for a principal without index.
func (b *Batch) Block(ref models.Ref, text string) {
	if b.done || b.w == nil || b.w.pm == nil {
		return
	}
	x := b.w.pm.idx
	if x == nil {
		return
	}
	x.lockW()
	x.bi.add(uint64(ref), text)
	x.unlockW()
}

// Mark records that the batch ends a turn at stream position pos (tokens). The mark is written to the provenance log by Commit, AFTER the
// blocks of the turn (a rollback to its epoch keeps the turn and its blocks).
func (b *Batch) Mark(pos uint64) { b.mark, b.pos = true, pos }

// Commit ends the batch: the structure delta of the blocks fed so far is committed to the WAL (one batch), then the mark (if any) is committed as the
// turn boundary. It returns the write epoch of the mark (0 if the batch has none or the principal has no Scope). Blocks fed before a failed Commit stay in
// the live structure; the next successful persist (or the catch-up at the next open) writes them.
func (b *Batch) Commit() (uint64, error) {
	if b.done {
		return 0, nil
	}
	b.done = true
	var err error
	if b.w != nil && b.w.pm != nil {
		if x := b.w.pm.idx; x != nil {
			x.lockW()
			err = x.persistLocked()
			x.unlockW()
		}
		if err == nil && b.mark && b.w.pm.Scope != nil {
			return b.w.pm.Scope.Mark(b.member, b.pos), nil
		}
	}
	return 0, err
}

// Abort drops the pending mark (blocks fed before stay: see Commit).
func (b *Batch) Abort() { b.done = true }

// ---- Snapshot ----

// Snapshot is a read view of one principal: the structure index (queries, units, summaries, orientation) and the lexical reads of its Scope.
type Snapshot struct {
	pm     *Memory
	x      *index
	sc     *Scope
	v      *csView // the pinned content: runs (lease), resident tables and the tail filtered by epoch
	epoch  uint64
	maint  uint64
	closed bool
}

// Snapshot takes a read view. With o.Settle the open unit of the structure index is closed first (the only place that happens).
func (pm *Memory) Snapshot(o SnapOpts) *Snapshot {
	s := &Snapshot{pm: pm, x: pm.idx, sc: pm.Scope}
	if s.sc != nil {
		if v, err := s.sc.cs.acquire(); err == nil {
			s.v = v
			s.epoch = uint64(v.epoch)
		} else {
			s.epoch = s.sc.Epoch()
		}
	}
	if s.x != nil {
		if o.Settle {
			s.x.lockW()
			s.x.bi.settle()
			_ = s.x.persistLocked()
			s.x.unlockW()
		}
		s.maint = s.x.maint.Load() // a snapshot without Settle does not take the index lock: the lexical reads of the Scope never did
	}
	return s
}

// Epoch is the write epoch of the Scope when the snapshot was taken (0 without Scope).
func (s *Snapshot) Epoch() uint64 { return s.epoch }

// Close ends the snapshot and unpins its runs. Take the next one per read phase.
func (s *Snapshot) Close() {
	s.closed = true
	if s.v != nil {
		s.v.release()
	}
}

// Err is nil while the lease of the pinned runs is valid; check it after a long read (ErrLeaseExpired: discard what was read).
func (s *Snapshot) Err() error {
	if s.v == nil {
		return nil
	}
	return s.v.leaseErr()
}

// lock locks the index for one read and runs the epoch comparison (design R4). It returns nil for a principal without index.
func (s *Snapshot) lock() *blockIndex {
	if s.x == nil {
		return nil
	}
	s.x.mu.Lock()
	if s.closed || s.x.maint.Load() != s.maint {
		StaleSnapshotReads.Add(1)
	}
	return s.x.bi
}

func (s *Snapshot) unlock() { s.x.mu.Unlock() }

// Len is the number of blocks in the structure index.
func (s *Snapshot) Len() int {
	b := s.lock()
	if b == nil {
		return 0
	}
	defer s.unlock()
	return b.length()
}

// Query returns up to k blocks for the question text, best first (nil for an empty index).
func (s *Snapshot) Query(q string, k int) []models.BlockHit {
	b := s.lock()
	if b == nil {
		return nil
	}
	defer s.unlock()
	if b.length() == 0 {
		return nil
	}
	if s.v != nil { // tombstone filter: blocks the snapshot does not see (killed at or before its epoch, created after it) never come back as hits
		prev := b.alive
		b.alive = func(key uint64) bool { return s.Live(models.Ref(key)) }
		defer func() { b.alive = prev }()
	}
	return b.query(q, k)
}

// QueryRefs is Query reduced to the block refs.
func (s *Snapshot) QueryRefs(q string, k int) []models.Ref {
	hits := s.Query(q, k)
	if hits == nil {
		return nil
	}
	out := make([]models.Ref, len(hits))
	for i, h := range hits {
		out[i] = models.Ref(h.Key)
	}
	return out
}

// Units returns the unit ids of the blocks of the given keys.
func (s *Snapshot) Units(keys []uint64) []int32 {
	b := s.lock()
	if b == nil {
		return nil
	}
	defer s.unlock()
	return b.units(keys)
}

// Grounded reports whether the answer uses a rare word of the block.
func (s *Snapshot) Grounded(key uint64, answer string) bool {
	b := s.lock()
	if b == nil {
		return false
	}
	defer s.unlock()
	return b.grounded(key, answer)
}

// Summaries returns the summary units the question activates (nil for an empty index).
func (s *Snapshot) Summaries(q string, k int) []models.SummaryRec {
	b := s.lock()
	if b == nil {
		return nil
	}
	defer s.unlock()
	if b.length() == 0 {
		return nil
	}
	return b.summaries(q, k)
}

// Orientation returns the compact mental map for the hot context: the largest directories of the sources (exact counters, only once the scope has more
// than one source) and the topics of the structure (communities, summary or most central unit); nil for an empty index. The word budget covers all lines.
func (s *Snapshot) Orientation(words, per int) []models.MapEntry {
	b := s.lock()
	if b == nil {
		return nil
	}
	defer s.unlock()
	if b.length() == 0 {
		return nil
	}
	var out []models.MapEntry
	if s.v != nil {
		out = provLines(s.v.sourceStats(), words)
	}
	used := 0
	for _, e := range out {
		used += len(strings.Fields(e.Text))
	}
	return append(out, b.orientation(words-used, per)...)
}

// PendingSummaries is the number of groups waiting for a summary.
func (s *Snapshot) PendingSummaries() int {
	b := s.lock()
	if b == nil {
		return 0
	}
	defer s.unlock()
	return b.pendingSummaries()
}

// EachUnit calls f for every unit of the emergent memory (summary units have Start < 0) until f returns false. Inspection only: f must not
// keep or change the unit.
func (s *Snapshot) EachUnit(f func(u *models.Unit) bool) {
	b := s.lock()
	if b == nil {
		return
	}
	defer s.unlock()
	b.M.EachUnit(f)
}

// ---- the lexical reads of the Scope ----

// LexSearch is the BM25 search over the principal's store.
func (s *Snapshot) LexSearch(q []int32, k int) []models.LexHit {
	if s.v == nil {
		return nil
	}
	return s.v.lexSearch(q, k, 0.3)
}

// LexCoverage is the share of the question the best lexical hit covers.
func (s *Snapshot) LexCoverage(q []int32, best float64) float64 {
	if s.v == nil {
		return 0
	}
	return s.v.lexCoverage(q, best)
}

// DocFreq is the number of blocks containing the token and the number of blocks.
func (s *Snapshot) DocFreq(t int32) (df, n int) {
	if s.v == nil {
		return 0, 0
	}
	return s.v.docFreq(t)
}

// Blocks is the number of stored blocks.
func (s *Snapshot) Blocks() int64 {
	if s.v == nil {
		return 0
	}
	return s.v.nLive
}

// ReadBlock loads a block visible in the snapshot.
func (s *Snapshot) ReadBlock(ref models.Ref) (*models.Block, error) {
	if s.v == nil || ref.Scope() != s.sc.num {
		return nil, models.ErrDenied
	}
	toks, err := s.v.tokensOf(ref.Block(), nil)
	if err != nil {
		return nil, err
	}
	return &models.Block{Tokens: toks}, nil
}

// Live reports whether the block is visible in the snapshot (created at or before its epoch, not tombstoned at or before it).
func (s *Snapshot) Live(ref models.Ref) bool {
	if s.v == nil || ref.Scope() != s.sc.num {
		return false
	}
	_, ok := s.v.lookup(ref.Block())
	return ok
}

// Provenance visits the write history visible in the snapshot.
func (s *Snapshot) Provenance(f func(models.ProvRec) bool) error {
	if s.v == nil {
		return nil
	}
	return s.v.provScan(f)
}

// EachLexBlock visits every stored block with its tokens, in store order.
func (s *Snapshot) EachLexBlock(f func(ref models.Ref, toks []int32)) error {
	if s.v == nil {
		return nil
	}
	return s.v.eachBlock(func(id models.BlockID, toks []int32) error { f(s.sc.cs.ref(id), toks); return nil })
}

// ---- Maintenance ----

// Maintenance is the worker's handle: short edits under the memory's lock, no Writer lease.
type Maintenance struct {
	pm *Memory // nil for the registry-level handle (Memories.Maintenance)
	ms *Memories
}

// Maintenance returns the maintenance handle of the principal.
func (pm *Memory) Maintenance() *Maintenance { return &Maintenance{pm: pm, ms: pm.ms} }

// Maintenance returns the registry-level handle (Revert of principals that may not be loaded).
func (ms *Memories) Maintenance() *Maintenance { return &Maintenance{ms: ms} }

// AddSummary registers a stored summary unit. The caller has settled the index when it took its last Snapshot (the replay of the summaries
// file does, see loadSummaries).
func (mt *Maintenance) AddSummary(r models.SummaryRec) {
	if mt.pm == nil || mt.pm.idx == nil {
		return
	}
	x := mt.pm.idx
	x.lockW()
	x.bi.addSummary(r)
	x.maint.Add(1)
	_ = x.persistLocked()
	x.unlockW()
}

// RunSummaries writes up to max new summaries with s (the summariser runs under the index lock, as before). The caller has settled the
// index when it took its last Snapshot (Memory.RunSummaries does).
func (mt *Maintenance) RunSummaries(s Summarizer, max int) ([]models.SummaryRec, error) {
	if mt.pm == nil || mt.pm.idx == nil {
		return nil, nil
	}
	x := mt.pm.idx
	x.lockW()
	defer x.unlockW()
	x.maint.Add(1)
	recs, err := x.bi.runSummaries(s, max)
	if perr := x.persistLocked(); err == nil {
		err = perr
	}
	return recs, err
}

// Revert runs the "derived" stage of a principal rollback (memory_revert.go): the files derived from the removed units are rewritten. onDone
// (optional) is called with the principal id at the end.
func (mt *Maintenance) Revert(p *models.RollbackPlan, onDone func(pid string)) error {
	if mt.ms == nil {
		return errors.New("store: Maintenance.Revert needs a memory that belongs to a Memories set")
	}
	var refeed map[*Scope][]models.Ref
	err := mt.ms.mgr.revertDerived(mt.ms.root, p, func() error {
		var e error
		refeed, e = mt.ms.mgr.purgeStructuresAfterRevert(p)
		return e
	}, onDone)
	if err != nil {
		return err
	}
	if err := mt.ms.refeed(refeed); err != nil {
		return err
	}
	mt.ms.loadedMemory(p.PID).applyLearnReset() // what was learned from the removed outcome records goes (learn.go)
	return nil
}

// Compact merges the runs of the principal's store into one (k-way, with the head merge of the unit pages) and drops the blocks tombstones killed: after
// it the removed tokens are on no disk page. It is a no-op for a store with a single clean run.
func (mt *Maintenance) Compact() (models.CompactStats, error) {
	if mt.pm == nil || mt.pm.Scope == nil {
		return models.CompactStats{}, nil
	}
	return mt.pm.Scope.Compact()
}

// GC deletes the obsolete runs no snapshot pins any more (expired leases are dropped first) and returns how many it removed.
func (mt *Maintenance) GC() int {
	if mt.pm == nil || mt.pm.Scope == nil {
		return 0
	}
	return mt.pm.Scope.GC()
}

// Seal writes everything committed so far (and the pending structure delta) into an immutable run: the next open replays nothing. Commits are durable
// without it; it bounds the WAL and the replay time.
func (w *Writer) Seal() error {
	if w == nil || w.pm == nil || w.pm.Scope == nil {
		return nil
	}
	return w.pm.Scope.Flush()
}

// ReadView is the Snapshot of one read phase: the open unit of the structure index is settled when it is taken (and only then). The caller closes it
// before it writes through Maintenance (design R4).
func (pm *Memory) ReadView() *Snapshot { return pm.Snapshot(SnapOpts{Settle: true}) }

// LexView is the Snapshot for the lexical reads of the principal's store (LexSearch, LexCoverage, DocFreq, Blocks, EachLexBlock). It does not settle the
// structure index: these reads never touched it. The multi-scope reads of the ACL door (Context.LexSearch, ReadBlock) stay with the Context.
func (pm *Memory) LexView() *Snapshot { return pm.Snapshot(SnapOpts{}) }

// SeqDocFreq is the number of blocks (counted up to limit) in which the token sequence occurs contiguously: whether the store holds a WORD, not just its
// pieces (W14: the caller's check that a question's rare words are known to the store).
func (s *Snapshot) SeqDocFreq(seq []int32, limit int) int {
	if s.v == nil {
		return 0
	}
	return s.v.seqDocFreq(seq, limit)
}
