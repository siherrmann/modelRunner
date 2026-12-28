package store

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Scope is one store (the global one or one principal's): a store/2 memory directory (cs_engine.go) behind the API the layers above know. The
// directory holds immutable runs, a manifest, the content WAL and (struct.go) the persisted structure index; nothing in it is rebuilt at open.
type Scope struct {
	cs    *contentStore
	pid   string       // principal id of the scope ("" = global)
	rb    sync.RWMutex // writers hold it shared, a rollback exclusively (rollback.go)
	m     *Manager
	cfg   *Config
	kind  models.Kind
	num   uint64
	dir   string
	owner string // directory-safe owner tag

	closed atomic.Bool
	last   atomic.Int64 // unix nano of last use (manager LRU)

	imu       sync.Mutex // guards idx
	idx       *index     // the structure index (structIndex)
	idxLoaded bool
	smu       sync.Mutex
	streamPos int64 // running token position of the user stream
	streamOK  bool

	// IngestHook, when set, is called by filler.Documents after a document is stored, with the refs of its blocks in order.
	IngestHook func(doc models.Document, refs []models.Ref, blocks []*models.Block)
}

func openScope(m *Manager, kind models.Kind, num uint64, dir, owner string) (*Scope, error) {
	sc := &Scope{m: m, cfg: m.cfg, kind: kind, num: num, dir: dir, owner: owner}
	cs, err := openContent(dir, csOptions{
		FS: m.cfg.FS, Format: m.format(), Kind: kind, Num: num, SoftUnits: m.cfg.SoftUnits, HardUnits: m.cfg.HardUnits, SoftBytes: m.cfg.SoftBytes,
		CompactRuns: m.cfg.CompactRuns, LeaseTimeout: m.cfg.Lease,
	})
	if err != nil {
		return nil, err
	}
	sc.cs = cs
	return sc, nil
}

// Kind returns the scope kind.
func (sc *Scope) Kind() models.Kind { return sc.kind }

// Epoch is the commit counter of the scope: it increases with every committed batch.
func (sc *Scope) Epoch() uint64 { return uint64(sc.cs.epoch()) }

// WriteEpoch is the epoch of the newest committed batch (0 = nothing written yet). (Format 1 counted provenance records; store/2 counts commits.)
func (sc *Scope) WriteEpoch() uint64 { return sc.Epoch() }

// Blocks is the number of live blocks; Tokens the live token count.
func (sc *Scope) Blocks() int64 {
	sc.cs.mu.RLock()
	defer sc.cs.mu.RUnlock()
	return sc.cs.nLive
}

// Tokens is the live token count.
func (sc *Scope) Tokens() int64 {
	sc.cs.mu.RLock()
	defer sc.cs.mu.RUnlock()
	return sc.cs.tokens
}

// StreamPos is the running token position of the user stream.
func (sc *Scope) StreamPos() int64 {
	sc.smu.Lock()
	defer sc.smu.Unlock()
	return sc.streamPosLocked()
}

// streamPosLocked derives the position from the stream blocks on first use: the end of the newest live stream block.
func (sc *Scope) streamPosLocked() int64 {
	if !sc.streamOK {
		sc.streamOK = true
		sid := sourceID(streamSource)
		v, err := sc.cs.acquire()
		if err == nil {
			defer v.release()
			for _, id := range v.sourceBlocks(streamSource, -1) {
				if bi, ok := v.lookup(id); ok && bi.src == sid {
					sc.streamPos = max(sc.streamPos, intconv.Wrap[int64](bi.pos0)+int64(bi.n))
				}
			}
		}
	}
	return sc.streamPos
}

func (sc *Scope) checkQuota(addBlocks int64) error {
	q := sc.cfg.Quota
	if sc.kind == models.Global {
		return nil
	}
	if q.MaxBlocks > 0 && sc.Blocks()+addBlocks > q.MaxBlocks {
		return models.ErrQuota
	}
	if q.MaxBytes > 0 && sc.DiskBytes() > q.MaxBytes {
		return models.ErrQuota
	}
	return nil
}

// DiskBytes is the on-disk size of the scope's runs and WAL.
func (sc *Scope) DiskBytes() int64 {
	sc.cs.mu.RLock()
	g := sc.cs.cur
	var b int64
	for _, r := range g.runs {
		b += r.run.Bytes
	}
	sc.cs.mu.RUnlock()
	return b + sc.cs.wal.Bytes()
}

func (sc *Scope) writerErr() error {
	if sc.closed.Load() {
		return models.ErrClosed
	}
	return nil
}

// Add stores one block. It returns the block's Ref and whether a new record was written (false = deduplicated onto an existing block, which gains a
// reference of the source). One call is one committed batch.
func (sc *Scope) Add(b *models.Block, sm models.SourceMeta) (models.Ref, bool, error) {
	if err := sc.writerErr(); err != nil {
		return 0, false, err
	}
	sc.rb.RLock()
	defer sc.rb.RUnlock()
	if err := sc.checkQuota(1); err != nil {
		return 0, false, err
	}
	cb, err := sc.cs.begin(sm.Source, sm.Writer)
	if err != nil {
		return 0, false, err
	}
	id, isNew, err := cb.addBlock(b.Tokens, sm.Version, intconv.Wrap[uint64](sm.Pos0), sm.Level)
	if err != nil {
		cb.abort()
		return 0, false, err
	}
	if _, err := cb.commit(); err != nil {
		return 0, false, err
	}
	return sc.cs.ref(id), isNew, nil
}

// addBatched stores the blocks of one source in batches of at most models.WALMaxBatchTokens tokens; mark (if > 0) ends the last batch with a turn mark.
func (sc *Scope) addBatched(member uint32, source string, version uint32, blocks []*models.Block, pos0 func(i int) uint64) ([]models.Ref, int, error) {
	var refs []models.Ref
	added := 0
	var cb *cBatch
	var err error
	flush := func() error {
		if cb == nil {
			return nil
		}
		_, e := cb.commit()
		cb = nil
		return e
	}
	pendingNew := int64(0) // new blocks of the open batch (not counted by Blocks() yet)
	for i, b := range blocks {
		if err := sc.checkQuota(pendingNew + 1); err != nil {
			_ = flush()
			return refs, added, err
		}
		if cb != nil && cb.full(len(b.Tokens)) {
			if err = flush(); err != nil {
				return refs, added, err
			}
			pendingNew = 0
		}
		if cb == nil {
			if cb, err = sc.cs.begin(source, member); err != nil {
				return refs, added, err
			}
		}
		var p uint64
		if pos0 != nil {
			p = pos0(i)
		}
		id, isNew, err := cb.addBlock(b.Tokens, version, p, 0)
		if err != nil {
			cb.abort()
			cb = nil
			return refs, added, err
		}
		refs = append(refs, sc.cs.ref(id))
		if isNew {
			added++
			pendingNew++
		}
	}
	return refs, added, flush()
}

// AppendStream appends the next blocks of a user's endless conversation stream (blocks that left the hot window, woven with their overlap). Positions
// are tracked so the same tokens at another position never deduplicate.
func (sc *Scope) AppendStream(blocks []*models.Block) ([]models.Ref, error) {
	return sc.AppendStreamBy(0, blocks)
}

// AppendStreamBy is AppendStream recording member (Manager.MemberID) as the author of the blocks.
func (sc *Scope) AppendStreamBy(member uint32, blocks []*models.Block) ([]models.Ref, error) {
	if err := sc.writerErr(); err != nil {
		return nil, err
	}
	sc.rb.RLock()
	defer sc.rb.RUnlock()
	sc.smu.Lock()
	defer sc.smu.Unlock()
	pos := sc.streamPosLocked()
	offs := make([]uint64, len(blocks))
	p := pos
	for i, b := range blocks {
		offs[i] = intconv.Wrap[uint64](p)
		p += int64(len(b.Tokens))
	}
	refs, _, err := sc.addBatched(member, streamSource, 0, blocks, func(i int) uint64 { return offs[i] })
	if err == nil {
		sc.streamPos = p
	} else if len(refs) > 0 { // part of the blocks is stored: the position moves behind them
		sc.streamPos = pos
		for i := range refs {
			sc.streamPos += int64(len(blocks[i].Tokens))
		}
	}
	return refs, err
}

// Mark records a boundary in the write history (the end of a conversation turn or an import) and returns its write epoch. pos is the stream position
// in tokens after the boundary; a rollback to this epoch truncates the stream there. Marks are committed AFTER the blocks the turn sealed, so a rollback
// to the epoch of a mark keeps the turn and its blocks.
func (sc *Scope) Mark(member uint32, pos uint64) uint64 {
	cb, err := sc.cs.begin(streamSource, member)
	if err != nil {
		return 0
	}
	cb.mark(pos)
	ep, err := cb.commit()
	if err != nil {
		return 0
	}
	return uint64(ep)
}

// ReplaceSource installs a new version of a document: blocks whose content did not change keep their record (the new version just references them),
// new content is added, and blocks only the old version had are deleted exactly.
func (sc *Scope) ReplaceSource(source string, version uint32, blocks []*models.Block) (added, removed int, err error) {
	added, removed, _, err = sc.ReplaceSourceRefs(source, version, blocks)
	return
}

// ReplaceSourceRefs is ReplaceSource that also returns the refs of the blocks in document order.
func (sc *Scope) ReplaceSourceRefs(source string, version uint32, blocks []*models.Block) (added, removed int, refs []models.Ref, err error) {
	return sc.ReplaceSourceRefsBy(0, source, version, blocks)
}

// ReplaceSourceRefsBy is ReplaceSourceRefs recording member as the author.
func (sc *Scope) ReplaceSourceRefsBy(member uint32, source string, version uint32, blocks []*models.Block) (added, removed int, refs []models.Ref, err error) {
	if err = sc.writerErr(); err != nil {
		return
	}
	sc.rb.RLock()
	old, err := sc.sourceIDs(source, -1)
	if err != nil {
		sc.rb.RUnlock()
		return 0, 0, nil, err
	}
	refs, added, err = sc.addBatched(member, source, version, blocks, nil)
	sc.rb.RUnlock()
	if err != nil {
		return added, 0, refs, err
	}
	keep := map[models.Ref]bool{}
	for _, r := range refs {
		keep[r] = true
	}
	var drop []models.BlockID
	for _, id := range old {
		if !keep[sc.cs.ref(id)] {
			drop = append(drop, id)
		}
	}
	removed, err = sc.forget(drop)
	return
}

// sourceIDs lists the live blocks that carry a reference of the source (version < 0: any version).
func (sc *Scope) sourceIDs(source string, version int64) ([]models.BlockID, error) {
	v, err := sc.cs.acquire()
	if err != nil {
		return nil, err
	}
	defer v.release()
	return v.sourceBlocks(source, version), nil
}

// ---- deletion ----

func (sc *Scope) notifyGone(refs []models.Ref) {
	if sc.cfg.Sink != nil && len(refs) > 0 {
		ids := make([]uint64, len(refs))
		for i, r := range refs {
			ids[i] = uint64(r)
		}
		sc.cfg.Sink.Forgotten(ids)
	}
}

// ForgetRefs deletes blocks exactly: they vanish from every read at once (a tombstone batch), the pointers of derived indexes are dropped through the
// sink, and the bytes leave the disk when the runs that hold them are merged (Compact).
func (sc *Scope) ForgetRefs(refs []models.Ref) (int, error) {
	ids := make([]models.BlockID, 0, len(refs))
	for _, r := range refs {
		if r.Scope() != sc.num {
			return 0, models.ErrDenied
		}
		ids = append(ids, r.Block())
	}
	return sc.forget(ids)
}

func (sc *Scope) forget(ids []models.BlockID) (int, error) {
	if len(ids) == 0 {
		return 0, nil
	}
	if err := sc.writerErr(); err != nil {
		return 0, err
	}
	cb, err := sc.cs.begin(streamSource, 0)
	if err != nil {
		return 0, err
	}
	n := cb.tombstone(ids)
	if n == 0 {
		cb.abort()
		return 0, nil
	}
	var gone []models.Ref
	for _, ts := range cb.b.Tombstones {
		for _, id := range ts.Refs {
			gone = append(gone, sc.cs.ref(id))
		}
	}
	if _, err := cb.commit(); err != nil {
		return 0, err
	}
	sc.notifyGone(gone)
	return n, nil
}

// ForgetSource deletes every block of a source (document id) exactly.
func (sc *Scope) ForgetSource(source string) (int, error) {
	ids, err := sc.sourceIDs(source, -1)
	if err != nil {
		return 0, err
	}
	return sc.forget(ids)
}

// ---- reads ----

// ReadBlock loads a block of this scope.
func (sc *Scope) ReadBlock(ref models.Ref) (*models.Block, error) {
	if ref.Scope() != sc.num {
		return nil, models.ErrDenied
	}
	v, err := sc.cs.acquire()
	if err != nil {
		return nil, err
	}
	defer v.release()
	toks, err := v.tokensOf(ref.Block(), nil)
	if err != nil {
		if errors.Is(err, errNoBlock) {
			return nil, fmt.Errorf("scope: block %v not found", ref)
		}
		return nil, err
	}
	return &models.Block{Tokens: toks}, nil
}

// Live reports whether the block still exists.
func (sc *Scope) Live(ref models.Ref) bool {
	if ref.Scope() != sc.num {
		return false
	}
	sc.cs.mu.RLock()
	defer sc.cs.mu.RUnlock()
	_, ok := sc.cs.cur.lookup(ref.Block(), math.MaxUint64)
	return ok
}

// allRefs lists every live block (for deletion notices and export).
func (sc *Scope) allRefs() []models.Ref {
	v, err := sc.cs.acquire()
	if err != nil {
		return nil
	}
	defer v.release()
	ids := v.liveIDs()
	out := make([]models.Ref, len(ids))
	for i, id := range ids {
		out[i] = sc.cs.ref(id)
	}
	return out
}

// tokenCounts returns the token count of every given live ref.
func (sc *Scope) tokenCounts(refs []models.Ref) map[models.Ref]int64 {
	out := make(map[models.Ref]int64, len(refs))
	sc.cs.mu.RLock()
	defer sc.cs.mu.RUnlock()
	for _, r := range refs {
		if bi, ok := sc.cs.cur.lookup(r.Block(), math.MaxUint64); ok && r.Scope() == sc.num {
			out[r] = int64(bi.n)
		}
	}
	return out
}

// LexSearch returns the best k blocks of the scope for the query token ids (BM25).
func (sc *Scope) LexSearch(q []int32, k int) []models.LexHit {
	v, err := sc.cs.acquire()
	if err != nil {
		return nil
	}
	defer v.release()
	return v.lexSearch(q, k, 0.3)
}

// EachLexBlock calls f for every live block of the scope in storage order with its token ids.
func (sc *Scope) EachLexBlock(f func(ref models.Ref, toks []int32)) error {
	v, err := sc.cs.acquire()
	if err != nil {
		return err
	}
	defer v.release()
	return v.eachBlock(func(id models.BlockID, toks []int32) error { f(sc.cs.ref(id), toks); return nil })
}

// DocFreq returns how many blocks of the scope contain the token and the number of blocks (for window scoring and tools).
func (sc *Scope) DocFreq(t int32) (df, n int) {
	v, err := sc.cs.acquire()
	if err != nil {
		return 0, 0
	}
	defer v.release()
	return v.docFreq(t)
}

// LexCoverage is the share of the query's evidence a BM25 score represents: score divided by the best score a block could reach (every distinct
// informative query token present with unbounded frequency). It makes the top scores of two scopes of different size comparable.
func (sc *Scope) LexCoverage(q []int32, score float64) float64 {
	v, err := sc.cs.acquire()
	if err != nil {
		return 0
	}
	defer v.release()
	return v.lexCoverage(q, score)
}

// LexSearch searches the lexicons of the global scope (if visible) and of the user's own store and returns the hits per scope.
func (c *Context) LexSearch(q []int32, k int) (global, user []models.LexHit) {
	if c.global != nil {
		global = c.global.LexSearch(q, k)
	}
	if c.user != nil {
		user = c.user.LexSearch(q, k)
	}
	return
}

// Provenance returns the provenance records of the scope in order (administrative / tests; rollback uses the stream form).
func (sc *Scope) Provenance(f func(models.ProvRec) bool) error {
	v, err := sc.cs.acquire()
	if err != nil {
		return err
	}
	defer v.release()
	return v.provScan(f)
}

// WriteEpochAt returns the newest write epoch whose record is at or before t (0 if none).
func (sc *Scope) WriteEpochAt(t time.Time) (uint64, error) {
	var cut uint64
	ms := t.UnixMilli()
	err := sc.Provenance(func(p models.ProvRec) bool {
		if p.TimeMs <= ms {
			cut = max(cut, p.Seq) // re-attributed records carry old epochs and sit at the end
			return true
		}
		return false
	})
	return cut, err
}

// Stats summarises the scope.
func (sc *Scope) Stats() models.Stats {
	cs := sc.cs
	cs.mu.RLock()
	g := cs.cur
	st := models.Stats{Blocks: cs.nLive, Tokens: cs.tokens, Runs: len(g.runs), Epoch: uint64(cs.epoch()),
		TailBatches: intconv.To[int](g.tail.agg.Batches), TailUnits: intconv.To[int64](g.tail.agg.Units), LastSeal: time.Duration(cs.lastSeal.Load())}
	for _, r := range g.runs {
		st.DiskBytes += r.run.Bytes
	}
	st.ResidentBytes = int64(len(g.base.blk))*32 + g.base.byHash.bytes()
	st.Tombstones = int64(len(g.tail.dead))
	cs.mu.RUnlock()
	st.WALBytes = cs.wal.Bytes()
	st.DiskBytes += st.WALBytes
	return st
}

// Flush seals the tail into a run, so that the next open replays nothing (commits are durable without it).
func (sc *Scope) Flush() error { return sc.cs.seal() }

// Compact merges the runs of the scope into one (dropping the blocks killed by tombstones); see cs_compact.go.
func (sc *Scope) Compact() (models.CompactStats, error) { return sc.cs.compact() }

// Close seals the tail and closes the directory.
func (sc *Scope) Close() error {
	if !sc.closed.CompareAndSwap(false, true) {
		return nil
	}
	return sc.cs.close()
}

// ---- the structure index of the scope ----

// structIndex returns the structure index of the scope, creating it on first use. A scope with persisted structure (runs of the current generation
// or structure records in the tail) loads it WITHOUT touching a block (struct.go loadStructure); loaded reports that. An index lives as long as the
// scope: it is the owner of the structure state that the next Seal checkpoints.
func (sc *Scope) structIndex() (x *index, loaded bool, err error) {
	sc.imu.Lock()
	defer sc.imu.Unlock()
	if sc.idx != nil {
		return sc.idx, sc.idxLoaded, nil
	}
	cs := sc.cs
	cs.wmu.Lock() // nobody commits while the tail is read and the index is registered
	defer cs.wmu.Unlock()
	x = newIndex(sc.cfg, cs.o.Format.Dim)
	loaded, err = cs.loadStructure(x)
	if err != nil {
		return nil, false, fmt.Errorf("store: load structure of %s: %w", sc.dir, err)
	}
	x.st = &structState{cs: cs, idx: x}
	x.bi.onFeed = func(key uint64, words []uint32) { x.rec.feeds = append(x.rec.feeds, feedRec{key, words}) }
	x.bi.alive = func(key uint64) bool { return sc.Live(models.Ref(key)) }
	x.bi.M.startRecording()
	if !loaded {
		x.rec.vocabFrom, x.rec.unitsFrom = 0, 0
	}
	cs.st = x.st
	sc.idx, sc.idxLoaded = x, loaded
	return x, loaded, nil
}

// GC deletes the obsolete runs that no snapshot pins (lsm GC); it returns the number of runs removed.
func (sc *Scope) GC() int { return sc.cs.ls.GC() }

// refsFrom lists the live blocks with id >= lo, ascending.
func (sc *Scope) refsFrom(lo models.BlockID) []models.Ref {
	v, err := sc.cs.acquire()
	if err != nil {
		return nil
	}
	defer v.release()
	var out []models.Ref
	cs := sc.cs
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	hi := max(v.g.base.maxID, v.g.tx.nextID, cs.nextID)
	for id := max(lo, 1); id < hi; id++ {
		if _, ok := v.g.lookup(id, v.epoch); ok {
			out = append(out, cs.ref(id))
		}
	}
	return out
}
