package store

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_engine.go: open, commit and apply of the store/2 content engine (memory V2, W4.4; design 3.4-3.6).
//
//	commit  = WAL.Append (one record, fsync) THEN apply to the tail under the state lock; the epoch becomes visible only after the append returned
//	seal    = rotate the WAL, write the tail as a run (cs_seal.go), install it with one manifest edit {epoch, WAL position}, then truncate the WAL
//	open    = CheckFormat -> lock -> lsm.Open -> DecodeStoreExtra -> open the runs -> load the resident tables -> OpenWAL -> ReplayTail
//
// There is exactly ONE write path (batches) and one read path (epoch-bounded views over runs + tail). Nothing is rebuilt from tokens at open.

// csOptions configure a contentStore.
type csOptions struct {
	FS     lsm.FS // default OSFS
	Format models.FormatInfo
	Kind   models.Kind
	Num    uint64 // scope number (the upper bits of every Ref)
	// SoftUnits/SoftBytes: a commit that leaves the tail at or above one of them seals it (design: soft tail 2^16 units). HardUnits is the backpressure
	// limit: a store whose sealing keeps failing refuses further commits above it (2^18 units).
	SoftUnits, HardUnits int64
	SoftBytes            int64
	WALSegmentBytes      int64
	CompactRuns          int // merge this many level-0 runs into one (default 4; < 0 off)
	LeaseTimeout         time.Duration
	MaxBlockTokens       int
}

func (o *csOptions) fill() {
	if o.FS == nil {
		o.FS = lsm.OSFS{}
	}
	if o.SoftUnits <= 0 {
		o.SoftUnits = 1 << 16
	}
	if o.HardUnits <= 0 {
		o.HardUnits = 1 << 18
	}
	if o.SoftBytes <= 0 {
		o.SoftBytes = 24 << 20
	}
	if o.CompactRuns == 0 {
		o.CompactRuns = 4
	}
	if o.MaxBlockTokens <= 0 {
		o.MaxBlockTokens = 4096
	}
}

// Errors of the engine.
var (
	ErrTailFull = errors.New("store: tail above the hard limit and sealing failed")
	ErrStoreBad = errors.New("store: the memory is in a failed state; close and reopen it (the WAL replay restores the committed state)")
)

type contentStore struct {
	o    csOptions
	dir  string
	fs   lsm.FS
	lock *dirLock
	ls   *lsm.Store
	wal  *WAL

	wmu sync.Mutex   // the single writer: commit, seal, compact, revert
	mu  sync.RWMutex // guards cur and the tail structures that readers walk

	cur     *gen
	visible atomic.Uint64
	closed  atomic.Bool
	failed  atomic.Pointer[error]

	nLive, tokens int64 // live blocks / tokens at the head (mu)
	nextID        models.BlockID
	lastSeal      atomic.Int64 // ns of the last seal
	seals         atomic.Int64

	lastEnd models.WALPos // WAL position behind the newest committed record (wmu)

	hook func(stage string) error // fault injection between the stages of Seal / Compact (crash tests); nil in production
	st   *structState             // the structure index persisted with the content (struct.go); nil = none
}

// openContent opens (creating) the memory directory dir.
func openContent(dir string, o csOptions) (*contentStore, error) {
	o.fill()
	fsys := o.FS
	if err := EnsureFormat(fsys, dir, o.Format); err != nil {
		return nil, err
	}
	lk, err := lockDir(fsys, dir)
	if err != nil {
		return nil, err
	}
	cs := &contentStore{o: o, dir: dir, fs: fsys, lock: lk}
	ok := false
	defer func() {
		if !ok {
			cs.abortOpen()
		}
	}()
	if cs.ls, err = lsm.Open(lsm.Options{FS: fsys, Dir: dir, LeaseTimeout: o.LeaseTimeout}); err != nil {
		return nil, err
	}
	man := cs.ls.Current()
	extra, err := models.DecodeStoreExtra(man.Extra)
	if err != nil {
		return nil, err
	}
	g := &gen{man: man, extra: extra, base: newBase(), tx: newTailX()}
	cs.cur = g
	for _, r := range man.Runs {
		rs, err := openRunSet(cs, r)
		if err != nil {
			return nil, err
		}
		g.runs = append(g.runs, rs.retain())
	}
	if err := cs.loadBase(g); err != nil {
		return nil, err
	}
	if cs.wal, err = OpenWAL(filepath.Join(dir, "wal"), WALOptions{SegmentBytes: o.WALSegmentBytes, FloorSeg: extra.WAL.Seg + 1}); err != nil {
		return nil, err
	}
	g.tail = NewTail(g.vocabBase())
	cs.nLive, cs.tokens, cs.nextID = g.base.nLive, g.base.tokens, g.base.maxID+1
	res, err := cs.wal.Replay(extra.WAL, models.Epoch(man.Epoch), func(b *models.WALBatch) error { return cs.applyLocked(g, b) })
	if err != nil {
		return nil, err
	}
	cs.lastEnd = res.End
	for id := range g.tx.info {
		if id >= cs.nextID {
			cs.nextID = id + 1
		}
	}
	cs.visible.Store(uint64(max(models.Epoch(man.Epoch), cs.wal.Last())))
	ok = true
	return cs, nil
}

func (cs *contentStore) abortOpen() {
	if cs.wal != nil {
		_ = cs.wal.Close()
	}
	if cs.ls != nil {
		_ = cs.ls.Close()
	}
	if cs.cur != nil {
		for _, r := range cs.cur.runs {
			r.release()
		}
	}
	cs.lock.release()
}

// close seals the tail (so the next open replays nothing), closes everything and releases the lock.
func (cs *contentStore) close() error {
	cs.wmu.Lock()
	defer cs.wmu.Unlock()
	if cs.closed.Load() {
		return nil
	}
	var err error
	if cs.failed.Load() == nil {
		err = cs.sealLocked("close") // (still open: the structure delta of the seal is committed through the normal path)
	}
	cs.closed.Store(true)
	if cs.st != nil {
		cs.st.release()
	}
	if e := cs.wal.Close(); err == nil {
		err = e
	}
	cs.mu.Lock()
	g := cs.cur
	cs.mu.Unlock()
	for _, r := range g.runs {
		r.release()
	}
	if e := cs.ls.Close(); err == nil {
		err = e
	}
	cs.lock.release()
	return err
}

// abandon closes without sealing (the crash tests: the WAL tail stays what a killed process would have left).
func (cs *contentStore) abandon() {
	if !cs.closed.CompareAndSwap(false, true) {
		return
	}
	cs.wmu.Lock()
	defer cs.wmu.Unlock()
	if cs.st != nil {
		cs.st.release()
	}
	_ = cs.wal.Close()
	for _, r := range cs.cur.runs {
		r.release()
	}
	_ = cs.ls.Close()
	cs.lock.release()
}

func (cs *contentStore) poison(err error) {
	e := fmt.Errorf("%w: %v", ErrStoreBad, err)
	cs.failed.CompareAndSwap(nil, &e)
}

func (cs *contentStore) err() error {
	if e := cs.failed.Load(); e != nil {
		return *e
	}
	if cs.closed.Load() {
		return models.ErrClosed
	}
	return nil
}

func (cs *contentStore) ref(id models.BlockID) models.Ref { return models.RefOf(cs.o.Num, id) }

func (cs *contentStore) epoch() models.Epoch { return models.Epoch(cs.visible.Load()) }

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// batches

// cBatch is one batch under construction. begin takes the writer lock; commit or abort releases it.
type cBatch struct {
	cs      *contentStore
	b       models.WALBatch
	srcName string
	pending map[uint64]models.BlockID
	pinfo   map[models.BlockID]blockInfo
	refs    []blockRef
	raws    []models.ProvRec
	stream  []streamEv
	next    models.BlockID
	tokens  int
	done    bool
}

// streamSource is the source name of the blocks of a personal stream.
const streamSource = "stream"

// begin starts a batch for the source (a document id, "stream", ...). The writer lock is held until commit/abort.
func (cs *contentStore) begin(source string, member uint32) (*cBatch, error) {
	cs.wmu.Lock()
	if err := cs.err(); err != nil {
		cs.wmu.Unlock()
		return nil, err
	}
	kind := models.SourceFile
	if source == streamSource {
		kind = models.SourceChat
	}
	cb := &cBatch{cs: cs, srcName: source, pending: map[uint64]models.BlockID{}, pinfo: map[models.BlockID]blockInfo{}, next: cs.nextID}
	cb.b.Begin = models.WALBegin{Source: models.Source{ID: sourceID(source), Kind: kind, Path: source}, Member: member, TimeMs: time.Now().UnixMilli()}
	return cb, nil
}

// full reports whether another block of n tokens would exceed the batch token limit.
func (cb *cBatch) full(n int) bool {
	return cb.tokens > 0 && cb.tokens+n > models.WALMaxBatchTokens
}

// addBlock stores toks as a block of the batch's source (version ver) unless identical content exists (then the block gains a reference of the source).
func (cb *cBatch) addBlock(toks []int32, ver uint32, pos0 uint64, level uint8) (models.BlockID, bool, error) {
	cs := cb.cs
	n := len(toks)
	if n == 0 || n > cs.o.MaxBlockTokens || n > math.MaxUint16 {
		return 0, false, fmt.Errorf("store: a block holds 1..%d tokens, got %d", min(cs.o.MaxBlockTokens, math.MaxUint16), n)
	}
	h1, h2 := blockHash(cs.o.Kind, level, pos0, toks)
	if id, ok := cb.pending[h1]; ok && cb.pinfo[id].h2 == h2 {
		cb.refs = append(cb.refs, blockRef{id, ver})
		return id, false, nil
	}
	cs.mu.RLock()
	id, ok := cs.cur.findLive(h1, h2)
	cs.mu.RUnlock()
	if ok {
		cb.refs = append(cb.refs, blockRef{id, ver})
		return id, false, nil
	}
	id = cb.next
	if id >= 1<<31 {
		return 0, false, errors.New("store: block id space exhausted")
	}
	cb.next++
	cb.b.Blocks = append(cb.b.Blocks, models.WALBlock{ID: id, Tokens: append([]int32(nil), toks...), SrcVersion: uint64(ver), Pos0: pos0, Level: level})
	cb.pending[h1] = id
	cb.pinfo[id] = blockInfo{h2: h2}
	cb.tokens += n
	return id, true, nil
}

func (cb *cBatch) mark(pos uint64) { cb.b.Marks = append(cb.b.Marks, models.WALMark{Pos: pos}) }

// tombstone queues the removal of the live blocks among ids; it returns how many were live.
func (cb *cBatch) tombstone(ids []models.BlockID) int {
	cs := cb.cs
	var kill []models.BlockID
	seen := map[models.BlockID]bool{}
	cs.mu.RLock()
	for _, id := range ids {
		if seen[id] {
			continue
		}
		seen[id] = true
		if _, ok := cs.cur.lookup(id, math.MaxUint64); ok {
			kill = append(kill, id)
		}
	}
	cs.mu.RUnlock()
	if len(kill) > 0 {
		cb.b.Tombstones = append(cb.b.Tombstones, models.WALTombstone{Spec: models.RevertSpec{Kind: models.RevertRefs}, Refs: kill})
	}
	return len(kill)
}

func (cb *cBatch) empty() bool {
	b := &cb.b
	return len(b.Blocks) == 0 && len(cb.refs) == 0 && len(b.Marks) == 0 && len(b.Tombstones) == 0 && len(cb.raws) == 0 && len(cb.stream) == 0 &&
		len(b.Unknown) == 0 && len(b.Units) == 0 && len(b.Edges) == 0 && len(b.Vocab) == 0
}

// abort drops the batch and releases the writer lock.
func (cb *cBatch) abort() {
	if cb.done {
		return
	}
	cb.done = true
	cb.cs.wmu.Unlock()
}

// commit appends the batch to the WAL and applies it. It returns the epoch (the current one for an empty batch).
func (cb *cBatch) commit() (models.Epoch, error) {
	if cb.done {
		return 0, errors.New("store: batch already committed")
	}
	cb.done = true
	cs := cb.cs
	defer cs.wmu.Unlock()
	if cb.empty() {
		return cs.epoch(), nil
	}
	if len(cb.refs) > 0 {
		cb.b.Unknown = append(cb.b.Unknown, encRefs(cb.refs))
	}
	if len(cb.raws) > 0 {
		cb.b.Unknown = append(cb.b.Unknown, encProvRaw(cb.raws))
	}
	if len(cb.stream) > 0 {
		cb.b.Unknown = append(cb.b.Unknown, encStream(cb.stream))
	}
	return cs.commitLocked(&cb.b, cb.next)
}

// commitLocked appends and applies a ready batch (wmu held). next is the first free block id after the batch (0: unchanged).
func (cs *contentStore) commitLocked(b *models.WALBatch, next models.BlockID) (models.Epoch, error) {
	if err := cs.err(); err != nil {
		return 0, err
	}
	if cs.cur.tail.agg.Units >= intconv.To[uint64](cs.o.HardUnits) {
		if err := cs.sealLocked("hard limit"); err != nil {
			return 0, fmt.Errorf("%w: %v", ErrTailFull, err)
		}
	}
	ep, end, err := cs.wal.Append(b)
	if err != nil {
		return 0, err
	}
	b.Begin.Epoch = ep
	cs.lastEnd = end
	cs.mu.Lock()
	err = cs.applyLocked(cs.cur, b)
	if next > cs.nextID {
		cs.nextID = next
	}
	if err == nil {
		cs.visible.Store(uint64(ep))
	}
	cs.mu.Unlock()
	if err != nil {
		cs.poison(err)
		return 0, err
	}
	if cs.shouldSeal() {
		_ = cs.sealLocked("soft limit") // the batch is committed; a failed seal is retried by the next commit (backpressure at the hard limit)
	}
	return ep, nil
}

func (cs *contentStore) shouldSeal() bool {
	g := cs.cur
	if g.tail.agg.Batches == 0 {
		return false
	}
	return intconv.To[int64](g.tail.agg.Units) >= cs.o.SoftUnits || cs.wal.Bytes() >= cs.o.SoftBytes
}

// applyLocked applies one decoded batch to the generation. It is used by the live commit AND by the replay at open: the two cannot drift apart.
// cs.mu is held for writing by the live path (the replay runs before the store is shared).
func (cs *contentStore) applyLocked(g *gen, b *models.WALBatch) error {
	ep := b.Begin.Epoch
	x := g.tx
	// tombstones: which of the named blocks are live NOW (before the tail records them dead)
	var killed []models.BlockID
	for _, ts := range b.Tombstones {
		for _, id := range ts.Refs {
			if bi, ok := g.lookup(id, math.MaxUint64); ok {
				killed = append(killed, id)
				cs.nLive--
				cs.tokens -= int64(bi.n)
				if _, dead := g.tail.Dead(id); !dead {
					g.tail.dead[id] = ep
				}
			}
		}
	}
	if err := g.tail.Apply(b); err != nil {
		return err
	}
	src := b.Begin.Source
	if src.Path != "" {
		x.srcName[src.ID] = src.Path
	}
	var pi uint32
	prov := func(k models.ProvKind, ref models.Ref) {
		x.prov = append(x.prov, provEntry{ep, pi, models.ProvRec{Kind: k, Member: b.Begin.Member, Seq: uint64(ep), Ref: ref, TimeMs: b.Begin.TimeMs}})
		pi++
	}
	for _, blk := range b.Blocks {
		h1, h2 := blockHash(cs.o.Kind, blk.Level, blk.Pos0, blk.Tokens)
		info := blockInfo{n: intconv.To[uint16](len(blk.Tokens)), level: blk.Level, ver: intconv.Wrap[uint32](blk.SrcVersion), src: src.ID, pos0: blk.Pos0, h1: h1, h2: h2}
		x.info[blk.ID] = tailBlk{info, ep}
		x.byHash[h1] = blk.ID
		x.bySrc[src.ID] = append(x.bySrc[src.ID], mkSrc(blk.ID, info.ver))
		x.toks[blk.ID] = blk.Tokens
		x.order = append(x.order, blk.ID)
		cs.nLive++
		cs.tokens += int64(len(blk.Tokens))
		if blk.ID >= x.nextID {
			x.nextID = blk.ID + 1
		}
		prov(models.ProvNew, cs.ref(blk.ID))
	}
	for _, body := range findSubs(b, tagRefs) {
		refs, err := decRefs(body)
		if err != nil {
			return err
		}
		for _, r := range refs {
			x.refs = append(x.refs, tailRef{r.id, src.ID, r.ver, ep})
			x.bySrc[src.ID] = appendSrc(x.bySrc[src.ID], mkSrc(r.id, r.ver))
			prov(models.ProvDup, cs.ref(r.id))
		}
	}
	for _, id := range killed {
		x.prov = append(x.prov, provEntry{ep, pi, models.ProvRec{Kind: models.ProvDel, Seq: uint64(ep), Ref: cs.ref(id), TimeMs: b.Begin.TimeMs}})
		pi++
	}
	for _, m := range b.Marks {
		prov(models.ProvMark, models.Ref(m.Pos))
	}
	for _, body := range findSubs(b, tagProvRaw) {
		recs, err := decProvRaw(body)
		if err != nil {
			return err
		}
		for _, r := range recs {
			x.prov = append(x.prov, provEntry{ep, pi, r})
			pi++
		}
	}
	for _, body := range findSubs(b, tagStream) {
		evs, err := decStream(body)
		if err != nil {
			return err
		}
		for i := range evs {
			evs[i].epoch, evs[i].i = ep, intconv.To[uint32](len(x.stream))
			x.stream = append(x.stream, evs[i])
		}
	}
	if hasStructSubs(b) {
		g.tail.hasStruct = true
	}
	return nil
}

func appendSrc(l []srcEntry, e srcEntry) []srcEntry {
	for _, x := range l {
		if x == e {
			return l
		}
	}
	return append(l, e)
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// lookups on a generation

// lookup returns the info of a block visible at epoch ep (created at or before it and not killed by a tombstone at or before it).
func (g *gen) lookup(id models.BlockID, ep models.Epoch) (blockInfo, bool) {
	if t, ok := g.tx.info[id]; ok {
		if t.birth > ep {
			return blockInfo{}, false
		}
		if de, dead := g.tail.Dead(id); dead && de <= ep {
			return blockInfo{}, false
		}
		return t.blockInfo, true
	}
	bi, ok := g.base.info(id)
	if !ok || g.base.isDead(id) {
		return blockInfo{}, false
	}
	if de, dead := g.tail.Dead(id); dead && de <= ep {
		return blockInfo{}, false
	}
	return bi, true
}

// findLive finds a live block with the given content hash.
func (g *gen) findLive(h1, h2 uint64) (models.BlockID, bool) {
	if id, ok := g.tx.byHash[h1]; ok {
		if bi, live := g.lookup(id, math.MaxUint64); live && bi.h2 == h2 {
			return id, true
		}
	}
	if id, ok := g.base.byHash.get(h1); ok {
		if bi, live := g.lookup(id, math.MaxUint64); live && bi.h2 == h2 {
			return id, true
		}
	}
	return 0, false
}

// vocabBase is the number of structure words already contained in the runs.
func (g *gen) vocabBase() uint32 {
	var n int64
	for _, r := range g.runs {
		if r.meta.HasStr {
			n += r.meta.Words
		}
	}
	return uint32(n)
}
