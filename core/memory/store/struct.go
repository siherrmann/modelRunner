package store

import (
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// struct.go: the persisted structure (struct_mem.go) in the WAL and in the run files of store/2.
//
// WAL: a structure delta is its own batch (no blocks) with the standard sub-records Vocab, Units (final units, centroid as float32 bit pairs) and Edges
// (the Add calls: ch[0], ch[1] = the value's float32 bits, ch[2] = the channel) plus the private sub-records Feed, Summary, UnitBlocks, Purge and
// StructState (cs_wal_ext.go).
//
// Run files (the structure files of a content run):
//
//	words.run    word id -> word                   vocabulary, id ascending over the runs; a later run may blank a word (revert: the empty string)
//	units.pg     page set (64 KiB pages, head = models.HeadSpec monoids per page): the unit records (struct_disk.go)
//	edges.run    unit id -> complete adjacency row  newest run wins (rows with the channel values of the four affinity channels)
//	urare.run    word id -> units that list the word as rare                       (postings of the lexical seeds and of the co-reference edges)
//	ublk.run     block key -> units that hold words of the block                   (block -> unit index of Units/Grounded/Learn)
//	udead.run    unit id -> epoch                  units removed by a revert (their records leave the disk at the next compaction)
//	sstate.bin   the checkpoint: counters, cnt/df arrays, segmenter ring + bigram table, the open unit (the newest run that has one)
//
// There is no word stream file and no hierarchy file: the words of a unit are part of its record, the stream is only a counter.

const structSource = "~struct"

func hasStructSubs(b *models.WALBatch) bool {
	for i := range b.Unknown {
		switch b.Unknown[i].Tag {
		case tagFeed, tagSummary, tagUnitBlocks, tagPurge, tagStructState:
			return true
		}
	}
	return false
}

// ---- file names ----

const (
	fWords  = "words.run"
	fUnits  = "units" // page set prefix
	fEdges  = "edges.run"
	fSState = "sstate.bin"
)

// ---- record codecs ----

func encFeeds(fs []feedRec) models.WALRawSub {
	var e enc
	e.uv(uint64(len(fs)))
	for _, f := range fs {
		e.uv(f.key)
		e.uv(uint64(len(f.words)))
		for _, w := range f.words {
			e.uv(uint64(w))
		}
	}
	return rawSub(tagFeed, e.b)
}

func decFeeds(body []byte) ([]feedRec, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]feedRec, 0, n)
	for i := 0; i < n; i++ {
		f := feedRec{key: d.uv()}
		k := d.int()
		if k < 0 || k > len(body) {
			return nil, errShort
		}
		f.words = make([]uint32, k)
		for j := range f.words {
			f.words[j] = d.u32()
		}
		out = append(out, f)
	}
	return out, d.err
}

func putF32s(e *enc, v []float32) {
	e.uv(uint64(len(v)))
	for _, f := range v {
		e.f32(f)
	}
}

func getF32s(d *dec) []float32 {
	n := d.int()
	if n > len(d.b)/4 {
		d.fail()
		return nil
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = d.f32()
	}
	return out
}

func encSummaries(us []*models.Unit) models.WALRawSub {
	var e enc
	e.uv(uint64(len(us)))
	for _, u := range us {
		e.uv(intconv.Wrap[uint64](u.ID))
		e.str(u.Text)
		putF32s(&e, u.Cent)
	}
	return rawSub(tagSummary, e.b)
}

func decSummaries(body []byte) ([]*models.Unit, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]*models.Unit, 0, n)
	for i := 0; i < n; i++ {
		u := &models.Unit{ID: d.i32(), Start: -1, End: -1}
		u.Text = d.str()
		u.Cent = getF32s(d)
		out = append(out, u)
	}
	return out, d.err
}

func encUnitBlocks(us []*models.Unit) models.WALRawSub {
	var e enc
	e.uv(uint64(len(us)))
	for _, u := range us {
		e.uv(intconv.Wrap[uint64](u.ID))
		e.uv(uint64(len(u.Blocks)))
		for i, b := range u.Blocks {
			e.uv(b)
			e.uv(intconv.Wrap[uint64](u.BlockOff[i]))
		}
	}
	return rawSub(tagUnitBlocks, e.b)
}

type unitBlocks struct {
	keys []uint64
	off  []int32
}

func decUnitBlocks(body []byte) (map[int32]unitBlocks, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make(map[int32]unitBlocks, n)
	for i := 0; i < n; i++ {
		id := d.i32()
		k := d.int()
		if k < 0 || k > len(body) {
			return nil, errShort
		}
		bl := unitBlocks{make([]uint64, k), make([]int32, k)}
		for j := range bl.keys {
			bl.keys[j] = d.uv()
			bl.off[j] = d.i32()
		}
		out[id] = bl
	}
	return out, d.err
}

func encPurges(ps []purgeRec) models.WALRawSub {
	var e enc
	e.uv(uint64(len(ps)))
	for _, p := range ps {
		e.uv(uint64(len(p.units)))
		for _, u := range p.units {
			e.uv(intconv.Wrap[uint64](u.id))
			e.uv(uint64(len(u.words)))
			for _, w := range u.words {
				e.uv(uint64(w))
			}
		}
		e.uv(uint64(len(p.blank)))
		for _, w := range p.blank {
			e.uv(uint64(w))
		}
	}
	return rawSub(tagPurge, e.b)
}

func decPurges(body []byte) ([]purgeRec, error) {
	d := newDec(body)
	n := d.int()
	if n < 0 || n > len(body) {
		return nil, errShort
	}
	out := make([]purgeRec, 0, n)
	for i := 0; i < n; i++ {
		var p purgeRec
		nu := d.int()
		if nu < 0 || nu > len(body) {
			return nil, errShort
		}
		for j := 0; j < nu; j++ {
			u := purgedUnit{id: d.i32()}
			k := d.int()
			if k < 0 || k > len(body) {
				return nil, errShort
			}
			if k > 0 {
				u.words = make([]uint32, k)
				for q := range u.words {
					u.words[q] = d.u32()
				}
			}
			p.units = append(p.units, u)
		}
		nb := d.int()
		if nb < 0 || nb > len(body) {
			return nil, errShort
		}
		for j := 0; j < nb; j++ {
			p.blank = append(p.blank, d.u32())
		}
		out = append(out, p)
	}
	return out, d.err
}

func encState(c structCounters) models.WALRawSub {
	var e enc
	e.uv(intconv.To[uint64](c.Open))
	e.uv(intconv.To[uint64](c.NToks))
	e.uv(intconv.To[uint64](c.NUnits))
	e.uv(intconv.To[uint64](c.NBlocks))
	e.uv(c.LastKey)
	if c.Dirty {
		e.u8(1)
	} else {
		e.u8(0)
	}
	return rawSub(tagStructState, e.b)
}

func decState(body []byte) (structCounters, error) {
	d := newDec(body)
	c := structCounters{Open: d.int(), NToks: d.int(), NUnits: d.int(), NBlocks: d.int(), LastKey: d.uv()}
	c.Dirty = d.u8() == 1
	return c, d.err
}

// ---- delta <-> batch ----

func (x *index) deltaToBatch(d *structDelta) *models.WALBatch {
	b := &models.WALBatch{}
	b.Begin = models.WALBegin{Source: models.Source{ID: sourceID(structSource), Kind: models.SourceWorker, Path: structSource}, TimeMs: time.Now().UnixMilli()}
	if len(d.vocab) > 0 {
		b.Vocab = []models.WALVocab{{First: d.vocabFrom, Words: d.vocab}}
	}
	for _, u := range d.units {
		b.Units = append(b.Units, models.WALUnit{ID: intconv.Wrap[models.UnitID](u.ID), Start: intconv.Wrap[uint64](u.Start), End: intconv.Wrap[uint64](u.End), Cent: centBits(u.Cent), Rare: u.Rare})
	}
	for _, o := range d.ops {
		b.Edges = append(b.Edges, opToWAL(o))
	}
	if len(d.feeds) > 0 {
		b.Unknown = append(b.Unknown, encFeeds(d.feeds))
	}
	if len(d.sums) > 0 {
		b.Unknown = append(b.Unknown, encSummaries(d.sums))
	}
	if len(d.units) > 0 {
		b.Unknown = append(b.Unknown, encUnitBlocks(d.units))
	}
	if len(d.purges) > 0 {
		b.Unknown = append(b.Unknown, encPurges(d.purges))
	}
	b.Unknown = append(b.Unknown, encState(d.state))
	return b
}

// batchToDelta decodes the structure records of a batch (nil if it has none).
func batchToDelta(b *models.WALBatch) (*structDelta, error) {
	if !hasStructSubs(b) {
		return nil, nil
	}
	d := &structDelta{}
	for _, v := range b.Vocab {
		if len(d.vocab) == 0 {
			d.vocabFrom = v.First
		}
		d.vocab = append(d.vocab, v.Words...)
	}
	blocks := map[int32]unitBlocks{}
	for _, body := range findSubs(b, tagUnitBlocks) {
		m, err := decUnitBlocks(body)
		if err != nil {
			return nil, err
		}
		for k, v := range m {
			blocks[k] = v
		}
	}
	for _, w := range b.Units {
		d.units = append(d.units, &models.Unit{ID: intconv.Wrap[int32](w.ID), Start: intconv.Wrap[int](w.Start), End: intconv.Wrap[int](w.End), Cent: centFromBits(w.Cent), Rare: w.Rare, Blocks: blocks[intconv.Wrap[int32](w.ID)].keys, BlockOff: blocks[intconv.Wrap[int32](w.ID)].off})
	}
	for _, e := range b.Edges {
		d.ops = append(d.ops, opFromWAL(e))
	}
	for _, body := range findSubs(b, tagFeed) {
		fs, err := decFeeds(body)
		if err != nil {
			return nil, err
		}
		d.feeds = append(d.feeds, fs...)
	}
	for _, body := range findSubs(b, tagSummary) {
		us, err := decSummaries(body)
		if err != nil {
			return nil, err
		}
		d.sums = append(d.sums, us...)
	}
	for _, body := range findSubs(b, tagPurge) {
		ps, err := decPurges(body)
		if err != nil {
			return nil, err
		}
		d.purges = append(d.purges, ps...)
	}
	for _, body := range findSubs(b, tagStructState) {
		c, err := decState(body)
		if err != nil {
			return nil, err
		}
		d.state = c
	}
	return d, nil
}

// ---- the per-scope state ----

// structState connects the structure index of a scope with its content store.
type structState struct {
	cs      *contentStore
	idx     *index
	holding bool // true while the index persists a delta (wmu and the index lock are held by that goroutine)
}

// pendingLocked reports whether the index has changes that are not in the WAL yet.
func (s *structState) pendingLocked() bool {
	if s.holding {
		return false
	}
	return s.idx.pending()
}

// flushLocked writes the pending delta of the index to the WAL (wmu held by the caller).
func (s *structState) flushLocked() error {
	if s.holding {
		return nil
	}
	x := s.idx
	x.mu.Lock()
	defer x.mu.Unlock()
	return x.persistLocked()
}

// sealed is called (wmu held) after a seal installed the new generation: the units of the tail and the dirty rows are in the new run now, so the
// structure rebases onto it (the tail leaves the RAM, the graph reads the rows from the new run).
func (s *structState) sealed(ng *gen) {
	x := s.idx
	if !s.holding { // (holding: this goroutine is inside persistLocked and owns the index lock already)
		x.mu.Lock()
		defer x.mu.Unlock()
	}
	d, err := s.openDisk()
	if err != nil {
		s.cs.poison(err)
		return
	}
	x.bi.M.rebase(d, true)
	s.cs.ls.GC()
}

// compacted is called (wmu held) after a compaction replaced runs: the structure reads the merged run.
func (s *structState) compacted() {
	x := s.idx
	if !s.holding {
		x.mu.Lock()
		defer x.mu.Unlock()
	}
	d, err := s.openDisk()
	if err != nil {
		s.cs.poison(err)
		return
	}
	x.bi.M.rebase(d, false)
	s.cs.ls.GC()
}

// openDisk pins the current generation and opens its structure files.
func (s *structState) openDisk() (*unitDisk, error) {
	v, err := s.cs.acquire()
	if err != nil {
		return nil, err
	}
	d, err := newUnitDisk(s.cs, v)
	if err != nil {
		v.release()
		return nil, err
	}
	return d, nil
}

// release unpins the sealed structure (the scope closes).
func (s *structState) release() {
	if s == nil || s.idx == nil {
		return
	}
	x := s.idx
	x.mu.Lock()
	defer x.mu.Unlock()
	if d := x.bi.M.disk; d != nil {
		x.bi.M.disk = nil
		x.bi.M.G.SetBacking(nil)
		d.close()
	}
}

// rebase makes d the sealed state: with afterSeal the tail units are on disk now (sealed = all units) and the dirty rows are persisted.
func (m *Structure) rebase(d *unitDisk, afterSeal bool) {
	old := m.disk
	m.disk = d
	m.G.SetBacking(d)
	if afterSeal {
		m.sealed = m.nUnits
		m.tail, m.tailSum = nil, nil
		m.trare = map[uint32][]int32{}
		m.tblk = map[uint64][]int32{}
		m.G.Clean()
	}
	if old != nil {
		old.close()
	}
}

// pending is true when a delta is waiting.
func (x *index) pending() bool {
	m := x.bi.M
	return len(x.rec.feeds) > 0 || m.voc.n() > x.rec.vocabFrom || m.nUnits > x.rec.unitsFrom || m.counters(x.bi) != x.rec.last || m.G.HasOps() ||
		len(x.rec.purges) > 0
}

// persistLocked turns the pending delta into one WAL batch. The caller holds the content store's writer lock and the index lock.
func (x *index) persistLocked() error {
	if x.st == nil {
		return nil
	}
	d := x.takeDelta()
	if d == nil {
		return nil
	}
	b := x.deltaToBatch(d)
	x.st.holding = true
	_, err := x.st.cs.commitLocked(b, 0)
	x.st.holding = false
	if err != nil {
		x.st.cs.poison(err) // the live structure is ahead of the log: only a reopen (replay) restores a consistent state
	}
	return err
}

// ---- writing the structure files of a seal ----

// structDump is what the structure files of a run are written from, taken from the tail's batches.
type structDump struct {
	births map[int32]models.Epoch // unit id -> epoch of the batch that created it
	dead   map[int32]models.Epoch // unit id -> epoch of the purge
	blank  map[uint32]struct{}    // words blanked by a purge
}

func dumpOfTail(g *gen) (*structDump, error) {
	d := &structDump{births: map[int32]models.Epoch{}, dead: map[int32]models.Epoch{}, blank: map[uint32]struct{}{}}
	for _, bt := range g.tail.Batches {
		dl, err := batchToDelta(bt)
		if err != nil {
			return nil, err
		}
		if dl == nil {
			continue
		}
		ep := bt.Begin.Epoch
		for _, u := range dl.units {
			d.births[u.ID] = ep
		}
		for _, u := range dl.sums {
			d.births[u.ID] = ep
		}
		for _, p := range dl.purges {
			for _, u := range p.units {
				d.dead[u.id] = ep
			}
			for _, w := range p.blank {
				d.blank[w] = struct{}{}
			}
		}
	}
	return d, nil
}

func (cs *contentStore) writeStructFiles(g *gen, b *lsm.Builder, meta *runMeta) error {
	if !g.tail.hasStruct {
		return nil
	}
	st := cs.st
	if st == nil {
		return fmt.Errorf("store: the tail holds structure records but no structure index is loaded")
	}
	d, err := dumpOfTail(g)
	if err != nil {
		return err
	}
	return cs.writeStructDump(g, b, meta, d, st.idx)
}

// writeStructDump writes the structure files of a run: the vocabulary since the previous run, the units and dirty rows of the tail, the postings, the
// purge and the checkpoint of the index x (its state at the end of the tail).
func (cs *contentStore) writeStructDump(g *gen, b *lsm.Builder, meta *runMeta, d *structDump, x *index) error {
	m := x.bi.M
	meta.HasStr = true
	// words.run: blanks of earlier words, then the new words
	wordsFrom := g.vocabBase()
	meta.Words = int64(m.voc.n()) - int64(wordsFrom)
	blank := make([]uint32, 0, len(d.blank))
	for w := range d.blank {
		if w < wordsFrom {
			blank = append(blank, w)
		}
	}
	sort.Slice(blank, func(i, j int) bool { return blank[i] < blank[j] })
	if len(blank) > 0 || meta.Words > 0 {
		wo, err := cs.newSorted(b, fWords, 0)
		if err != nil {
			return err
		}
		for _, w := range blank {
			if err := wo.add(key32(w), nil); err != nil {
				return err
			}
		}
		for i := int(wordsFrom); i < m.voc.n(); i++ {
			if err := wo.add(key32(intconv.To[uint32](i)), []byte(m.voc.word(intconv.To[uint32](i)))); err != nil {
				return err
			}
		}
		if _, err := wo.finish(nil); err != nil {
			return err
		}
	}
	// units.pg
	if len(m.tail) > 0 {
		first := int64(m.tail[0].ID)
		meta.Units, meta.MinUnit, meta.UnitHi = int64(len(m.tail)), first, int64(m.tail[len(m.tail)-1].ID)+1
		pw, err := newUnitWriter(joinPath(b.Dir(), fUnits), cs.o.Format.Dim)
		if err != nil {
			return err
		}
		for _, u := range m.tail {
			birth, ok := d.births[u.ID]
			if !ok {
				birth = g.tail.Epoch
			}
			if err := pw.add(u, birth, first); err != nil {
				pw.abort()
				return err
			}
		}
		if err := pw.close(); err != nil {
			pw.abort()
			return err
		}
	}
	// edges.run: the rows changed since the last seal
	if dirty := m.G.Dirty(); len(dirty) > 0 {
		eo, err := cs.newSorted(b, fEdges, 0)
		if err != nil {
			return err
		}
		for _, u := range dirty {
			r := m.G.Row(u)
			if err := eo.add(key32(intconv.Wrap[uint32](u)), encRow(r.To, r.X, r.C)); err != nil {
				return err
			}
		}
		if _, err := eo.finish(nil); err != nil {
			return err
		}
	}
	// urare.run, ublk.run
	rare := map[uint32][]int32{}
	blk := map[uint64][]int32{}
	for _, u := range m.tail {
		for _, w := range u.Rare {
			rare[w] = append(rare[w], u.ID)
		}
		for _, k := range u.Blocks {
			blk[k] = append(blk[k], u.ID)
		}
	}
	if len(rare) > 0 {
		ws := make([]uint32, 0, len(rare))
		for w := range rare {
			ws = append(ws, w)
		}
		sort.Slice(ws, func(i, j int) bool { return ws[i] < ws[j] })
		ro, err := cs.newSorted(b, fURare, 0)
		if err != nil {
			return err
		}
		for _, w := range ws {
			if err := ro.add(key32(w), encIDs(rare[w])); err != nil {
				return err
			}
		}
		if _, err := ro.finish(nil); err != nil {
			return err
		}
	}
	if len(blk) > 0 {
		ks := make([]uint64, 0, len(blk))
		for k := range blk {
			ks = append(ks, k)
		}
		sort.Slice(ks, func(i, j int) bool { return ks[i] < ks[j] })
		bo, err := cs.newSorted(b, fUBlk, 0)
		if err != nil {
			return err
		}
		for _, k := range ks {
			if err := bo.add(key64(k), encIDs(blk[k])); err != nil {
				return err
			}
		}
		if _, err := bo.finish(nil); err != nil {
			return err
		}
	}
	// udead.run
	if len(d.dead) > 0 {
		ids := make([]int32, 0, len(d.dead))
		for id := range d.dead {
			ids = append(ids, id)
		}
		sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
		do, err := cs.newSorted(b, fUDead, 0)
		if err != nil {
			return err
		}
		for _, id := range ids {
			var e enc
			e.uv(uint64(d.dead[id]))
			if err := do.add(key32(intconv.Wrap[uint32](id)), e.b); err != nil {
				return err
			}
		}
		if _, err := do.finish(nil); err != nil {
			return err
		}
	}
	f, err := b.Create(fSState)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(x.encodeCkpt(), 0)); err != nil { // trailing 0: a cut file never ends on a valid checkpoint
		_ = f.Close()
		return err
	}
	return f.Close()
}

// ---- the units page set ----

// unitWriter writes units.pg: node = unit id - first id of the run, record = unit record, head = the page's models.HeadSpec monoids.
type unitWriter struct {
	pw   *page.Writer
	spec models.HeadSpec
}

func newUnitWriter(prefix string, dim int) (*unitWriter, error) {
	spec := models.DefaultHeadSpec()
	spec.Dim = dim
	uw := &unitWriter{spec: spec}
	pw, err := page.NewWriter(prefix, page.WriterOptions{
		PageBytes: 64 << 10, HeadBytes: models.HeadBudget,
		HeadMerge: func(acc, part []byte) []byte {
			if acc == nil {
				return append([]byte(nil), part...)
			}
			a, _, err := spec.Decode(acc)
			if err != nil {
				return acc
			}
			p, _, err := spec.Decode(part)
			if err != nil {
				return acc
			}
			spec.Merge(&a, p)
			return spec.Encode(nil, a)
		},
	})
	if err != nil {
		return nil, err
	}
	uw.pw = pw
	return uw, nil
}

func (w *unitWriter) add(u *models.Unit, birth models.Epoch, first int64) error {
	h := w.spec.Identity()
	n := 0
	if u.End > u.Start {
		n = u.End - u.Start
	}
	terms := make([]uint64, len(u.Rare))
	for i, r := range u.Rare {
		terms[i] = uint64(r)
	}
	kind := 0
	if u.Start < 0 {
		kind = 1
	}
	w.spec.AddUnit(&h, n, intconv.To[int64](birth), u.Cent, kind, terms)
	_, err := w.pw.Add(intconv.To[int32](int64(u.ID)-first), encUnitRec(u, birth), w.spec.Encode(nil, h))
	return err
}

func (w *unitWriter) close() error { return w.pw.Close() }
func (w *unitWriter) abort()       { w.pw.Abort() }

// ---- merging the structure files of a compaction ----

// deadUnits is the set of units removed by a revert, from the udead.run files of the runs.
func (cs *contentStore) deadUnits(runs []*runSet) (map[int32]struct{}, error) {
	dead := map[int32]struct{}{}
	for _, r := range runs {
		if err := r.each(fUDead, func(k, v []byte) error { dead[intconv.Wrap[int32](unkey32(k))] = struct{}{}; return nil }); err != nil {
			return nil, err
		}
	}
	return dead, nil
}

func (cs *contentStore) mergeStructFiles(g *gen, b *lsm.Builder, set []*runSet, meta *runMeta, full bool) error {
	var cur []*runSet // the runs of the set that hold structure
	for _, r := range set {
		if r.meta.HasStr {
			cur = append(cur, r)
		}
	}
	if len(cur) == 0 {
		return nil
	}
	dead, err := cs.deadUnits(g.runs)
	if err != nil {
		return err
	}
	meta.HasStr = true
	files := []string{fWords, fEdges}
	if full { // every dead unit leaves every file in this merge: the list is not needed any more
		meta.UDeadDone = true
	} else {
		files = append(files, fUDead)
	}
	for _, name := range files {
		if _, err := cs.mergeFile(b, name, cur, lsm.MergeOptions{Value: newestWins}); err != nil {
			return err
		}
	}
	for _, r := range cur {
		meta.Words += r.meta.Words
	}
	idList := func(isDead func(id int32) bool) lsm.MergeOptions {
		return lsm.MergeOptions{
			Value: func(k, older, newer []byte) ([]byte, bool, error) {
				return encIDs(append(decIDs(older, nil), decIDs(newer, nil)...)), true, nil
			},
			Map: func(k, v []byte) ([]byte, bool, error) {
				ids := decIDs(v, nil)
				out := ids[:0]
				for _, id := range ids {
					if !isDead(id) {
						out = append(out, id)
					}
				}
				if len(out) == 0 {
					return nil, false, nil
				}
				return encIDs(out), true, nil
			},
		}
	}
	unitDead := func(id int32) bool { _, d := dead[id]; return d }
	if _, err := cs.mergeFile(b, fURare, cur, idList(unitDead)); err != nil {
		return err
	}
	// (the entries of removed blocks stay until the structure purge dropped their units: the purge finds them through this index)
	if _, err := cs.mergeFile(b, fUBlk, cur, idList(unitDead)); err != nil {
		return err
	}
	// units: the page sets are concatenated (ids ascend over the runs) into one page set, without the units a revert removed
	dim := cs.o.Format.Dim
	var uw *unitWriter
	var first int64 = -1
	for _, r := range cur {
		pr, err := r.pager(fUnits)
		if err != nil {
			return err
		}
		if pr == nil {
			continue
		}
		minU := r.meta.MinUnit
		if err := eachPageRec(pr, func(node int32, rec []byte) error {
			id := intconv.To[int32](minU + int64(node))
			if unitDead(id) {
				return nil
			}
			u, birth, err := decUnitRec(id, rec, dim)
			if err != nil {
				return err
			}
			if uw == nil {
				first = int64(id)
				meta.MinUnit = first
				if uw, err = newUnitWriter(joinPath(b.Dir(), fUnits), dim); err != nil {
					return err
				}
			}
			meta.Units++
			meta.UnitHi = max(meta.UnitHi, int64(id)+1)
			return uw.add(u, birth, first)
		}); err != nil {
			if uw != nil {
				uw.abort()
			}
			return err
		}
		meta.UnitHi = max(meta.UnitHi, r.meta.UnitHi)
	}
	if uw != nil {
		if err := uw.close(); err != nil {
			uw.abort()
			return err
		}
	}
	// the checkpoint: only if the set holds the newest run that has one
	newest := cur[len(cur)-1]
	last := true
	seen := false
	for _, r := range g.runs {
		if r == newest {
			seen = true
			continue
		}
		if seen && r.meta.HasStr && r.has(fSState) {
			last = false
		}
	}
	if last && newest.has(fSState) {
		data, err := lsm.ReadFile(cs.fs, joinPath(newest.dir, fSState))
		if err != nil {
			return err
		}
		if err := lsm.WriteFileSync(cs.fs, joinPath(b.Dir(), fSState), data); err != nil {
			return err
		}
	}
	return nil
}

// eachPageRec visits every record of a page set in page order.
func eachPageRec(pr *page.Reader, f func(node int32, rec []byte) error) error {
	buf := pageBufs.Get().(*[]byte)
	defer pageBufs.Put(buf)
	for p := 0; int64(p) < pr.Pages; p++ {
		if err := pr.ReadPageChecked(p, *buf); err != nil {
			return err
		}
		var ferr error
		eachRecord(*buf, func(node int32, rec []byte) bool {
			ferr = f(node, rec)
			return ferr == nil
		})
		if ferr != nil {
			return ferr
		}
	}
	return nil
}

// ---- loading the structure of a scope ----

var errNoCkpt = errors.New("store: structure runs without a checkpoint")

// loadStructure builds the index state from the runs and the tail: the vocabulary and the checkpoint are read, the units, rows and postings stay on disk,
// the stored deltas of the tail are applied. It never reads a block, a unit or a row.
func (cs *contentStore) loadStructure(x *index) (bool, error) {
	cs.mu.RLock()
	g := cs.cur
	cs.mu.RUnlock()
	m := x.bi.M
	var cur []*runSet
	for _, r := range g.runs {
		if r.meta.HasStr {
			cur = append(cur, r)
		}
	}
	if len(cur) == 0 && !g.tail.hasStruct {
		return false, nil
	}
	if len(cur) > 0 {
		for _, r := range cur { // vocabulary (a later run may blank a word)
			if err := r.each(fWords, func(k, v []byte) error {
				id := int(unkey32(k))
				switch {
				case id == m.voc.n():
					m.id(string(v))
				case id < m.voc.n():
					m.voc.set(intconv.To[uint32](id), string(v))
				default:
					return fmt.Errorf("store: run %d: word %d after %d words", r.run.ID, id, m.voc.n())
				}
				return nil
			}); err != nil {
				return false, err
			}
		}
		dead, err := cs.deadUnits(cur)
		if err != nil {
			return false, err
		}
		m.deadU = dead
		var ck []byte
		for i := len(cur) - 1; i >= 0 && ck == nil; i-- {
			if cur[i].has(fSState) {
				b, err := lsm.ReadFile(cs.fs, joinPath(cur[i].dir, fSState))
				if err != nil {
					return false, err
				}
				ck = b
			}
		}
		if ck == nil {
			return false, errNoCkpt
		}
		if len(ck) >= 4 && string(ck[:4]) == "SST1" { // the structure files of memory <= V2.W4c (feed.run, hier.run, a word stream)
			return false, &models.FormatError{Dir: cs.dir, Found: "store/2 with the structure files of memory <=V2.W4 (checkpoint SST1)", Want: "store/2 with structure files of memory V2.W3.5 (checkpoint SST3)",
				Hint: "create a new directory and re-ingest (brain.Endless.SyncAtoms)"}
		}
		if len(ck) < 1 || ck[len(ck)-1] != 0 {
			return false, errCkpt
		}
		if err := x.decodeCkpt(ck[:len(ck)-1]); err != nil {
			return false, err
		}
		v, err := cs.acquire()
		if err != nil {
			return false, err
		}
		d, err := newUnitDisk(cs, v)
		if err != nil {
			v.release()
			return false, err
		}
		m.disk = d
		m.G.SetBacking(d)
		m.trim()
	}
	// the tail: stored deltas, applied in epoch order
	for _, bt := range g.tail.Batches {
		d, err := batchToDelta(bt)
		if err != nil {
			return false, err
		}
		if d == nil {
			continue
		}
		if err := x.applyDelta(d); err != nil {
			return false, fmt.Errorf("store: replay of epoch %d: %w", bt.Begin.Epoch, err)
		}
	}
	return true, nil
}

// StructureHead merges the page heads of the unit pages of the sealed runs: the aggregate of the whole sealed structure that the heads carry without
// reading a unit (units, tokens, source-kind histogram, centroid sum, rare-term bloom filter).
func (sc *Scope) StructureHead() (models.Head, models.HeadSpec, error) {
	spec := models.DefaultHeadSpec()
	spec.Dim = sc.cs.o.Format.Dim
	v, err := sc.cs.acquire()
	if err != nil {
		return models.Head{}, spec, err
	}
	defer v.release()
	d, err := newUnitDisk(sc.cs, v)
	if err != nil {
		return models.Head{}, spec, err
	}
	h, err := d.head()
	return h, spec, err
}
