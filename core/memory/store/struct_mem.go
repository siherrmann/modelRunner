package store

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/siherrmann/gpuer/core/graph/affinity"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// struct_mem.go: the emergent structure (Structure + blockIndex) as persistable state. The structure is a function of the stream of fed blocks, but
// computing it (segmenting, embedding, linking: 12-30 us/token, W4.0) is what made opening a directory O(tokens). store/2 persists the RESULT:
//
//	feed      per fed block: its key (the block ref) and the word ids of its text      -> replay pushes the words through the segmenter again
//	vocab     the words, in id order
//	units     the final units: range in the word stream, centroid, rare words, source blocks (the unit's words are cut from the replayed words)
//	ops       the Add calls on the graph (u, v, channel, value), in order: replaying them on the stored rows reproduces every row exactly
//	purge     (revert) the units and words removed from the structure
//	state     counters: start of the open unit, dirty flag, stream length
//
// A batch of the WAL carries one delta of each; the run files of a seal carry the same records; the checkpoint (sstate.bin) carries the counters that
// are not derivable (cnt/df arrays, the segmenter ring and bigram table, the words of the open unit). Replay applies stored data: it never calls
// linkUnit, the embedder for a unit or the kNN scan. The only computation is the segmenter push of the tail's words (so the segmenter continues exactly
// where the live one stopped).
//
// Centroids and edge values are stored LOSSLESS (float32 bits as two uint16 words, see centBits): live and replayed state are bit-identical, and the
// retrieval results do not change with a restart.

// feedRec is one fed block: the key (ref) and the word ids of Append(text)+Append("\n").
type feedRec struct {
	key   uint64
	words []uint32
}

// structCounters are the scalar state of the structure after a delta.
type structCounters struct {
	Open, NToks, NUnits, NBlocks int
	LastKey                      uint64 // the highest block key fed (blocks arrive in key order; the attach feeds what lies above it)
	Dirty                        bool
}

func (m *Structure) counters(bi *blockIndex) structCounters {
	return structCounters{Open: m.open, NToks: m.nToks, NUnits: m.nUnits, NBlocks: bi.nBlock, LastKey: bi.lastKey, Dirty: bi.dirty}
}

// purgeRec is the removal of units from the structure (a revert): the units, their words (for the counters) and the words that no unit contains any more.
type purgeRec struct {
	units []purgedUnit
	blank []uint32
}

type purgedUnit struct {
	id    int32
	words []uint32 // nil for a summary
}

// structDelta is everything that changed since the previous delta.
type structDelta struct {
	vocabFrom uint32
	vocab     []string
	feeds     []feedRec
	units     []*models.Unit // real units, ascending id
	sums      []*models.Unit // summary units, ascending id
	ops       []affinity.Op  // the Add calls on the graph, in order
	purges    []purgeRec
	state     structCounters
}

func (d *structDelta) empty() bool {
	return len(d.vocab) == 0 && len(d.feeds) == 0 && len(d.units) == 0 && len(d.sums) == 0 && len(d.ops) == 0 && len(d.purges) == 0
}

// ---- float32 <-> uint16 words (lossless) ----

func centBits(c []float32) []uint16 {
	out := make([]uint16, 2*len(c))
	for i, f := range c {
		b := math.Float32bits(f)
		out[2*i], out[2*i+1] = intconv.Wrap[uint16](b), uint16(b>>16)
	}
	return out
}

func centFromBits(w []uint16) []float32 {
	out := make([]float32, len(w)/2)
	for i := range out {
		out[i] = math.Float32frombits(uint32(w[2*i]) | uint32(w[2*i+1])<<16)
	}
	return out
}

// An op travels as a standard WALEdge: Ch[0], Ch[1] = the float32 bits of the value, Ch[2] = the channel.
func opToWAL(o affinity.Op) models.WALEdge {
	b := math.Float32bits(o.X)
	return models.WALEdge{U: intconv.Wrap[models.UnitID](o.U), V: models.UnitID(intconv.Wrap[uint32](o.V)), Ch: [4]uint16{intconv.Wrap[uint16](b), uint16(b >> 16), intconv.Wrap[uint16](o.Ch), 0}}
}

func opFromWAL(e models.WALEdge) affinity.Op {
	ch := int(e.Ch[2])
	if e.Ch[2] == 0xFFFF { // a removal (affinity.Lazy.Remove)
		ch = -1
	}
	return affinity.Op{U: intconv.Wrap[int32](intconv.Wrap[uint32](e.U)), V: intconv.Wrap[int32](intconv.Wrap[uint32](e.V)), Ch: ch, X: math.Float32frombits(uint32(e.Ch[0]) | uint32(e.Ch[1])<<16)}
}

// ---- recording ----

// startRecording switches on the change tracking of the graph.
func (m *Structure) startRecording() { m.G.Track(true) }

// takeDelta collects what changed since the previous call. The recorder state lives in the index.
func (x *index) takeDelta() *structDelta {
	m := x.bi.M
	d := &structDelta{vocabFrom: intconv.To[uint32](x.rec.vocabFrom), feeds: x.rec.feeds}
	x.rec.feeds = nil
	if m.voc.n() > x.rec.vocabFrom {
		d.vocab = m.voc.from(x.rec.vocabFrom)
		x.rec.vocabFrom = m.voc.n()
	}
	for _, u := range m.tail[max(0, x.rec.unitsFrom-m.sealed):] {
		if u.Start < 0 {
			d.sums = append(d.sums, u)
		} else {
			d.units = append(d.units, u)
		}
	}
	x.rec.unitsFrom = m.nUnits
	d.ops = m.G.TakeOps()
	d.purges, x.rec.purges = x.rec.purges, nil
	d.state = m.counters(x.bi)
	if d.empty() && d.state == x.rec.last {
		return nil
	}
	x.rec.last = d.state
	return d
}

// ---- applying (replay: stored data only) ----

// replayWord is AppendToken without finalize: the word enters the stream and the segmenter, whose boundaries are ignored (the stored units are the truth).
func (m *Structure) replayWord(id uint32) {
	tok := m.voc.word(id)
	w := m.idfStream(id)
	e := m.emb.Token(tok)
	for i := range m.wv {
		m.wv[i] = w * e[i]
	}
	m.seg.Push(id, m.wv, tok == "\n")
	m.cnt[id]++
	m.buf = append(m.buf, id)
	m.nToks++
}

func (b *blockIndex) replayFeed(f feedRec) error {
	m := b.M
	if f.key <= b.lastKey && m.hasBlock(f.key) {
		return nil
	}
	s := m.nToks
	for _, id := range f.words {
		if int(id) >= m.voc.n() {
			return fmt.Errorf("store: fed word %d outside the vocabulary of %d words", id, m.voc.n())
		}
		m.replayWord(id)
	}
	m.blks = append(m.blks, blkSpan{f.key, s, m.nToks})
	b.nBlock++
	b.lastKey = max(b.lastKey, f.key)
	return nil
}

// addUnit installs a stored real unit: the counters link would have updated (df, rare postings, block map) follow from the unit itself; its words are cut
// from the open window.
func (m *Structure) addUnit(u *models.Unit) error {
	if int(u.ID) != m.nUnits {
		return fmt.Errorf("store: unit %d arrives after %d units", u.ID, m.nUnits)
	}
	if u.Start != m.open || u.End > m.nToks || u.Start > u.End {
		return fmt.Errorf("store: unit %d covers [%d,%d), the open unit starts at %d and the stream has %d words", u.ID, u.Start, u.End, m.open, m.nToks)
	}
	u.Words = append([]uint32(nil), m.buf[:u.End-m.open]...)
	m.buf = append(m.buf[:0], m.buf[u.End-m.open:]...)
	m.open = u.End
	k := 0
	for _, b := range m.blks {
		if b.end > u.End {
			m.blks[k] = b
			k++
		}
	}
	m.blks = m.blks[:k]
	seen := map[uint32]struct{}{}
	for _, id := range u.Words {
		if _, ok := seen[id]; !ok {
			seen[id] = struct{}{}
			m.df[id]++
		}
	}
	for _, id := range u.Rare {
		m.trare[id] = append(m.trare[id], u.ID)
	}
	m.install(u)
	return nil
}

func (m *Structure) addSummaryUnit(u *models.Unit) error {
	if int(u.ID) != m.nUnits {
		return fmt.Errorf("store: summary unit %d arrives after %d units", u.ID, m.nUnits)
	}
	m.install(u)
	m.sumUnits = append(m.sumUnits, u.ID)
	return nil
}

// applyPurge removes units from the structure: they stop being candidates and hits, the counters of their words are taken back, words no unit contains any
// more lose their string.
func (m *Structure) applyPurge(p purgeRec) {
	for _, pu := range p.units {
		m.deadU[pu.id] = struct{}{}
		seen := map[uint32]struct{}{}
		for _, id := range pu.words {
			if int(id) >= m.voc.n() {
				continue
			}
			if m.cnt[id] > 0 {
				m.cnt[id]--
			}
			if _, ok := seen[id]; !ok {
				seen[id] = struct{}{}
				if m.df[id] > 0 {
					m.df[id]--
				}
			}
		}
	}
	for _, id := range p.blank {
		if int(id) < m.voc.n() {
			m.voc.blank(id)
		}
	}
	m.comm = nil
}

// applyDelta applies one stored delta to the structure. Order: vocabulary, feeds, units, graph ops, purges, counters.
func (x *index) applyDelta(d *structDelta) error {
	b := x.bi
	m := b.M
	if len(d.vocab) > 0 && int(d.vocabFrom) != m.voc.n() {
		return fmt.Errorf("store: vocabulary delta starts at %d, the structure has %d words", d.vocabFrom, m.voc.n())
	}
	for _, w := range d.vocab {
		m.id(w)
	}
	for _, f := range d.feeds {
		if err := b.replayFeed(f); err != nil {
			return err
		}
	}
	all := append(append([]*models.Unit(nil), d.units...), d.sums...)
	sort.Slice(all, func(i, j int) bool { return all[i].ID < all[j].ID })
	for _, u := range all {
		var err error
		if u.Start < 0 {
			err = m.addSummaryUnit(u)
		} else {
			err = m.addUnit(u)
		}
		if err != nil {
			return err
		}
	}
	for _, o := range d.ops {
		m.G.Apply(o)
	}
	for _, p := range d.purges {
		m.applyPurge(p)
	}
	m.open, b.dirty = d.state.Open, d.state.Dirty
	if m.nToks != d.state.NToks || m.nUnits != d.state.NUnits || b.nBlock != d.state.NBlocks || b.lastKey != d.state.LastKey {
		return fmt.Errorf("store: replay ends at %d words / %d units / %d blocks, the delta says %d / %d / %d", m.nToks, m.nUnits, b.nBlock, d.state.NToks, d.state.NUnits, d.state.NBlocks)
	}
	x.rec.vocabFrom, x.rec.unitsFrom, x.rec.last = m.voc.n(), m.nUnits, d.state
	return nil
}

var errCkpt = errors.New("store: structure checkpoint is damaged")

// ---- the checkpoint (sstate.bin) ----

const ckptMagic = "SST3"

// encodeCkpt writes the state a restore cannot derive: the per-word counters, the segmenter's rolling state (ring, signal, bigram table) and the words
// and blocks of the open unit.
func (x *index) encodeCkpt() []byte {
	m := x.bi.M
	s := m.seg
	var e enc
	e.raw([]byte(ckptMagic))
	e.uv(intconv.To[uint64](m.voc.n()))
	e.uv(intconv.To[uint64](m.nToks))
	e.uv(intconv.To[uint64](m.nUnits))
	e.uv(intconv.To[uint64](x.bi.nBlock))
	e.uv(x.bi.lastKey)
	c := m.counters(x.bi)
	e.uv(intconv.To[uint64](c.Open))
	if c.Dirty {
		e.u8(1)
	} else {
		e.u8(0)
	}
	for _, v := range m.cnt {
		e.uv(uint64(v))
	}
	for _, v := range m.df {
		e.uv(uint64(intconv.Wrap[uint32](v)))
	}
	// segmenter: the rings and the running statistics
	e.uv(intconv.To[uint64](s.r.N))
	e.uv(uint64(len(s.r.vecs)))
	for _, f := range s.r.vecs {
		e.f32(f)
	}
	e.uv(uint64(len(s.r.sur)))
	for _, f := range s.r.sur {
		e.f32(f)
	}
	e.uv(uint64(len(s.sig)))
	for _, f := range s.sig {
		e.u64le(math.Float64bits(f))
	}
	for _, v := range s.nl {
		if v {
			e.u8(1)
		} else {
			e.u8(0)
		}
	}
	e.u64le(math.Float64bits(s.mean))
	e.u64le(math.Float64bits(s.m2))
	e.u64le(math.Float64bits(s.cnt))
	e.sv(int64(s.last))
	e.uv(uint64(s.tot))
	e.uv(uint64(s.prv))
	e.uv(intconv.To[uint64](s.bi.n))
	s.bi.each(func(k uint64, v uint32) {
		e.u64le(k)
		e.uv(uint64(v))
	})
	// the open unit
	e.uv(uint64(len(m.buf)))
	for _, w := range m.buf {
		e.uv(uint64(w))
	}
	e.uv(uint64(len(m.blks)))
	for _, b := range m.blks {
		e.uv(b.key)
		e.uv(intconv.Wrap[uint64](b.start))
		e.uv(intconv.Wrap[uint64](b.end))
	}
	e.uv(uint64(len(m.sumUnits)))
	for _, s := range m.sumUnits {
		e.uv(intconv.Wrap[uint64](s))
	}
	return e.b
}

// decodeCkpt restores the counters and the segmenter state onto a structure whose words are loaded.
func (x *index) decodeCkpt(b []byte) error {
	m := x.bi.M
	s := m.seg
	if len(b) < 4 || string(b[:4]) != ckptMagic {
		return errCkpt
	}
	d := newDec(b[4:])
	nWords, nToks, nUnits, nBlocks := d.int(), d.int(), d.int(), d.int()
	lastKey := d.uv()
	if d.err != nil || nWords != m.voc.n() {
		return fmt.Errorf("%w: %d words in the checkpoint, %d loaded", errCkpt, nWords, m.voc.n())
	}
	var c structCounters
	c.Open = d.int()
	c.Dirty = d.u8() == 1
	for i := range m.cnt {
		m.cnt[i] = d.u32()
	}
	for i := range m.df {
		m.df[i] = d.tok()
	}
	s.r.N = d.int()
	if n := d.int(); n != len(s.r.vecs) {
		return fmt.Errorf("%w: segmenter ring has %d floats, want %d", errCkpt, n, len(s.r.vecs))
	}
	for i := range s.r.vecs {
		s.r.vecs[i] = d.f32()
	}
	if n := d.int(); n != len(s.r.sur) {
		return errCkpt
	}
	for i := range s.r.sur {
		s.r.sur[i] = d.f32()
	}
	if n := d.int(); n != len(s.sig) {
		return errCkpt
	}
	for i := range s.sig {
		s.sig[i] = math.Float64frombits(d.u64le())
	}
	for i := range s.nl {
		s.nl[i] = d.u8() == 1
	}
	s.mean = math.Float64frombits(d.u64le())
	s.m2 = math.Float64frombits(d.u64le())
	s.cnt = math.Float64frombits(d.u64le())
	s.last = int(d.sv())
	s.tot = d.u32()
	s.prv = d.u32()
	s.bi = newBigramTable(s.bi.cap)
	for n := d.int(); n > 0 && d.err == nil; n-- {
		k := d.u64le()
		v := d.u32()
		s.bi.put(k+1, v)
	}
	if n := d.int(); n >= 0 && n <= len(b) {
		m.buf = make([]uint32, n)
		for i := range m.buf {
			m.buf[i] = d.u32()
		}
	}
	if n := d.int(); n >= 0 && n <= len(b) {
		m.blks = make([]blkSpan, n)
		for i := range m.blks {
			m.blks[i] = blkSpan{d.uv(), d.int(), d.int()}
		}
	}
	if n := d.int(); n >= 0 && n <= len(b) {
		m.sumUnits = make([]int32, n)
		for i := range m.sumUnits {
			m.sumUnits[i] = d.i32()
		}
	}
	if d.err != nil {
		return d.err
	}
	m.nToks, m.nUnits, m.sealed, x.bi.nBlock, x.bi.lastKey = nToks, nUnits, nUnits, nBlocks, lastKey
	m.open, x.bi.dirty = c.Open, c.Dirty
	x.rec.vocabFrom, x.rec.unitsFrom = m.voc.n(), m.nUnits
	x.rec.last = m.counters(x.bi)
	return nil
}
