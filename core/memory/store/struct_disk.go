package store

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// struct_disk.go (W3.5): the read side of the sealed structure. A unitDisk is a view of the structure files of the runs of one pinned content view
// (csView): the unit pages (units.pg: one record per unit, head = models.HeadSpec monoids per page), the adjacency rows (edges.run), the rare-word
// postings (urare.run) and the block -> unit index (ublk.run). Nothing is loaded at open except the page heads (the run readers hold their block
// indexes); every read touches only the pages it needs. The sealed structure is therefore O(1) in RAM per unit.
//
// Unit record (units.pg), the centroid first so that a scan reads it at a fixed offset:
//
//	kind u8 | cent f32[dim] LE | birth uv | start sv | end sv | nrare uv, rare uv... | nwords uv, words uv... | nblocks uv, blocks uv... | text str
//
// Adjacency row (edges.run, key u32 BE unit id, newest run wins):
//
//	n uv | n x ( to uv | mask u8 | one f32 LE per set bit of mask, channel order )
//
// Postings (urare.run key u32 word id, ublk.run key u64 block key): unit ids ascending as uvarint deltas.

const (
	fURare = "urare.run"
	fUBlk  = "ublk.run"
	fUDead = "udead.run"
)

// ---- codecs ----

func encUnitRec(u *models.Unit, birth models.Epoch) []byte {
	var e enc
	kind := kindReal
	if u.Start < 0 {
		kind = kindSummary
	}
	e.u8(kind)
	for _, f := range u.Cent {
		e.f32(f)
	}
	e.uv(uint64(birth))
	e.sv(int64(u.Start))
	e.sv(int64(u.End))
	e.uv(uint64(len(u.Rare)))
	for _, r := range u.Rare {
		e.uv(uint64(r))
	}
	e.uv(uint64(len(u.Words)))
	for _, w := range u.Words {
		e.uv(uint64(w))
	}
	e.uv(uint64(len(u.Blocks)))
	for i, b := range u.Blocks {
		e.uv(b)
		e.uv(intconv.Wrap[uint64](u.BlockOff[i]))
	}
	e.str(u.Text)
	return e.b
}

func decUnitRec(id int32, b []byte, dim int) (*models.Unit, models.Epoch, error) {
	if len(b) < 1+4*dim {
		return nil, 0, errShort
	}
	u := &models.Unit{ID: id, Cent: make([]float32, dim)}
	for i := range u.Cent {
		u.Cent[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[1+4*i:]))
	}
	d := newDec(b[1+4*dim:])
	birth := models.Epoch(d.uv())
	u.Start, u.End = int(d.sv()), int(d.sv())
	if k := d.int(); k > 0 && k <= len(b) {
		u.Rare = make([]uint32, k)
		for i := range u.Rare {
			u.Rare[i] = d.u32()
		}
	}
	if k := d.int(); k > 0 && k <= len(b) {
		u.Words = make([]uint32, k)
		for i := range u.Words {
			u.Words[i] = d.u32()
		}
	}
	if k := d.int(); k > 0 && k <= len(b) {
		u.Blocks, u.BlockOff = make([]uint64, k), make([]int32, k)
		for i := range u.Blocks {
			u.Blocks[i] = d.uv()
			u.BlockOff[i] = d.i32()
		}
	}
	u.Text = d.str()
	if b[0] == kindSummary {
		u.Start, u.End = -1, -1
	}
	return u, birth, d.err
}

// encRow encodes an adjacency row (channels c, to/x as in affinity.Row).
func encRow(to []int32, x []float32, c int) []byte {
	var e enc
	e.uv(uint64(len(to)))
	for i, t := range to {
		e.uv(uint64(intconv.Wrap[uint32](t)))
		var mask byte
		for k := 0; k < c; k++ {
			if x[i*c+k] != 0 {
				mask |= 1 << k
			}
		}
		e.u8(mask)
		for k := 0; k < c; k++ {
			if mask>>k&1 == 1 {
				e.f32(x[i*c+k])
			}
		}
	}
	return e.b
}

func decRow(b []byte, c int) ([]int32, []float32, error) {
	d := newDec(b)
	n := d.int()
	if n < 0 || n > len(b) {
		return nil, nil, errShort
	}
	to := make([]int32, n)
	x := make([]float32, n*c)
	for i := range to {
		to[i] = d.tok()
		mask := d.u8()
		for k := 0; k < c; k++ {
			if mask>>k&1 == 1 {
				x[i*c+k] = d.f32()
			}
		}
	}
	return to, x, d.err
}

// encIDs / decIDs: ascending unit ids as uvarint deltas.
func encIDs(ids []int32) []byte {
	var e enc
	prev := int32(0)
	for _, id := range ids {
		e.uv(intconv.Wrap[uint64](id - prev))
		prev = id
	}
	return e.b
}

func decIDs(b []byte, out []int32) []int32 {
	d := newDec(b)
	prev := int32(0)
	for !d.done() {
		prev += d.i32()
		if d.err != nil {
			break
		}
		out = append(out, prev)
	}
	return out
}

// ---- the view ----

type diskRun struct {
	rs     *runSet
	pr     *page.Reader
	lo, hi int64 // unit ids [lo, hi) of the page set
}

type pageCent struct {
	dir []float32 // normalised mean of the page's unit centroids (nil: empty page)
}

// unitDisk is a read view of the structure files below one pinned csView. Safe for concurrent reads.
type unitDisk struct {
	cs   *contentStore
	v    *csView
	runs []*diskRun // the page sets, ascending unit ids
	str  []*runSet  // every run with structure files, oldest first
	dim  int
	spec models.HeadSpec

	pcMu  sync.Mutex
	pcent [][]pageCent // per run, per page (lazily)
	npg   int
}

// newUnitDisk opens the structure files of the runs of the (pinned) view.
func newUnitDisk(cs *contentStore, v *csView) (*unitDisk, error) {
	d := &unitDisk{cs: cs, v: v, dim: cs.o.Format.Dim, spec: models.DefaultHeadSpec()}
	d.spec.Dim = d.dim
	for _, r := range v.runs {
		if !r.meta.HasStr {
			continue
		}
		d.str = append(d.str, r)
		pr, err := r.pager(fUnits)
		if err != nil {
			return nil, err
		}
		if pr == nil {
			continue
		}
		d.runs = append(d.runs, &diskRun{rs: r, pr: pr, lo: r.meta.MinUnit, hi: r.meta.MinUnit + pr.Nodes})
		d.npg += int(pr.Pages)
	}
	sort.SliceStable(d.runs, func(i, j int) bool { return d.runs[i].lo < d.runs[j].lo })
	return d, nil
}

func (d *unitDisk) close() {
	if d != nil && d.v != nil {
		d.v.release()
	}
}

// pages is the number of unit pages.
func (d *unitDisk) pages() int { return d.npg }

func (d *unitDisk) runOf(id int32) *diskRun {
	i := sort.Search(len(d.runs), func(i int) bool { return d.runs[i].hi > int64(id) })
	if i < len(d.runs) && d.runs[i].lo <= int64(id) {
		return d.runs[i]
	}
	return nil
}

var errNoUnit = errors.New("store: no such unit")

// UnitPageReads counts the unit pages the sealed structure read (the tests require that opening a store reads none).
var UnitPageReads atomic.Int64

// unit reads the unit record of id.
func (d *unitDisk) unit(id int32) (*models.Unit, error) {
	r := d.runOf(id)
	if r == nil {
		return nil, errNoUnit
	}
	buf := pageBufs.Get().(*[]byte)
	defer pageBufs.Put(buf)
	UnitPageReads.Add(1)
	rec, err := r.pr.Get(intconv.To[int32](int64(id)-r.lo), *buf)
	if err != nil {
		return nil, fmt.Errorf("%w: %d (%v)", errNoUnit, id, err)
	}
	u, _, err := decUnitRec(id, rec, d.dim)
	return u, err
}

// eachRecord visits the records of one page (the buffer is the caller's).
func eachRecord(b []byte, f func(node int32, rec []byte) bool) {
	cnt := int(binary.LittleEndian.Uint16(b))
	for k := 0; k < cnt; k++ {
		e := 2 + k*12
		node := int32(binary.LittleEndian.Uint32(b[e:]))
		off := int(binary.LittleEndian.Uint32(b[e+4:]))
		n := int(binary.LittleEndian.Uint32(b[e+8:]))
		if !f(node, b[off:off+n]) {
			return
		}
	}
}

// eachUnit visits all unit records in id order.
func (d *unitDisk) eachUnit(f func(u *models.Unit) bool) error {
	buf := pageBufs.Get().(*[]byte)
	defer pageBufs.Put(buf)
	for _, r := range d.runs {
		for p := 0; int64(p) < r.pr.Pages; p++ {
			UnitPageReads.Add(1)
			if err := r.pr.ReadPageChecked(p, *buf); err != nil {
				return err
			}
			var ferr error
			cont := true
			eachRecord(*buf, func(node int32, rec []byte) bool {
				u, _, err := decUnitRec(intconv.To[int32](r.lo+int64(node)), rec, d.dim)
				if err != nil {
					ferr = err
					return false
				}
				cont = f(u)
				return cont
			})
			if ferr != nil {
				return ferr
			}
			if !cont {
				return nil
			}
		}
	}
	return nil
}

// pageCents returns the normalised head centroids of the pages of run i.
func (d *unitDisk) pageCents() [][]pageCent {
	d.pcMu.Lock()
	defer d.pcMu.Unlock()
	if d.pcent != nil {
		return d.pcent
	}
	d.pcent = make([][]pageCent, len(d.runs))
	for i, r := range d.runs {
		d.pcent[i] = make([]pageCent, r.pr.Pages)
		for p := 0; int64(p) < r.pr.Pages; p++ {
			h, _, err := d.spec.Decode(r.pr.Head(p))
			if err != nil || h.Cent.N == 0 {
				continue
			}
			dir := append([]float32(nil), h.Cent.Sum...)
			if nr := vec.Norm(dir); nr > 0 {
				for k := range dir {
					dir[k] /= nr
				}
				d.pcent[i][p] = pageCent{dir}
			}
		}
	}
	return d.pcent
}

type pageRef struct{ run, page int }

// pageScore is the similarity of a vector to the head centroid of a unit page.
type pageScore struct {
	ref pageRef
	s   float32
}

// pageScores returns the similarity of v to the head centroid of every unit page (-2 for an empty head).
func (d *unitDisk) pageScores(v []float32) []pageScore {
	pc := d.pageCents()
	all := make([]pageScore, 0, d.npg)
	for i := range d.runs {
		for p := range pc[i] {
			s := float32(-2)
			if pc[i][p].dir != nil {
				s = vec.DotSeq(v, pc[i][p].dir)
			}
			all = append(all, pageScore{pageRef{i, p}, s})
		}
	}
	return all
}

// lastPage is the newest unit page.
func (d *unitDisk) lastPage() (pageRef, bool) {
	if len(d.runs) == 0 {
		return pageRef{}, false
	}
	i := len(d.runs) - 1
	return pageRef{i, int(d.runs[i].pr.Pages) - 1}, true
}

// eachCent calls f for the centroid of every unit of the pages in sel (nil: all pages). f must not keep cent.
func (d *unitDisk) eachCent(sel map[pageRef]struct{}, f func(id int32, kind byte, cent []float32)) {
	buf := pageBufs.Get().(*[]byte)
	defer pageBufs.Put(buf)
	cent := make([]float32, d.dim)
	for i, r := range d.runs {
		for p := 0; int64(p) < r.pr.Pages; p++ {
			if sel != nil {
				if _, ok := sel[pageRef{i, p}]; !ok {
					continue
				}
			}
			UnitPageReads.Add(1)
			if err := r.pr.ReadPageChecked(p, *buf); err != nil {
				continue // a damaged page costs its units, not the query
			}
			eachRecord(*buf, func(node int32, rec []byte) bool {
				if len(rec) < 1+4*d.dim {
					return true
				}
				for k := range cent {
					cent[k] = math.Float32frombits(binary.LittleEndian.Uint32(rec[1+4*k:]))
				}
				f(intconv.To[int32](r.lo+int64(node)), rec[0], cent)
				return true
			})
		}
	}
}

// ---- rows, postings ----

// LoadRow implements affinity.Backing: the newest run that has a row of u.
func (d *unitDisk) LoadRow(u int32) ([]int32, []float32, bool) {
	key := key32(intconv.Wrap[uint32](u))
	for i := len(d.str) - 1; i >= 0; i-- {
		rr, err := d.str[i].sorted(fEdges)
		if err != nil || rr == nil {
			continue
		}
		v, ok, err := rr.Get(key)
		if err != nil || !ok {
			continue
		}
		to, x, err := decRow(v, models.AffChannels)
		if err != nil {
			continue
		}
		return to, x, true
	}
	return nil, nil, false
}

// rareUnits returns the units that list the word as rare, ascending.
func (d *unitDisk) rareUnits(word uint32) []int32 {
	key := key32(word)
	var out []int32
	for _, r := range d.str {
		rr, err := r.sorted(fURare)
		if err != nil || rr == nil {
			continue
		}
		if v, ok, err := rr.Get(key); err == nil && ok {
			out = decIDs(v, out)
		}
	}
	return out
}

// blockUnits returns the units that hold words of the block, ascending.
func (d *unitDisk) blockUnits(bk uint64) []int32 {
	key := key64(bk)
	var out []int32
	for _, r := range d.str {
		rr, err := r.sorted(fUBlk)
		if err != nil || rr == nil {
			continue
		}
		if v, ok, err := rr.Get(key); err == nil && ok {
			out = decIDs(v, out)
		}
	}
	// a block's units may be spread over several runs: ids ascend over the runs, so the concatenation is sorted; duplicates cannot occur
	return out
}

func (d *unitDisk) hasBlock(bk uint64) bool {
	key := key64(bk)
	for _, r := range d.str {
		rr, err := r.sorted(fUBlk)
		if err != nil || rr == nil {
			continue
		}
		if _, ok, err := rr.Get(key); err == nil && ok {
			return true
		}
	}
	return false
}

// eachRow visits the newest stored row of every unit that has one (ascending within a run, newest run first); f returns false to stop.
func (d *unitDisk) eachRow(f func(u int32, to []int32, x []float32) bool) error {
	seen := map[int32]struct{}{}
	for i := len(d.str) - 1; i >= 0; i-- {
		rr, err := d.str[i].sorted(fEdges)
		if err != nil {
			return err
		}
		if rr == nil {
			continue
		}
		it := rr.Iter(nil)
		for {
			k, v, ok := it.Next()
			if !ok {
				break
			}
			u := intconv.Wrap[int32](unkey32(k))
			if _, dup := seen[u]; dup {
				continue
			}
			seen[u] = struct{}{}
			to, x, err := decRow(v, models.AffChannels)
			if err != nil {
				return err
			}
			if !f(u, to, x) {
				return nil
			}
		}
		if err := it.Err(); err != nil {
			return err
		}
	}
	return nil
}

// head merges the heads of all unit pages (the aggregate of the whole sealed structure).
func (d *unitDisk) head() (models.Head, error) {
	acc := d.spec.Identity()
	for _, r := range d.runs {
		for p := 0; int64(p) < r.pr.Pages; p++ {
			h, _, err := d.spec.Decode(r.pr.Head(p))
			if err != nil {
				return acc, fmt.Errorf("store: run %d unit page %d head: %w", r.rs.run.ID, p, err)
			}
			d.spec.Merge(&acc, h)
		}
	}
	return acc, nil
}
