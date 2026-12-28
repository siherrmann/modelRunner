package store

import (
	"encoding/json"
	"fmt"
	"maps"
	"path/filepath"
	"slices"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_runs.go: the files of a content run and how they are read. A run is a directory runs/<id>/ written by Seal (cs_seal.go) or Compact:
//
//	blocks.{pages,map,top}   page set (gpuer/storage/page.Writer, 64 KiB pages, CRC32C per page): node = block id - minBlock, record = tokens as uvarints
//	meta.run                 block id -> n, level, version, pos0, hash, source          (head: agg.Sum of the tokens)
//	refs.run                 (block, source, version) -> {}    dedup re-writes: references added after the block's creation
//	dead.run                 block id -> epoch                 tombstones recorded in the run's epoch range
//	prov.run                 (epoch, i) -> provenance record   the write history (never dropped)
//	post.run                 term -> postings (block id delta, tf) of the blocks of this run
//	src.run                  source id -> source name
//	stream.run               (epoch, i) -> stream event        the endless stream of a personal principal (stream.go)
//	struct files             words.run units.{...} edges.run urare.run ublk.run udead.run sstate.bin   (struct.go: the structure of V2.W3.5, no word stream, no hierarchy)
//
// All sorted runs are lsm run files (CRC32C per block/index/head/footer). A run is complete when lsm Builder.Seal has fsynced all files and moved the
// directory; it counts when a manifest edit names it.
const (
	fBlocks = "blocks" // page set prefix
	fMeta   = "meta.run"
	fRefs   = "refs.run"
	fDead   = "dead.run"
	fProv   = "prov.run"
	fPost   = "post.run"
	fSrc    = "src.run"
	fStream = "stream.run"
)

// openRunSet opens the bookkeeping of a run (files are opened lazily).
func openRunSet(cs *contentStore, r lsm.Run) (*runSet, error) {
	rs := &runSet{run: r, dir: cs.ls.RunDir(r.ID), files: map[string]*lsm.RunReader{}, fhs: map[string]lsm.File{}, pg: map[string]*page.Reader{}}
	if len(r.Meta) > 0 {
		if err := json.Unmarshal(r.Meta, &rs.meta); err != nil {
			return nil, fmt.Errorf("store: run %d: bad meta: %w", r.ID, err)
		}
	}
	rs.cs = cs
	return rs, nil
}

func (r *runSet) has(name string) bool { return slices.Contains(r.run.Files, name) }

// sorted opens the lsm sorted run name (nil, nil if the run has no such file).
func (r *runSet) sorted(name string) (*lsm.RunReader, error) {
	if !r.has(name) {
		return nil, nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rr, ok := r.files[name]; ok {
		return rr, nil
	}
	f, err := r.cs.fs.Open(filepath.Join(r.dir, name))
	if err != nil {
		return nil, err
	}
	rr, err := lsm.OpenRun(f)
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("store: run %d %s: %w", r.run.ID, name, err)
	}
	if r.files == nil {
		_ = f.Close()
		return nil, models.ErrClosed
	}
	r.files[name], r.fhs[name] = rr, f
	return rr, nil
}

// pager opens the page set prefix (nil, nil if the run has none).
func (r *runSet) pager(prefix string) (*page.Reader, error) {
	if !r.has(prefix + ".top") {
		return nil, nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if p, ok := r.pg[prefix]; ok {
		return p, nil
	}
	p, err := page.OpenReader(filepath.Join(r.dir, prefix), false)
	if err != nil {
		return nil, fmt.Errorf("store: run %d %s: %w", r.run.ID, prefix, err)
	}
	if r.pg == nil {
		_ = p.Close()
		return nil, models.ErrClosed
	}
	r.pg[prefix] = p
	return p, nil
}

// each calls f for every entry of the sorted file name (skipping silently if the run has none).
func (r *runSet) each(name string, f func(k, v []byte) error) error {
	rr, err := r.sorted(name)
	if err != nil || rr == nil {
		return err
	}
	it := rr.Iter(nil)
	for {
		k, v, ok := it.Next()
		if !ok {
			return it.Err()
		}
		if err := f(k, v); err != nil {
			return err
		}
	}
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// resident tables

func encMeta(bi blockInfo) []byte {
	var e enc
	e.uv(uint64(bi.n))
	e.u8(bi.level)
	e.u8(bi.flags)
	e.uv(uint64(bi.ver))
	e.uv(bi.pos0)
	e.u64le(bi.src)
	e.u64le(bi.h1)
	e.u64le(bi.h2)
	return e.b
}

func decMeta(b []byte) (blockInfo, error) {
	d := newDec(b)
	var bi blockInfo
	bi.n = d.u16()
	bi.level = d.u8()
	bi.flags = d.u8()
	bi.ver = d.u32()
	bi.pos0 = d.uv()
	bi.src = d.u64le()
	bi.h1 = d.u64le()
	bi.h2 = d.u64le()
	return bi, d.err
}

// loadBase builds the resident tables from the runs of g (oldest first). It reads the small meta/refs/dead/src files only, never a token.
func (cs *contentStore) loadBase(g *gen) error {
	b := newBase()
	var maxID models.BlockID
	for _, r := range g.runs {
		maxID = max(maxID, models.BlockID(r.meta.MaxBlock))
	}
	b.maxID = maxID
	b.blk = make([]baseInfo, maxID+1)
	b.byHash = newHashIndex(intconv.To[int](maxID), func(id uint32) uint64 { return b.blk[id].h1 })
	// tombstones first: a dead block is not loaded at all
	for _, r := range g.runs {
		if err := r.each(fDead, func(k, v []byte) error {
			id := models.BlockID(unkey64(k))
			w := int(uint64(id) >> 6)
			for len(b.dead) <= w {
				b.dead = append(b.dead, 0)
			}
			b.dead[w] |= 1 << (uint64(id) & 63)
			return nil
		}); err != nil {
			return err
		}
	}
	for _, r := range g.runs {
		if err := r.each(fSrc, func(k, v []byte) error { b.srcName[unkey64(k)] = string(v); return nil }); err != nil {
			return err
		}
		if err := r.each(fMeta, func(k, v []byte) error {
			id := models.BlockID(unkey64(k))
			if b.isDead(id) || id > maxID {
				return nil
			}
			bi, err := decMeta(v)
			if err != nil {
				return err
			}
			b.blk[id] = bi.base()
			if bi.pos0 != 0 {
				b.pos[id] = bi.pos0
			}
			b.byHash.put(bi.h1, id)
			b.bySrc[bi.src] = append(b.bySrc[bi.src], mkSrc(id, bi.ver))
			b.nLive++
			b.tokens += int64(bi.n)
			return nil
		}); err != nil {
			return err
		}
	}
	for _, r := range g.runs {
		if err := r.each(fRefs, func(k, v []byte) error {
			id := models.BlockID(unkey64(k))
			if _, ok := b.info(id); !ok {
				return nil
			}
			src := unkey64(k[8:])
			ver := unkey32(k[16:])
			b.bySrc[src] = appendSrc(b.bySrc[src], mkSrc(id, ver))
			return nil
		}); err != nil {
			return err
		}
	}
	g.base = b
	return nil
}

// extend returns the base tables after the tail (x, dead) was sealed into a run. The receiver stays valid (readers pin it).
func (b *baseTables) extend(x *tailX, dead map[models.BlockID]models.Epoch, live, tokens int64, maxID models.BlockID) *baseTables {
	nb := &baseTables{
		blk:     make([]baseInfo, max(len(b.blk), intconv.To[int](maxID)+1)),
		pos:     maps.Clone(b.pos),
		dead:    slices.Clone(b.dead),
		bySrc:   make(map[uint64][]srcEntry, len(b.bySrc)+len(x.bySrc)),
		srcName: make(map[uint64]string, len(b.srcName)+len(x.srcName)),
		nLive:   live, tokens: tokens, maxID: max(b.maxID, maxID),
	}
	copy(nb.blk, b.blk)
	nb.byHash = b.byHash.clone(func(id uint32) uint64 { return nb.blk[id].h1 })
	for k, v := range b.bySrc {
		nb.bySrc[k] = slices.Clone(v)
	}
	for k, v := range b.srcName {
		nb.srcName[k] = v
	}
	for k, v := range x.srcName {
		nb.srcName[k] = v
	}
	setDead := func(id models.BlockID) {
		w := int(uint64(id) >> 6)
		for len(nb.dead) <= w {
			nb.dead = append(nb.dead, 0)
		}
		nb.dead[w] |= 1 << (uint64(id) & 63)
	}
	for id := range dead {
		if _, inTail := x.info[id]; inTail {
			continue
		}
		if bi, ok := b.info(id); ok {
			setDead(id)
			nb.blk[id] = baseInfo{}
			delete(nb.pos, id)
			nb.byHash.del(bi.h1, id)
		}
	}
	for _, id := range x.order {
		if _, d := dead[id]; d {
			continue
		}
		t := x.info[id]
		nb.blk[id] = t.blockInfo.base()
		if t.pos0 != 0 {
			nb.pos[id] = t.pos0
		}
		nb.byHash.put(t.h1, id)
		nb.bySrc[t.src] = append(nb.bySrc[t.src], mkSrc(id, t.ver))
	}
	for _, r := range x.refs {
		if _, d := dead[r.id]; d {
			continue
		}
		nb.bySrc[r.src] = appendSrc(nb.bySrc[r.src], mkSrc(r.id, r.ver))
	}
	return nb
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// writing sorted run files

// sortedOut writes one sorted run file of a Builder.
type sortedOut struct {
	cs   *contentStore
	path string
	f    lsm.File
	w    *lsm.RunWriter
	n    int64
}

func (cs *contentStore) newSorted(b *lsm.Builder, name string, blockBytes int) (*sortedOut, error) {
	f, err := b.Create(name)
	if err != nil {
		return nil, err
	}
	return &sortedOut{cs: cs, path: filepath.Join(b.Dir(), name), f: f, w: lsm.NewRunWriter(f, blockBytes)}, nil
}

func (s *sortedOut) add(k, v []byte) error { s.n++; return s.w.Add(k, v) }

// finish completes the file; an empty file is removed again (the run simply has no such file).
func (s *sortedOut) finish(head []byte) (int64, error) {
	if s.n == 0 {
		_ = s.f.Close()
		return 0, s.cs.fs.Remove(s.path)
	}
	if _, err := s.w.Finish(head); err != nil {
		_ = s.f.Close()
		return 0, err
	}
	return s.n, s.f.Close()
}

// ---- postings ----

func encPostings(ids []models.BlockID, tfs []uint16) []byte {
	var e enc
	var prev models.BlockID
	for i, id := range ids {
		e.uv(uint64(id - prev))
		e.uv(uint64(tfs[i]))
		prev = id
	}
	return e.b
}

// eachPosting decodes a postings value.
func eachPosting(v []byte, f func(id models.BlockID, tf uint16)) error {
	d := newDec(v)
	var id models.BlockID
	for !d.done() {
		id += models.BlockID(d.uv())
		tf := d.u16()
		if d.err != nil {
			return d.err
		}
		f(id, tf)
	}
	return d.err
}
