package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_seal.go: Seal turns the tail into an immutable run. The order is the one the W4.3 crash test pins:
//
//  1. rotate the WAL (the next append starts a new segment, so the sealed tail is a set of whole segments)
//  2. write the run into tmp/<id>/ and Builder.Seal it (fsync of every file and directory, atomic move into runs/)
//  3. ONE manifest edit: add the run, set Epoch and Extra.WAL (the first WAL byte that is not in a run) - the commit point
//  4. only now Truncate the WAL (delete the segments before that position)
//
// A crash before 3 leaves the old manifest: the run is an orphan (deleted at the next open) and the replay re-applies the tail. A crash between 3 and 4
// leaves WAL segments that the replay skips by position. Seal runs under the writer lock; readers keep reading the old generation until the new one is
// published with one pointer swap.

// stage is called between the stages of Seal/Compact; it returns the error of the fault hook the crash tests set (nil without one).
func (cs *contentStore) stage(name string) error {
	if cs.hook != nil {
		return cs.hook(name)
	}
	return nil
}

// seal seals the tail (public form, takes the writer lock).
func (cs *contentStore) seal() error {
	cs.wmu.Lock()
	defer cs.wmu.Unlock()
	if err := cs.err(); err != nil {
		return err
	}
	return cs.sealLocked("explicit")
}

func (cs *contentStore) sealLocked(reason string) error {
	g := cs.cur
	if g.tail.agg.Batches == 0 && !(cs.st != nil && cs.st.pendingLocked()) {
		return nil
	}
	if cs.st != nil { // the structure index hands its pending delta to the WAL first, so that it is part of the run
		if err := cs.st.flushLocked(); err != nil {
			return err
		}
	}
	if g.tail.agg.Batches == 0 {
		return nil
	}
	t0 := time.Now()
	epoch := g.tail.Epoch
	walEnd := cs.lastEnd
	cs.wal.Rotate()
	if err := cs.stage("seal:begin"); err != nil {
		return err
	}
	b, err := cs.ls.NewRun()
	if err != nil {
		return err
	}
	meta, count, err := cs.writeRunFiles(g, b)
	if err != nil {
		b.Abandon()
		return fmt.Errorf("store: seal: %w", err)
	}
	if err := cs.stage("seal:files"); err != nil {
		b.Abandon()
		return err
	}
	mb, _ := json.Marshal(meta)
	run, err := b.Seal(lsm.Run{Level: 0, Lo: uint64(g.tail.agg.Lo), Hi: uint64(epoch), Count: count, Meta: mb})
	if err != nil {
		b.Abandon()
		return fmt.Errorf("store: seal: %w", err)
	}
	if err := cs.stage("seal:run"); err != nil {
		cs.ls.Discard(run.ID)
		return err
	}
	extra := g.extra
	extra.WAL = walEnd
	extra.TombstoneEpoch = epoch
	rs, err := openRunSet(cs, run)
	if err != nil {
		cs.ls.Discard(run.ID)
		return err
	}
	// The manifest edit and the swap of the generation happen under ONE state lock: a reader that takes (generation, lsm lease) under the read lock sees
	// a pair that belongs together, and the lease pins exactly the runs of the generation it got.
	cs.mu.Lock()
	man, err := cs.ls.Edit(func(m *lsm.Manifest) error {
		m.Runs = append(m.Runs, run)
		m.Epoch = uint64(epoch)
		return m.SetExtra(extra)
	})
	durable := true
	if err != nil {
		if errors.Is(err, lsm.ErrDurability) {
			durable = false // installed, but the final directory fsync failed: keep the WAL until a later seal
		} else {
			cs.mu.Unlock()
			rs.closeAll()
			cs.ls.Discard(run.ID)
			return fmt.Errorf("store: seal: %w", err)
		}
	}
	old := cs.cur
	ng := &gen{man: man, extra: extra, tail: NewTail(0), tx: newTailX()}
	ng.runs = append(append([]*runSet(nil), old.runs...), rs.retain())
	for _, r := range old.runs {
		r.retain()
	}
	ng.base = old.base.extend(old.tx, old.tail.dead, cs.nLive, cs.tokens, max(old.base.maxID, lastID(old.tx.nextID), lastID(cs.nextID)))
	ng.tail = NewTail(ng.vocabBase())
	ng.tail.Epoch = epoch
	ng.tx.nextID = old.tx.nextID
	cs.cur = ng
	cs.mu.Unlock()
	for _, r := range old.runs {
		r.release()
	}
	if err := cs.stage("seal:edit"); err != nil {
		return err
	}
	if cs.st != nil {
		cs.st.sealed(ng)
	}
	if durable {
		if _, err := cs.wal.Truncate(walEnd); err != nil {
			return fmt.Errorf("store: seal: truncate WAL: %w", err)
		}
	}
	cs.ls.GC()
	cs.lastSeal.Store(int64(time.Since(t0)))
	cs.seals.Add(1)
	if err := cs.stage("seal:done"); err != nil {
		return err
	}
	return cs.compactIfNeededLocked()
}

// writeRunFiles writes the files of the run for the tail of g into the builder directory.
func (cs *contentStore) writeRunFiles(g *gen, b *lsm.Builder) (runMeta, int64, error) {
	t, x := g.tail, g.tx
	meta := runMeta{MaxBlock: uint64(max(g.base.maxID, lastID(x.nextID), lastID(cs.nextID)))}
	// blocks created in this tail and killed in it are not written at all (exact deletion: their tokens never reach a run)
	var ids []models.BlockID
	for _, id := range x.order {
		if _, dead := t.Dead(id); !dead {
			ids = append(ids, id)
		}
	}
	isDeadHere := func(id models.BlockID) bool {
		_, d := t.Dead(id)
		return d && x.info[id].blockInfo.n != 0
	}
	if len(ids) > 0 {
		meta.MinBlock = uint64(ids[0])
		pw, err := page.NewWriter(filepath.Join(b.Dir(), fBlocks), page.WriterOptions{PageBytes: 64 << 10})
		if err != nil {
			return meta, 0, err
		}
		var rec enc
		for _, id := range ids {
			rec.b = rec.b[:0]
			for _, tok := range x.toks[id] {
				rec.uv(uint64(intconv.Wrap[uint32](tok)))
			}
			if _, err := pw.Add(intconv.To[int32](uint64(id)-meta.MinBlock), rec.b, nil); err != nil {
				pw.Abort()
				return meta, 0, err
			}
		}
		if err := pw.Close(); err != nil {
			pw.Abort()
			return meta, 0, err
		}
		// meta.run
		mo, err := cs.newSorted(b, fMeta, 0)
		if err != nil {
			return meta, 0, err
		}
		var tokens int64
		for _, id := range ids {
			bi := x.info[id].blockInfo
			tokens += int64(bi.n)
			if err := mo.add(key64(uint64(id)), encMeta(bi)); err != nil {
				return meta, 0, err
			}
		}
		meta.Blocks, meta.Tokens = int64(len(ids)), tokens
		if _, err := mo.finish(agg.Sum{}.Put(nil, tokens)); err != nil {
			return meta, 0, err
		}
	}
	// refs.run: references added to blocks (of this tail or of older runs) by dedup re-writes
	if len(x.refs) > 0 {
		type rk struct {
			id  models.BlockID
			src uint64
			ver uint32
		}
		seen := map[rk]bool{}
		var ks []rk
		for _, r := range x.refs {
			k := rk{r.id, r.src, r.ver}
			if !seen[k] && !isDeadHere(r.id) {
				seen[k] = true
				ks = append(ks, k)
			}
		}
		sort.Slice(ks, func(i, j int) bool {
			a, c := ks[i], ks[j]
			if a.id != c.id {
				return a.id < c.id
			}
			if a.src != c.src {
				return a.src < c.src
			}
			return a.ver < c.ver
		})
		ro, err := cs.newSorted(b, fRefs, 0)
		if err != nil {
			return meta, 0, err
		}
		for _, k := range ks {
			if err := ro.add(key64x64x32(uint64(k.id), k.src, k.ver), nil); err != nil {
				return meta, 0, err
			}
		}
		if _, err := ro.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// dead.run: tombstones of blocks that live in OLDER runs
	var dead []models.BlockID
	for id := range t.dead {
		if _, inTail := x.info[id]; !inTail {
			dead = append(dead, id)
		}
	}
	sort.Slice(dead, func(i, j int) bool { return dead[i] < dead[j] })
	if len(dead) > 0 {
		do, err := cs.newSorted(b, fDead, 0)
		if err != nil {
			return meta, 0, err
		}
		for _, id := range dead {
			var e enc
			e.uv(uint64(t.dead[id]))
			if err := do.add(key64(uint64(id)), e.b); err != nil {
				return meta, 0, err
			}
		}
		if _, err := do.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// prov.run
	if len(x.prov) > 0 {
		po, err := cs.newSorted(b, fProv, 0)
		if err != nil {
			return meta, 0, err
		}
		for _, p := range x.prov {
			if err := po.add(key64x32(uint64(p.epoch), p.i), encProvVal(p.rec)); err != nil {
				return meta, 0, err
			}
		}
		if _, err := po.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// post.run
	if len(t.lex) > 0 {
		terms := make([]int32, 0, len(t.lex))
		for term := range t.lex {
			terms = append(terms, term)
		}
		sort.Slice(terms, func(i, j int) bool { return intconv.Wrap[uint32](terms[i]) < intconv.Wrap[uint32](terms[j]) })
		po, err := cs.newSorted(b, fPost, 64<<10)
		if err != nil {
			return meta, 0, err
		}
		var pids []models.BlockID
		var ptf []uint16
		for _, term := range terms {
			pids, ptf = pids[:0], ptf[:0]
			for _, p := range t.lex[term] {
				if isDeadHere(p.Block) {
					continue
				}
				if _, d := t.Dead(p.Block); d {
					continue
				}
				pids = append(pids, p.Block)
				ptf = append(ptf, uint16(min(p.TF, math.MaxUint16)))
			}
			if len(pids) == 0 {
				continue
			}
			if err := po.add(key32(intconv.Wrap[uint32](term)), encPostings(pids, ptf)); err != nil {
				return meta, 0, err
			}
		}
		if _, err := po.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// src.run
	if len(x.srcName) > 0 {
		sids := make([]uint64, 0, len(x.srcName))
		for id := range x.srcName {
			sids = append(sids, id)
		}
		sort.Slice(sids, func(i, j int) bool { return sids[i] < sids[j] })
		so, err := cs.newSorted(b, fSrc, 0)
		if err != nil {
			return meta, 0, err
		}
		for _, id := range sids {
			if err := so.add(key64(id), []byte(x.srcName[id])); err != nil {
				return meta, 0, err
			}
		}
		if _, err := so.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// stream.run
	if len(x.stream) > 0 {
		so, err := cs.newSorted(b, fStream, 0)
		if err != nil {
			return meta, 0, err
		}
		for i := range x.stream {
			var e enc
			x.stream[i].put(&e)
			if err := so.add(key64x32(uint64(x.stream[i].epoch), x.stream[i].i), e.b); err != nil {
				return meta, 0, err
			}
		}
		if _, err := so.finish(nil); err != nil {
			return meta, 0, err
		}
	}
	// the structure files (struct.go)
	if err := cs.writeStructFiles(g, b, &meta); err != nil {
		return meta, 0, err
	}
	return meta, meta.Blocks, nil
}
