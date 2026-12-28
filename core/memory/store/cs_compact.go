package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sort"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_compact.go: Compact merges runs (k-way, oldest first) into ONE run and drops what tombstones killed: the blocks (tokens, meta, postings) of the merged
// runs disappear from the disk, which is what "exact deletion" means for store/2. The new run replaces the old ones in ONE conditional manifest edit
// (lsm.Replace: all inputs must still be current, else ErrConflict and nothing changes), so a crash leaves either the old runs or the new one.
//
//	policy   CompactRuns (4) runs of one level -> one run of the next level, cascading (compactIfNeededLocked, after every seal)
//	explicit Scope.Compact / the content stage of a rollback: seal the tail, then merge ALL runs (also a single run that holds dead blocks)
//
// Not merged away: provenance (the history is never dropped). A full merge drops the units a revert purged (udead.run) from the unit pages, postings and vocabulary (struct.go).

// mergeOpts runs one lsm merge of the sorted files `name` of the inputs into the builder. Returns the entries written (0: no file).
func (cs *contentStore) mergeFile(b *lsm.Builder, name string, set []*runSet, o lsm.MergeOptions) (int64, error) {
	var ins []*lsm.RunReader
	for _, r := range set {
		rr, err := r.sorted(name)
		if err != nil {
			return 0, err
		}
		if rr != nil {
			ins = append(ins, rr)
		}
	}
	if len(ins) == 0 {
		return 0, nil
	}
	f, err := b.Create(name)
	if err != nil {
		return 0, err
	}
	info, err := lsm.MergeRuns(f, ins, o)
	if err != nil {
		_ = f.Close()
		return 0, fmt.Errorf("merge %s: %w", name, err)
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	if info.Count == 0 {
		return 0, cs.fs.Remove(joinPath(b.Dir(), name))
	}
	return info.Count, nil
}

func newestWins(key, older, newer []byte) ([]byte, bool, error) { return newer, true, nil }

// compactIfNeededLocked merges CompactRuns runs of a level into one run of the next level while some level is full (wmu held).
func (cs *contentStore) compactIfNeededLocked() error {
	if cs.o.CompactRuns < 0 {
		return nil
	}
	for {
		g := cs.cur
		var pick []*runSet
		level := 0
		for l := 0; l < 16 && pick == nil; l++ {
			var at []*runSet
			for _, r := range g.runs {
				if r.run.Level == l {
					at = append(at, r)
				}
			}
			if len(at) >= cs.o.CompactRuns {
				pick, level = at[:cs.o.CompactRuns], l
			}
		}
		if pick == nil {
			return nil
		}
		if _, err := cs.mergeLocked(pick, level+1); err != nil {
			if errors.Is(err, lsm.ErrConflict) {
				return nil
			}
			return err
		}
	}
}

// compact seals the tail and merges all runs into one (when there is anything to merge or to drop).
func (cs *contentStore) compact() (models.CompactStats, error) {
	cs.wmu.Lock()
	defer cs.wmu.Unlock()
	if err := cs.err(); err != nil {
		return models.CompactStats{}, err
	}
	if err := cs.sealLocked("compact"); err != nil {
		return models.CompactStats{}, err
	}
	g := cs.cur
	hasDead := false
	for _, r := range g.runs {
		if r.has(fDead) || r.has(fUDead) && !r.meta.UDeadDone { // tombstones (blocks, units) to apply
			hasDead = true
		}
	}
	if len(g.runs) < 2 && !hasDead {
		return models.CompactStats{}, nil
	}
	level := 1
	for _, r := range g.runs {
		level = max(level, r.run.Level+1)
	}
	return cs.mergeLocked(slices.Clone(g.runs), level)
}

// mergeLocked merges the runs of set (a contiguous, epoch-ordered part of the manifest) into one run of the given level.
func (cs *contentStore) mergeLocked(set []*runSet, level int) (models.CompactStats, error) {
	var st models.CompactStats
	g := cs.cur
	base := g.base
	for _, r := range set {
		st.BytesBefore += r.run.Bytes
	}
	full := len(set) == len(g.runs)
	// the block id range the merged runs own: (MaxBlock of the run before the set, MaxBlock of the last run of the set]
	var loID models.BlockID // exclusive
	for i, r := range g.runs {
		if r == set[0] && i > 0 {
			loID = models.BlockID(g.runs[i-1].meta.MaxBlock)
		}
	}
	hiID := models.BlockID(set[len(set)-1].meta.MaxBlock)
	live := func(id models.BlockID) bool { _, ok := base.info(id); return ok && !base.isDead(id) }

	b, err := cs.ls.NewRun()
	if err != nil {
		return st, err
	}
	meta := runMeta{MaxBlock: uint64(hiID)}
	fail := func(err error) (models.CompactStats, error) {
		b.Abandon()
		return st, fmt.Errorf("store: compact: %w", err)
	}

	// blocks.pg: the live blocks in id order (runs are id-ordered, so the concatenation is sorted)
	type ent struct {
		rs *runSet
		id models.BlockID
	}
	var ents []ent
	for _, r := range set {
		if err := r.each(fMeta, func(k, v []byte) error {
			id := models.BlockID(unkey64(k))
			if live(id) {
				ents = append(ents, ent{r, id})
			} else {
				st.Dropped++
			}
			return nil
		}); err != nil {
			return fail(err)
		}
	}
	if len(ents) > 0 {
		meta.MinBlock = uint64(ents[0].id)
		pw, err := page.NewWriter(joinPath(b.Dir(), fBlocks), page.WriterOptions{PageBytes: 64 << 10})
		if err != nil {
			return fail(err)
		}
		v := &csView{cs: cs, g: g}
		var pc pageCache
		for _, e := range ents {
			toks, err := v.runTokensIn(e.rs, e.id, &pc)
			if err != nil {
				pc.release()
				pw.Abort()
				return fail(err)
			}
			var rec enc
			for _, t := range toks {
				rec.uv(uint64(intconv.Wrap[uint32](t)))
			}
			if _, err := pw.Add(intconv.To[int32](uint64(e.id)-meta.MinBlock), rec.b, nil); err != nil {
				pc.release()
				pw.Abort()
				return fail(err)
			}
		}
		pc.release()
		if err := pw.Close(); err != nil {
			pw.Abort()
			return fail(err)
		}
	}
	if err := cs.stage("compact:blocks"); err != nil {
		b.Abandon()
		return st, err
	}
	// meta.run: live entries; the head (agg.Sum of the tokens) is recomputed from the output
	var tokens int64
	n, err := cs.mergeFile(b, fMeta, set, lsm.MergeOptions{
		Value: newestWins,
		Map: func(k, v []byte) ([]byte, bool, error) {
			return v, live(models.BlockID(unkey64(k))), nil
		},
		Fold: func(acc, k, v []byte) ([]byte, error) {
			bi, err := decMeta(v)
			if err != nil {
				return nil, err
			}
			tokens += int64(bi.n)
			return agg.Sum{}.Put(nil, tokens), nil
		},
	})
	if err != nil {
		return fail(err)
	}
	meta.Blocks, meta.Tokens = n, tokens
	// refs.run: references of live blocks
	if _, err := cs.mergeFile(b, fRefs, set, lsm.MergeOptions{Value: newestWins,
		Map: func(k, v []byte) ([]byte, bool, error) { return v, live(models.BlockID(unkey64(k))), nil }}); err != nil {
		return fail(err)
	}
	// dead.run: a full merge removed the data of every dead block; a partial one keeps the tombstones of blocks outside its id range
	if !full {
		if _, err := cs.mergeFile(b, fDead, set, lsm.MergeOptions{Value: newestWins,
			Map: func(k, v []byte) ([]byte, bool, error) {
				id := models.BlockID(unkey64(k))
				return v, id <= loID || id > hiID, nil
			}}); err != nil {
			return fail(err)
		}
	}
	for _, name := range []string{fProv, fSrc, fStream} {
		if _, err := cs.mergeFile(b, name, set, lsm.MergeOptions{Value: newestWins}); err != nil {
			return fail(err)
		}
	}
	// post.run: the postings of the inputs concatenated per term, minus the dead blocks
	if _, err := cs.mergeFile(b, fPost, set, lsm.MergeOptions{BlockBytes: 64 << 10,
		Value: func(k, older, newer []byte) ([]byte, bool, error) {
			var ids []models.BlockID
			var tfs []uint16
			for _, v := range [][]byte{older, newer} {
				if err := eachPosting(v, func(id models.BlockID, tf uint16) { ids = append(ids, id); tfs = append(tfs, tf) }); err != nil {
					return nil, false, err
				}
			}
			idx := make([]int, len(ids))
			for i := range idx {
				idx[i] = i
			}
			sort.SliceStable(idx, func(i, j int) bool { return ids[idx[i]] < ids[idx[j]] })
			sid, stf := make([]models.BlockID, len(ids)), make([]uint16, len(ids))
			for i, j := range idx {
				sid[i], stf[i] = ids[j], tfs[j]
			}
			return encPostings(sid, stf), true, nil
		},
		Map: func(k, v []byte) ([]byte, bool, error) {
			var ids []models.BlockID
			var tfs []uint16
			if err := eachPosting(v, func(id models.BlockID, tf uint16) {
				if live(id) {
					ids = append(ids, id)
					tfs = append(tfs, tf)
				}
			}); err != nil {
				return nil, false, err
			}
			if len(ids) == 0 {
				return nil, false, nil
			}
			return encPostings(ids, tfs), true, nil
		}}); err != nil {
		return fail(err)
	}
	if err := cs.mergeStructFiles(g, b, set, &meta, full); err != nil {
		return fail(err)
	}
	if err := cs.stage("compact:files"); err != nil {
		b.Abandon()
		return st, err
	}
	lo, hi := set[0].run.Lo, set[0].run.Hi
	for _, r := range set {
		lo, hi = min(lo, r.run.Lo), max(hi, r.run.Hi)
	}
	mb, _ := json.Marshal(meta)
	run, err := b.Seal(lsm.Run{Level: level, Lo: lo, Hi: hi, Count: meta.Blocks, Meta: mb})
	if err != nil {
		return fail(err)
	}
	if err := cs.stage("compact:run"); err != nil {
		cs.ls.Discard(run.ID)
		return st, err
	}
	old := make([]uint64, len(set))
	for i, r := range set {
		old[i] = r.run.ID
	}
	rs, err := openRunSet(cs, run)
	if err != nil {
		cs.ls.Discard(run.ID)
		return st, err
	}
	// the conditional manifest edit and the swap of the generation are one critical section (see sealLocked)
	cs.mu.Lock()
	man, err := cs.ls.Replace(old, []lsm.Run{run}, nil)
	if err != nil && !errors.Is(err, lsm.ErrDurability) {
		cs.mu.Unlock()
		rs.closeAll()
		return st, err
	}
	cur := cs.cur
	ng := &gen{man: man, base: cur.base, tail: cur.tail, tx: cur.tx}
	ng.extra, _ = models.DecodeStoreExtra(man.Extra)
	inSet := map[*runSet]bool{}
	for _, r := range set {
		inSet[r] = true
	}
	placed := false
	for _, r := range cur.runs {
		if inSet[r] {
			if !placed {
				ng.runs = append(ng.runs, rs)
				placed = true
			}
			continue
		}
		ng.runs = append(ng.runs, r)
	}
	for _, r := range ng.runs {
		r.retain()
	}
	cs.cur = ng
	cs.mu.Unlock()
	for _, r := range cur.runs {
		r.release()
	}
	if cs.st != nil { // the structure reads the merged run from now on
		cs.st.compacted()
	}
	cs.ls.GC()
	st.Runs = len(set)
	st.BytesAfter = run.Bytes
	if err := cs.stage("compact:done"); err != nil {
		return st, err
	}
	return st, nil
}

// runTokensIn reads the tokens of block id from the given run.
func (v *csView) runTokensIn(rs *runSet, id models.BlockID, pc *pageCache) ([]int32, error) {
	save := v.g
	v.g = &gen{runs: []*runSet{rs}}
	defer func() { v.g = save }()
	return v.runTokens(id, pc)
}
