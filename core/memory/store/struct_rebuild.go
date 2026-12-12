package store

import (
	"sort"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// struct_rebuild.go: the "derived artifacts" half of a revert. A rollback removes blocks with tombstones (the content stage); the structure that was
// built over them (words, units, edges) still carries their text: the words of the units, the centroids, the summaries written from them.
//
// W3.5: no rebuild. Before W3.5 the revert started a new structure generation and the next attach re-fed every live block (O(tokens)). Now the units that
// were built ONLY from removed blocks are purged in place (blockIndex.purge): they stop being candidates and hits at once (the hits were filtered by block
// liveness all along), the counters of their words are taken back, the words no unit contains any more lose their string, and the summaries that were
// written from a removed block go. The purge is a structure delta in the WAL; the seal that follows writes it as a run (udead.run + blanked words) and the
// compaction drops the records of the dead units from the unit pages, the postings and the vocabulary file, so the removed text is on no file any more.
//
// A unit that mixes removed and live blocks is purged as well (a part of its words IS the removed text); the live blocks it held are fed again afterwards
// (purge returns their keys), which gives them fresh units. The cost is O(units of the removed blocks), not O(tokens).

// purge removes the units that live only on removed blocks (and the summaries made from a removed block). alive reports the liveness of a block key;
// removed is the set of refs the revert removed. It returns the purge record (nil if nothing was purged) and the keys of the live blocks whose units were
// purged (to be fed again). The caller holds the index lock.
func (b *blockIndex) purge(removed map[models.Ref]bool, alive func(key uint64) bool) (*purgeRec, []uint64) {
	m := b.M
	gone := func(key uint64) bool { return removed[models.Ref(key)] || alive != nil && !alive(key) }
	cand := map[int32]struct{}{}
	for r := range removed {
		for _, u := range m.blockUnits(uint64(r)) {
			cand[u] = struct{}{}
		}
	}
	ids := make([]int32, 0, len(cand))
	for u := range cand {
		ids = append(ids, u)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	rec := &purgeRec{}
	dead := map[int32]bool{}
	refeed := map[uint64]bool{}
	for _, id := range ids {
		if _, d := m.deadU[id]; d {
			continue
		}
		u, ok := m.Unit(id)
		if !ok || u.Start < 0 {
			continue
		}
		any := false
		for _, k := range u.Blocks {
			if gone(k) {
				any = true
			}
		}
		if any {
			dead[id] = true
			rec.units = append(rec.units, purgedUnit{id: id, words: u.Words})
			for _, k := range u.Blocks {
				if !gone(k) {
					refeed[k] = true
				}
			}
		}
	}
	// summaries written from a removed block
	for _, s := range m.sumUnits {
		if _, d := m.deadU[s]; d {
			continue
		}
		hit := false
		for _, t := range m.G.Row(s).To {
			mu, ok := m.Unit(t)
			if dead[t] {
				hit = true
			}
			if ok && mu.Start >= 0 {
				for _, k := range mu.Blocks {
					if removed[models.Ref(k)] {
						hit = true
					}
				}
			}
			if hit {
				break
			}
		}
		if hit {
			dead[s] = true
			rec.units = append(rec.units, purgedUnit{id: s})
		}
	}
	if len(rec.units) == 0 {
		return nil, nil
	}
	sort.Slice(rec.units, func(i, j int) bool { return rec.units[i].id < rec.units[j].id })
	m.applyPurge(purgeRec{units: rec.units})
	for _, u := range rec.units { // no row points to a purged unit any more
		m.G.Remove(u.id)
	}
	seen := map[uint32]bool{}
	for _, u := range rec.units {
		for _, w := range u.words {
			if !seen[w] && int(w) < m.voc.n() && m.df[w] == 0 && m.cnt[w] == 0 && m.voc.word(w) != "" {
				seen[w] = true
				rec.blank = append(rec.blank, w)
			}
		}
	}
	sort.Slice(rec.blank, func(i, j int) bool { return rec.blank[i] < rec.blank[j] })
	m.applyPurge(purgeRec{blank: rec.blank})
	b.bumpGen()
	var again []uint64
	for k := range refeed {
		again = append(again, k)
	}
	sort.Slice(again, func(i, j int) bool { return again[i] < again[j] })
	return rec, again
}

// purgeStructure removes the structure built over the removed blocks of the scope, then seals and compacts, so that the removed text leaves the disk.
func (sc *Scope) purgeStructure(removed map[models.Ref]bool) ([]uint64, error) {
	if !sc.hasStructure() {
		return nil, nil
	}
	x, _, err := sc.structIndex()
	if err != nil {
		return nil, err
	}
	x.lockW()
	rec, refeed := x.bi.purge(removed, func(key uint64) bool { return sc.Live(models.Ref(key)) })
	if rec != nil {
		x.rec.purges = append(x.rec.purges, *rec)
		x.maint.Add(1)
	}
	err = x.persistLocked()
	x.unlockW()
	if err != nil {
		return nil, err
	}
	if _, err := sc.cs.compact(); err != nil { // seals first; the dead units' files leave the disk
		return nil, err
	}
	return refeed, nil
}

// hasStructure reports whether the scope has (or had) a persisted or loaded structure.
func (sc *Scope) hasStructure() bool {
	sc.imu.Lock()
	loaded := sc.idx != nil
	sc.imu.Unlock()
	if loaded {
		return true
	}
	cs := sc.cs
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	for _, r := range cs.cur.runs {
		if r.meta.HasStr {
			return true
		}
	}
	return cs.cur.tail.hasStruct
}

// scopeByNum finds an open scope by its number.
func (m *Manager) scopeByNum(num uint64) *Scope {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.global != nil && m.global.num == num {
		return m.global
	}
	for _, sc := range m.users {
		if sc.num == num {
			return sc
		}
	}
	return nil
}

// purgeStructuresAfterRevert purges the structure of every scope a rollback changed: the principal itself and the scopes that held promoted copies. It
// returns, per scope, the live blocks whose units were purged (they are to be fed again).
func (m *Manager) purgeStructuresAfterRevert(p *models.RollbackPlan) (map[*Scope][]models.Ref, error) {
	removed := p.RemovedSet()
	promoted := map[models.Ref]bool{}
	for _, r := range p.PromotedRefs {
		promoted[models.Ref(r)] = true
	}
	type job struct {
		sc *Scope
		rm map[models.Ref]bool
	}
	jobs := map[uint64]job{}
	if sc, err := m.principalScope(p.PID, false); err == nil {
		jobs[sc.num] = job{sc, removed}
	}
	for r := range promoted {
		if sc := m.scopeByNum(r.Scope()); sc != nil {
			if _, ok := jobs[sc.num]; !ok {
				jobs[sc.num] = job{sc, promoted}
			}
		}
	}
	nums := make([]uint64, 0, len(jobs))
	for n := range jobs {
		nums = append(nums, n)
	}
	sort.Slice(nums, func(i, j int) bool { return nums[i] < nums[j] })
	out := map[*Scope][]models.Ref{}
	for _, n := range nums {
		keys, err := jobs[n].sc.purgeStructure(jobs[n].rm)
		if err != nil {
			return nil, err
		}
		for _, k := range keys {
			out[jobs[n].sc] = append(out[jobs[n].sc], models.Ref(k))
		}
	}
	return out, nil
}
