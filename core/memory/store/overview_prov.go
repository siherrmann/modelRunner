package store

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// overview_prov.go (W3.5): the exact provenance counters of a scope: per source (a document id / path, "stream") and, rolled up with the agg monoids, per
// directory. They are aggregates of the content store's resident tables (blocks of a source, their token counts): no unit, page or token is read, and the
// numbers are exact (the property tests compare them with a brute-force count over the raw blocks).
//
// Definition: a source's blocks are the distinct live blocks it references (a block that a dedup re-write gave to two sources counts for both); its tokens are
// the tokens of those blocks. A directory's counters are the Merge of the counters of the sources below it (sum of Sources, Blocks, Tokens).

// srcStat is the counters of one source.
type srcStat struct {
	ID     uint64
	Name   string
	Blocks int64
	Tokens int64
	Time   agg.Range // write times (unix ms) of the blocks the source created; empty if unknown
}

// sourceStats returns the counters of every source with at least one live block visible in the view, sorted by name.
func (v *csView) sourceStats() []srcStat {
	out := v.sourceCounts()
	v.stampTimes(out) // (takes the state lock itself: it must not be called under it, a pending writer would block the nested read lock)
	return out
}

// sourceCounts is the counter part of sourceStats, under the state read lock.
func (v *csView) sourceCounts() []srcStat {
	cs := v.cs
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	g := v.g
	names := func(id uint64) string {
		if n, ok := g.tx.srcName[id]; ok {
			return n
		}
		if n, ok := g.base.srcName[id]; ok {
			return n
		}
		return fmt.Sprintf("src-%016x", id)
	}
	ids := map[uint64]struct{}{}
	for id := range g.base.bySrc {
		ids[id] = struct{}{}
	}
	for id := range g.tx.bySrc {
		ids[id] = struct{}{}
	}
	var out []srcStat
	for id := range ids {
		seen := map[models.BlockID]struct{}{}
		st := srcStat{ID: id, Name: names(id)}
		count := func(es []srcEntry) {
			for _, e := range es {
				id := models.BlockID(e.id)
				if _, dup := seen[id]; dup {
					continue
				}
				seen[id] = struct{}{}
				if bi, ok := g.lookup(id, v.epoch); ok {
					st.Blocks++
					st.Tokens += int64(bi.n)
				}
			}
		}
		count(g.base.bySrc[id])
		count(g.tx.bySrc[id])
		if st.Blocks > 0 && st.Name != structSource {
			out = append(out, st)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// stampTimes folds the write time of every live block into the range of its primary source (one scan of the provenance log; the blocks a dedup re-write gave
// to another source belong to the source that created them).
func (v *csView) stampTimes(srcs []srcStat) {
	idx := make(map[uint64]int, len(srcs))
	for i := range srcs {
		srcs[i].Time = agg.MinMax{}.Identity()
		idx[srcs[i].ID] = i
	}
	_ = v.provScan(func(r models.ProvRec) bool {
		if r.Kind != models.ProvNew || r.TimeMs == 0 {
			return true
		}
		if bi, ok := v.lookup(r.Ref.Block()); ok {
			if i, ok := idx[bi.src]; ok {
				agg.MinMax{}.Observe(&srcs[i].Time, r.TimeMs)
			}
		}
		return true
	})
}

// provAgg is the head of a source or directory: three agg.Sum monoids and the agg.MinMax of the write times.
type provAgg struct {
	sources, blocks, tokens int64
	time                    agg.Range
}

func newProvAgg() *provAgg { return &provAgg{time: agg.MinMax{}.Identity()} }

func (a *provAgg) merge(b provAgg) {
	s := agg.Sum{}
	s.Merge(&a.sources, b.sources)
	s.Merge(&a.blocks, b.blocks)
	s.Merge(&a.tokens, b.tokens)
	agg.MinMax{}.Merge(&a.time, b.time)
}

// dirOf returns the ancestors of a source name from the innermost directory to the first path element ("a/b/c.go" -> "a/b", "a"); a name without a slash has
// none.
func dirOf(name string) []string {
	var out []string
	for {
		i := strings.LastIndexByte(name, '/')
		if i <= 0 {
			return out
		}
		name = name[:i]
		out = append(out, name)
	}
}

// OverviewOpts selects how much of the overview is computed.
type OverviewOpts struct {
	Depth     int // directories up to this many path elements deep (default 2)
	MaxDirs   int // directories returned, largest first (default 8)
	MaxTopics int // topics returned (default 8)
}

func (o *OverviewOpts) fill() {
	if o.Depth <= 0 {
		o.Depth = 2
	}
	if o.MaxDirs <= 0 {
		o.MaxDirs = 8
	}
	if o.MaxTopics <= 0 {
		o.MaxTopics = 8
	}
}

// dirStats rolls the source counters up into directories of at most depth path elements.
func dirStats(srcs []srcStat, depth int) []models.DirStat {
	acc := map[string]*provAgg{}
	for _, s := range srcs {
		h := provAgg{sources: 1, blocks: s.Blocks, tokens: s.Tokens, time: s.Time}
		for _, d := range dirOf(s.Name) {
			if strings.Count(d, "/")+1 > depth {
				continue
			}
			a := acc[d]
			if a == nil {
				a = newProvAgg()
				acc[d] = a
			}
			a.merge(h)
		}
	}
	out := make([]models.DirStat, 0, len(acc))
	for d, a := range acc {
		ds := models.DirStat{Path: d, Sources: int(a.sources), Blocks: a.blocks, Tokens: a.tokens}
		if !a.time.Empty() {
			ds.FirstMs, ds.LastMs = a.time.Min, a.time.Max
		}
		out = append(out, ds)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Tokens != out[j].Tokens {
			return out[i].Tokens > out[j].Tokens
		}
		return out[i].Path < out[j].Path
	})
	return out
}

// Overview answers "what is in this memory": the exact provenance counters (sources, directories) from the content aggregates and the topics of the
// structure. A principal without Scope has no provenance; without structure no topics.
func (s *Snapshot) Overview(o OverviewOpts) models.Overview {
	o.fill()
	ov := models.Overview{Epoch: s.epoch}
	if s.v != nil {
		srcs := s.v.sourceStats()
		ov.Sources = len(srcs)
		ov.Blocks, ov.Tokens = s.v.nLive, s.v.tokens
		all := newProvAgg()
		for _, st := range srcs {
			all.merge(provAgg{time: st.Time})
		}
		if !all.time.Empty() {
			ov.FirstMs, ov.LastMs = all.time.Min, all.time.Max
		}
		ov.Dirs = dirStats(srcs, o.Depth)
		if len(ov.Dirs) > o.MaxDirs {
			ov.Dirs = ov.Dirs[:o.MaxDirs]
		}
	}
	if b := s.lock(); b != nil {
		defer s.unlock()
		ov.Units = b.M.NumUnits()
		c := b.communities()
		ov.Pending = len(b.pending())
		ov.Summaries = len(b.M.sumUnits)
		for _, cm := range c.comms {
			if len(ov.Topics) >= o.MaxTopics {
				break
			}
			uid := cm.Central
			cv := c.cover[cm.ID]
			if cv != nil {
				uid = cv.sum
			}
			ov.Topics = append(ov.Topics, models.Topic{ID: cm.ID, Units: len(cm.Units), Text: b.M.UnitText(uid), Summary: cv != nil, Central: cm.Central})
		}
	}
	return ov
}

// provLines renders the provenance counters as orientation lines: the largest directories (at most 4, within a third of the word budget) once the scope
// has more than one source.
func provLines(srcs []srcStat, words int) []models.MapEntry {
	if len(srcs) < 2 {
		return nil
	}
	dirs := dirStats(srcs, 1)
	if len(dirs) == 0 || len(dirs) == 1 && dirs[0].Sources == len(srcs) {
		dirs = dirStats(srcs, 2)
	}
	var out []models.MapEntry
	used := 0
	for _, d := range dirs {
		if len(out) >= 4 {
			break
		}
		txt := fmt.Sprintf("%s/ - %d sources, %d blocks, %d tokens", d.Path, d.Sources, d.Blocks, d.Tokens)
		if d.FirstMs > 0 {
			from, to := time.UnixMilli(d.FirstMs).UTC().Format("2006-01-02"), time.UnixMilli(d.LastMs).UTC().Format("2006-01-02")
			if from == to {
				txt += ", written " + from
			} else {
				txt += ", written " + from + " to " + to
			}
		}
		n := len(strings.Fields(txt))
		if used+n > words/3 {
			break
		}
		used += n
		out = append(out, models.MapEntry{Kind: models.MapDir, Unit: -1, Size: d.Sources, Text: txt})
	}
	return out
}
