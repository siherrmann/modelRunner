package store

import (
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/vec"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// overview.go (W3.5): what the hierarchy (Hier/mapview/unit_summary) did, from the unit graph. The groups of V1/V2.W3 were an incremental clustering of the
// unit centroids with a per-group centroid sum in RAM (one node per ~12 units, O(units) memory). Now:
//
//	communities  Louvain over the unit graph (gpuer/core/graph), computed on demand from the rows (disk + resident), cached per structure size. A community is a
//	             topic: the unit of the orientation map and of the summaries. Its size, its newest unit and its most central unit are what the orientation
//	             and the pending-summary logic need; the member lists are not stored.
//	summaries    unchanged in principle: the model summarises a community's most central units, the summary is a unit linked to them. A community is pending
//	             when it has SummaryMin units, its newest unit is StableT units old, and it has no summary or has doubled since its summary was written (the
//	             summary's unit id is the clock: the community units older than it are what it covered).
//	orientation  the provenance counters of the scope (overview_prov.go) and the topics: summary text or most central unit, largest communities first.
//
// Louvain levels are not used: one partition (the finest level), because a summary is only useful for a group small enough to be read in one prompt.

// commCache is the derived partition of the unit graph.
type commCache struct {
	nUnits int
	gen    int // graph generation (Maintenance edits) the partition was computed at
	label  []int32
	comms  []*community // largest first
	cover  map[int32]*coverInfo
}

type community struct {
	ID      int32
	Units   []int32   // real units, ascending
	Central int32     // the unit with the largest in-community degree
	deg     []float32 // per unit of Units: the summed weight of its edges inside the community
}

type coverInfo struct {
	sum     int32 // newest summary unit that summarises the community
	coverAt int   // units of the community older than that summary
}

// graphGen is bumped by every edit of the graph that does not come from ingest (Learn, summaries); it invalidates the cached communities.
func (b *blockIndex) bumpGen() { b.gen++ }

// communities returns the cached partition, recomputing it when the structure grew by an eighth or was edited.
func (b *blockIndex) communities() *commCache {
	m := b.M
	c := m.comm
	if c != nil && c.gen == b.gen && m.nUnits < c.nUnits+c.nUnits/8+16 && m.nUnits >= c.nUnits {
		return c
	}
	c = b.computeCommunities()
	m.comm = c
	return c
}

func (b *blockIndex) computeCommunities() *commCache {
	m := b.M
	c := &commCache{nUnits: m.nUnits, gen: b.gen, label: make([]int32, m.nUnits), cover: map[int32]*coverInfo{}}
	for i := range c.label {
		c.label[i] = -1
	}
	// the graph over the real units only, with dense node numbers: summary units (and purged ones) must not change the partition
	dense := make([]int32, m.nUnits)
	var back []int32
	isSum := map[int32]bool{}
	for _, s := range m.sumUnits {
		isSum[s] = true
	}
	for u := 0; u < m.nUnits; u++ {
		dense[u] = -1
		if _, dead := m.deadU[int32(u)]; !dead && !isSum[int32(u)] {
			dense[u] = intconv.To[int32](len(back))
			back = append(back, int32(u))
		}
	}
	w := m.G.Weights()
	bld := graph.NewBuilder(len(back))
	addRow := func(u int32, to []int32, x []float32, ch int) {
		if int(u) >= m.nUnits || dense[u] < 0 {
			return
		}
		for i, t := range to {
			if t == u || int(t) >= m.nUnits || dense[t] < 0 {
				continue
			}
			if s := w.Score(x[i*ch : (i+1)*ch]); s > 0 {
				bld.Add(dense[u], dense[t], s)
			}
		}
	}
	// sealed rows (newest run wins) except those the resident graph changed since, then the resident rows
	dirty := map[int32]bool{}
	for _, u := range m.G.Dirty() {
		dirty[u] = true
	}
	if m.disk != nil {
		_ = m.disk.eachRow(func(u int32, to []int32, x []float32) bool {
			if !dirty[u] {
				addRow(u, to, x, m.G.C())
			}
			return true
		})
	}
	dirtyIDs := m.G.Dirty()
	for _, u := range dirtyIDs {
		r := m.G.Row(u)
		addRow(u, r.To, r.X, r.C)
	}
	g := bld.Build()
	lab := make([]int32, len(back))
	if g.NNZ() == 0 {
		for i := range lab {
			lab[i] = int32(i)
		}
	} else {
		lab = graph.Louvain(g, 1, 1)[0]
	}
	groups := map[int32]*community{}
	for d, u := range back {
		l := lab[d]
		cm := groups[l]
		if cm == nil {
			cm = &community{ID: l}
			groups[l] = cm
		}
		cm.Units = append(cm.Units, u)
		c.label[u] = l
	}
	for _, cm := range groups {
		best, bd := int32(-1), float32(-1)
		cm.deg = make([]float32, len(cm.Units))
		for i, u := range cm.Units {
			ts, ws := g.Row(dense[u])
			var d float32
			for k, t := range ts {
				if lab[t] == cm.ID {
					d += ws[k]
				}
			}
			cm.deg[i] = d
			if d > bd {
				best, bd = u, d
			}
		}
		cm.Central = best
		c.comms = append(c.comms, cm)
	}
	sort.Slice(c.comms, func(i, j int) bool {
		if len(c.comms[i].Units) != len(c.comms[j].Units) {
			return len(c.comms[i].Units) > len(c.comms[j].Units)
		}
		return c.comms[i].Units[0] < c.comms[j].Units[0]
	})
	for i, cm := range c.comms {
		c.comms[i].ID = int32(i)
		for _, u := range cm.Units {
			c.label[u] = int32(i)
		}
	}
	// which community does a summary cover?
	for _, s := range m.sumUnits {
		if _, dead := m.deadU[s]; dead {
			continue
		}
		votes := map[int32]int{}
		r := m.G.Row(s)
		for _, t := range r.To {
			if int(t) < len(c.label) && c.label[t] >= 0 {
				votes[c.label[t]]++
			}
		}
		best, bv := int32(-1), 0
		for l, v := range votes {
			if v > bv || v == bv && l < best {
				best, bv = l, v
			}
		}
		if best < 0 || bv*2 < r.Len() {
			continue
		}
		cm := c.comms[best]
		n := sort.Search(len(cm.Units), func(i int) bool { return cm.Units[i] >= s })
		if cv := c.cover[best]; cv == nil || s > cv.sum {
			c.cover[best] = &coverInfo{sum: s, coverAt: n}
		}
	}
	return c
}

// pending lists the communities waiting for a summary, largest first.
func (b *blockIndex) pending() []*community {
	m := b.M
	c := b.communities()
	var out []*community
	for _, cm := range c.comms {
		n := len(cm.Units)
		if n < m.cfg.SummaryMin || m.nUnits-1-int(cm.Units[n-1]) < m.cfg.StableT {
			continue
		}
		if cv := c.cover[cm.ID]; cv != nil && n < 2*max(cv.coverAt, 1) {
			continue
		}
		out = append(out, cm)
	}
	return out
}

// pendingSummaries is the number of communities ready for a summary (idle-time work left).
func (b *blockIndex) pendingSummaries() int { return len(b.pending()) }

// members picks the units a summary of the community is written from: the MaxGroup most central ones, in stream order.
func (b *blockIndex) members(cm *community) []int32 {
	if len(cm.Units) <= b.M.cfg.MaxGroup {
		return append([]int32(nil), cm.Units...)
	}
	idx := make([]int, len(cm.Units))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool { return cm.deg[idx[i]] > cm.deg[idx[j]] })
	us := make([]int32, 0, b.M.cfg.MaxGroup)
	for _, i := range idx[:b.M.cfg.MaxGroup] {
		us = append(us, cm.Units[i])
	}
	sort.Slice(us, func(i, j int) bool { return us[i] < us[j] })
	return us
}

// Summarizer writes a summary of member texts (injectable; the engine backs it with the model).
type Summarizer interface {
	Summarize(parts []string) (string, error)
}

// runSummaries lets the injectable summariser (the model itself in the engine) write summaries of the pending communities as ordinary units (no tag: a
// summary is text in the same stream, linked to its members by edges). It returns the new records so the caller can persist them. At most max summaries
// are written per call (idle-time work).
func (b *blockIndex) runSummaries(s Summarizer, max int) ([]models.SummaryRec, error) {
	m := b.M
	var out []models.SummaryRec
	for _, cm := range b.pending() {
		if len(out) >= max {
			break
		}
		mem := b.members(cm)
		parts := make([]string, 0, len(mem))
		for _, u := range mem {
			if t := m.UnitText(u); t != "" {
				parts = append(parts, t)
			}
		}
		if len(parts) == 0 {
			continue
		}
		txt, err := s.Summarize(parts)
		if err != nil {
			return out, err
		}
		id := b.addSummaryUnit(txt, mem)
		out = append(out, b.recOf(id))
	}
	return out, nil
}

// addSummaryUnit creates the summary unit of the text, linked to its member units (the ref channel carries the weight WSum).
func (b *blockIndex) addSummaryUnit(txt string, members []int32) int32 {
	m := b.M
	qv, _ := m.QueryVec(txt)
	if vec.Norm(qv) == 0 {
		qv = make([]float32, m.emb.Dim())
		for _, u := range members {
			if mu, ok := m.Unit(u); ok {
				vec.Axpy(1, mu.Cent, qv)
			}
		}
		if nr := vec.Norm(qv); nr > 0 {
			for i := range qv {
				qv[i] /= nr
			}
		}
	}
	u := &models.Unit{ID: intconv.To[int32](m.nUnits), Start: -1, End: -1, Text: txt, Cent: qv}
	m.install(u)
	m.sumUnits = append(m.sumUnits, u.ID)
	for _, mem := range members {
		m.G.Add(u.ID, mem, chRef, m.cfg.WSum/float32(m.cfg.Aff.Hand[chRef]))
	}
	b.bumpGen()
	return u.ID
}

// recOf is the storable record of a summary unit: its text and the blocks of the units it is linked to.
func (b *blockIndex) recOf(id int32) models.SummaryRec {
	m := b.M
	u, _ := m.Unit(id)
	rec := models.SummaryRec{}
	if u != nil {
		rec.Text = u.Text
	}
	seen := map[uint64]bool{}
	for _, to := range m.G.Row(id).To {
		mu, ok := m.Unit(to)
		if !ok || mu.Start < 0 {
			continue
		}
		for _, k := range mu.Blocks {
			if !seen[k] {
				seen[k] = true
				rec.Members = append(rec.Members, k)
			}
		}
	}
	sort.Slice(rec.Members, func(i, j int) bool { return rec.Members[i] < rec.Members[j] })
	return rec
}

// addSummary restores a stored summary: a unit holding the text, linked to the units of its member blocks.
func (b *blockIndex) addSummary(rec models.SummaryRec) {
	b.addSummaryUnit(rec.Text, b.units(rec.Members))
}

// summaries returns the summary texts the query activates (best first, at most k), with the keys of their member blocks.
func (b *blockIndex) summaries(q string, k int) []models.SummaryRec {
	var out []models.SummaryRec
	for _, h := range b.retrieveN(q, 64+8*k) {
		if u, ok := b.M.Unit(h.ID); ok && u.Start < 0 {
			out = append(out, b.recOf(h.ID))
			if len(out) >= k {
				break
			}
		}
	}
	return out
}

// orientation returns the compact mental map for the hot context: the topics of the structure (communities, largest first), one line each: the summary
// of the community if it has one, else the text of its most central unit. The caller adds the provenance lines (Snapshot.Orientation).
func (b *blockIndex) orientation(maxWords, perEntry int) []models.MapEntry {
	m := b.M
	c := b.communities()
	var out []models.MapEntry
	used := 0
	for _, cm := range c.comms {
		uid := cm.Central
		if cv := c.cover[cm.ID]; cv != nil {
			uid = cv.sum
		}
		if uid < 0 {
			continue
		}
		f := strings.Fields(m.UnitText(uid))
		if len(f) > perEntry {
			f = f[:perEntry]
		}
		if len(f) == 0 {
			continue
		}
		if used+len(f) > maxWords {
			break
		}
		used += len(f)
		out = append(out, models.MapEntry{Kind: models.MapTopic, Node: cm.ID, Level: 1, Unit: uid, Size: len(cm.Units), Text: strings.Join(f, " ")})
	}
	return out
}

// Communities returns the communities of the unit graph (the topics of the structure): the ids of the real units of each, largest community first. It is a
// derived view for evaluation tools; the structure itself uses the cached partition of its block index.
func (m *Structure) Communities() [][]int32 {
	c := (&blockIndex{M: m}).computeCommunities()
	out := make([][]int32, len(c.comms))
	for i, cm := range c.comms {
		out[i] = cm.Units
	}
	return out
}
