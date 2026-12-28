package store

import (
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cards_memory.go (W9): the cards of ONE principal -- the file next to the titles file, the lazily built CardIndex, the ingest hook that appends the card of a
// document, and the CardView a Snapshot hands to the read side (the index filtered by the liveness of the snapshot's content).

// cardState is the card file and the index of one Memory.
type cardState struct {
	mu      sync.Mutex
	ix      *CardIndex
	checked uint64 // the epoch at which every live source was seen to have a card
}

// cardFile is the file of the cards of the principal ("cards.dat", "global-cards.dat").
func (pm *Memory) cardFile() string {
	if pm.Dir == "" {
		return ""
	}
	return pm.File("cards.dat")
}

// cardIndex returns the index, reading the file at the first call.
func (pm *Memory) cardIndex() *CardIndex {
	pm.cards.mu.Lock()
	defer pm.cards.mu.Unlock()
	if pm.cards.ix == nil {
		ix := NewCardIndex()
		if p := pm.cardFile(); p != "" {
			_ = readCards(p, ix.Add)
		}
		pm.cards.ix = ix
	}
	return pm.cards.ix
}

// noteCard appends the card of an ingested document (the ingest hook). If the index is already built it is updated too; otherwise the card only goes to the
// file (the index is built from the file when the first overview question comes).
func (pm *Memory) noteCard(doc models.Document, blocks []*models.Block) {
	var tok int64
	for _, b := range blocks {
		tok += int64(b.N())
	}
	t := time.Now().UnixMilli()
	if m := doc.Meta["time"]; m != "" { // the real time of the document, when the ingest knows it (unix ms or RFC 3339)
		if v, err := strconv.ParseInt(m, 10, 64); err == nil {
			t = v
		} else if tt, err := time.Parse(time.RFC3339, m); err == nil {
			t = tt.UnixMilli()
		}
	}
	c := ExtractCard(doc.ID, doc.Version, doc.Text, tok, t)
	pm.cards.mu.Lock()
	defer pm.cards.mu.Unlock()
	if p := pm.cardFile(); p != "" {
		if f, err := os.OpenFile(p, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil { // #nosec G304 -- a file of the memory directory the caller opened
			_, _ = f.Write(encodeCard(c))
			_ = f.Close()
		}
	}
	if pm.cards.ix != nil {
		pm.cards.ix.Add(c)
	}
}

// sourceLive reports whether the source has a live block in the view.
func (v *csView) sourceLive(name string) bool {
	sid := sourceID(name)
	v.cs.mu.RLock()
	defer v.cs.mu.RUnlock()
	for _, l := range [][]srcEntry{v.g.base.bySrc[sid], v.g.tx.bySrc[sid]} {
		for _, e := range l {
			if _, ok := v.g.lookup(models.BlockID(e.id), v.epoch); ok {
				return true
			}
		}
	}
	return false
}

// CardView is the card index of a principal seen through a Snapshot: only the sources that are live in the snapshot's content count.
type CardView struct {
	ix   *CardIndex
	live func(string) bool
}

// NewCardView wraps an index; live (nil = all) tells which sources exist.
func NewCardView(ix *CardIndex, live func(string) bool) *CardView { return &CardView{ix, live} }

// Cards returns the card view of the snapshot's principal (nil when the principal has no content store).
func (s *Snapshot) Cards() *CardView {
	if s.pm == nil || s.v == nil {
		return nil
	}
	ix := s.pm.cardIndex()
	s.pm.repairCards(s.v)
	return &CardView{ix, s.v.sourceLive}
}

func (c *CardView) Dir(p string) (DirInfo, bool)          { return c.ix.Dir(p, c.live) }
func (c *CardView) ResolveDir(ref string) (string, bool)  { return c.ix.ResolveDir(ref) }
func (c *CardView) ResolveSource(ref string) []string     { return c.ix.ResolveSource(ref, c.live) }
func (c *CardView) Named(stem string, limit int) []string { return c.ix.Named(stem, c.live, limit) }
func (c *CardView) Out(p string) []DirRefCount            { return c.ix.Out(p, c.live) }
func (c *CardView) Where(term string, k int) []TermHit    { return c.ix.Where(term, c.live, k) }
func (c *CardView) Mentions(term string) []TermHit        { return c.ix.Mentions(term, c.live) }
func (c *CardView) TermDF(term string) int                { return c.ix.TermDF(term, c.live) }
func (c *CardView) Titles(q string, k int) []TitleHit     { return c.ix.Titles(q, c.live, k) }
func (c *CardView) Card(name string) (*SourceCard, bool)  { return c.ix.Card(name, c.live) }
func (c *CardView) Totals() Totals                        { return c.ix.Totals(c.live) }

// liveSources lists the names of the sources that have a live block in the view (the stream and the structure's own source are no documents).
func (v *csView) liveSources() []string {
	v.cs.mu.RLock()
	defer v.cs.mu.RUnlock()
	g := v.g
	name := func(id uint64) string {
		if n, ok := g.tx.srcName[id]; ok {
			return n
		}
		return g.base.srcName[id]
	}
	seen := map[uint64]bool{}
	var out []string
	check := func(m map[uint64][]srcEntry) {
		for id, es := range m {
			if seen[id] {
				continue
			}
			seen[id] = true
			n := name(id)
			if n == "" || n == structSource || n == streamSource {
				continue
			}
			for _, e := range es {
				if _, ok := g.lookup(models.BlockID(e.id), v.epoch); ok {
					out = append(out, n)
					break
				}
			}
		}
	}
	check(g.base.bySrc)
	check(g.tx.bySrc)
	return out
}

// repairBudget bounds the time one question spends on building missing cards.
const repairBudget = 3 * time.Second

// repairCards builds the cards of the live sources that have none -- the document whose ingest died between the store commit and the card append, or a store
// that was written before the cards existed -- from the stored blocks (the text is decoded from the tokens; bytes and lines are those of the decoded text, the
// per-chunk title header included). It runs when the epoch has moved since the last check and stops after repairBudget (the rest follows with the next question).
func (pm *Memory) repairCards(v *csView) {
	if pm.ms == nil || pm.ms.Text == nil {
		return
	}
	pm.cards.mu.Lock()
	if pm.cards.checked == uint64(v.epoch) && pm.cards.ix != nil {
		pm.cards.mu.Unlock()
		return
	}
	ix := pm.cards.ix
	pm.cards.mu.Unlock()
	var missing []string
	for _, n := range v.liveSources() {
		if _, ok := ix.Card(n, nil); !ok {
			missing = append(missing, n)
		}
	}
	sort.Strings(missing)
	t0 := time.Now()
	done := true
	for _, n := range missing {
		if time.Since(t0) > repairBudget {
			done = false
			break
		}
		var sb strings.Builder
		var tok int64
		var pc pageCache
		for _, id := range v.sourceBlocks(n, -1) {
			toks, err := v.tokensOf(id, &pc)
			if err != nil {
				continue
			}
			tok += int64(len(toks))
			sb.WriteString(pm.ms.Text(toks))
		}
		pc.release()
		c := ExtractCard(n, 0, sb.String(), tok, 0)
		pm.cards.mu.Lock()
		if p := pm.cardFile(); p != "" {
			if f, err := os.OpenFile(p, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil { // #nosec G304 -- a file of the memory directory the caller opened
				_, _ = f.Write(encodeCard(c))
				_ = f.Close()
			}
		}
		ix.Add(c)
		pm.cards.mu.Unlock()
	}
	if done {
		pm.cards.mu.Lock()
		pm.cards.checked = uint64(v.epoch)
		pm.cards.mu.Unlock()
	}
}
