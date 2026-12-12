package caller

import (
	"math"
	"sort"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// retrieve.go: the candidates of a question (ex brain/memory_endless_turn.go mergeCandidates, memory_endless_struct.go, memory_endless_recall.go hops).
//
// The emergent structure of every visible scope (store.Structure behind the Snapshot of its Memory) cuts content-driven units out of the stream, learns
// untyped weighted edges between them and answers a question by similarity + lexical seeds expanded by spreading activation. The blocks of the activated
// units are candidates next to the BM25 candidates of the lexical store; the lists are fused by reciprocal rank. Nothing in the structure is typed: the same
// code serves code, documents, histories and chat.

// Recall is the outcome of one retrieval: the ranked candidates and what the presentation of the turn needs again.
type Recall struct {
	Results  []models.Result
	QTokens  []int32             // the question
	QText    string              // the question as text
	Cards    string              // the exact aggregates the question asks for (ask.go), "" = none
	Lex      map[models.Ref]bool // the top-3 lexical hits of every scope
	Anchored bool                // W14: the question holds a specific word (in at most ln(blocks) blocks) that a visible store contains
	Unknown  float64             // W14: the share of the question's idf mass that sits on words no visible store contains (unknown.go)
}

// Retrieve puts the lexical (BM25) candidates of all visible scopes together with the structure candidates and caps the list at AdmitK: the words of the
// question find the blocks that mention its subject, the structure adds semantic neighbours.
func (c *Caller) Retrieve(v View, qtoks []int32) *Recall {
	rc := &Recall{QTokens: qtoks, Lex: map[models.Ref]bool{}}
	lexK := c.Cfg.AdmitK * 2 / 3
	gl, us := v.Ctx.LexSearch(qtoks, lexK)
	var glR, usR []models.Ref
	for _, h := range gl {
		glR = append(glR, h.Ref)
	}
	for _, h := range us {
		usR = append(usR, h.Ref)
	}
	// the groups the user acts as (membership is re-checked here, every turn)
	type gside struct {
		g    *store.Memory
		hits []models.LexHit
		refs []models.Ref
	}
	var gs []gside
	for _, g := range v.GroupSides() {
		x := gside{g: g, hits: lexSearch(g, qtoks, lexK)}
		for _, h := range x.hits {
			x.refs = append(x.refs, h.Ref)
		}
		gs = append(gs, x)
	}
	for _, refs := range [][]models.Ref{glR, usR} {
		for i, r := range refs {
			if i < 3 {
				rc.Lex[r] = true
			}
		}
	}
	for _, x := range gs {
		for i, r := range x.refs {
			if i < 3 {
				rc.Lex[r] = true
			}
		}
	}
	rc.QText = c.text(qtoks)
	rc.Unknown, rc.Anchored = c.unknownShare(v, rc.QText)
	rc.Cards = c.QuestionCards(v, rc.QText)
	if c.Cfg.Struct {
		q := rc.QText
		var sg, su []models.Ref
		if g := v.GlobalIndex(); g != nil {
			sg = structQuery(g, q, lexK)
		}
		if u := v.UserIndex(); u != nil {
			su = structQuery(u, q, lexK)
		}
		glR, usR = FuseRRF(10, glR, sg), FuseRRF(10, usR, su)
		for i := range gs {
			gs[i].refs = FuseRRF(10, gs[i].refs, structQuery(gs[i].g, q, lexK))
		}
	}
	if c.Cfg.Hops > 0 && len(usR) > 0 {
		// second hop: the best fact of the user's own history names the subject (the drug, the project) the global scope is asked about
		var hops [][]models.Ref
		for _, win := range c.hopWindows(v, rc, usR) {
			win, linked := entityTokens(v, win)
			if !linked {
				continue // the excerpt names nothing the global scope knows: no second hop from it
			}
			g2, _ := v.Ctx.LexSearch(win, lexK)
			var hop []models.Ref
			for _, h := range g2 {
				hop = append(hop, h.Ref)
			}
			if c.Cfg.Struct && v.GlobalIndex() != nil {
				hop = FuseRRF(10, hop, structQuery(v.GlobalIndex(), c.text(win), lexK))
			}
			hops = append(hops, hop)
		}
		if len(hops) > 0 {
			// the entity named in the user's own history is the subject of the question: its monographs come first, in front of whatever the
			// question's generic words matched
			all := FuseRRF(10, append(hops, hops[0])...)
			first := all
			if len(first) > 3 {
				first = first[:3]
			}
			glR = append(append([]models.Ref(nil), first...), glR...)
		}
	}
	// the scope whose best lexical hit covers more of the question goes first (global monograph vs. the user's own history vs. a
	// group's documents); ties go to the more specific scope
	type side struct {
		refs  []models.Ref
		kind  models.Kind
		pid   string
		level int
		cov   float64
	}
	sides := []side{{refs: glR, kind: models.Global}}
	if len(gl) > 0 {
		sides[0].cov = coverage(v.Mem.Global(), qtoks, gl[0].Score)
	}
	for i, x := range gs {
		s := side{refs: x.refs, kind: models.Group, pid: x.g.PID, level: 1 + i}
		if len(x.hits) > 0 {
			s.cov = coverage(x.g, qtoks, x.hits[0].Score)
		}
		sides = append(sides, s)
	}
	us0 := side{refs: usR, kind: models.User, pid: store.PersonID(v.User), level: 1 + len(gs)}
	if len(us) > 0 && v.Ctx.UserScope() != nil {
		us0.cov = coverage(v.UserMem, qtoks, us[0].Score)
	}
	sides = append(sides, us0)
	sort.SliceStable(sides, func(i, j int) bool {
		if sides[i].cov != sides[j].cov {
			return sides[i].cov > sides[j].cov
		}
		return sides[i].level > sides[j].level
	})
	longest := 0
	for _, s := range sides {
		longest = max(longest, len(s.refs))
	}
	seen := map[models.Ref]bool{}
	for i := 0; i < longest; i++ { // interleave by rank so no scope starves
		for _, s := range sides {
			if i < len(s.refs) && !seen[s.refs[i]] && len(rc.Results) < c.Cfg.AdmitK {
				seen[s.refs[i]] = true
				rc.Results = append(rc.Results, models.Result{Ref: s.refs[i], Kind: s.kind, Principal: s.pid, Level: s.level})
			}
		}
	}
	return rc
}

// Relevant gates the notes block (W14: never for a question about a name the store has not seen, see unknown.go): retrieved text is put in front of the question only when the question names something the store contains (one of the best
// candidates is also a top-3 lexical hit, or a summary/orientation was asked for). A question about something else gets no notes, so the model is not
// distracted into "the notes do not say".
func (c *Caller) Relevant(rc *Recall) bool {
	if rc.Unknown > UnknownMax && !rc.Anchored && rc.Cards == "" {
		return false // W14: the question is about a name the store has never seen: no excerpt can be its evidence, however well the generic words match
	}
	if c.Cfg.RecallSummaries > 0 || c.Cfg.Orientation > 0 || rc.Cards != "" {
		return true
	}
	for i, r := range rc.Results {
		if i >= c.Cfg.RecallText+2 {
			break
		}
		if rc.Lex[r.Ref] {
			return true
		}
	}
	return false
}

// lexSearch and coverage are the lexical reads of one principal's store through a short-lived view.
func lexSearch(pm *store.Memory, q []int32, k int) []models.LexHit {
	sn := pm.LexView()
	defer sn.Close()
	return sn.LexSearch(q, k)
}

func coverage(pm *store.Memory, q []int32, best float64) float64 {
	sn := pm.LexView()
	defer sn.Close()
	return sn.LexCoverage(q, best)
}

// structQuery returns the blocks of the structure candidates of one principal for the question text.
func structQuery(pm *store.Memory, q string, k int) []models.Ref {
	sn := pm.ReadView()
	defer sn.Close()
	return sn.QueryRefs(q, k)
}

// FuseRRF fuses ranked lists by reciprocal rank.
func FuseRRF(k float64, lists ...[]models.Ref) []models.Ref {
	sc := map[models.Ref]float64{}
	for _, l := range lists {
		for i, r := range l {
			sc[r] += 1 / (k + float64(i))
		}
	}
	out := make([]models.Ref, 0, len(sc))
	for r := range sc {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return sc[out[i]] > sc[out[j]] || sc[out[i]] == sc[out[j]] && out[i] < out[j] })
	return out
}

// hopWindows returns the excerpts the second hop starts from: the best user candidate by the question's words, and -- when it is another
// one -- the excerpt among the best eight whose tokens carry the most idf of the GLOBAL scope's vocabulary (an entity link between the two
// scopes from token statistics alone: a drug name, a project name). Both are followed; the fusion keeps the first one in front.
func (c *Caller) hopWindows(v View, rc *Recall, usR []models.Ref) [][]int32 {
	if len(usR) == 0 {
		return nil
	}
	first := c.Excerpt(v, rc, models.Result{Ref: usR[0], Kind: models.User}, nil)
	out := [][]int32{first}
	g := v.Mem.Global().LexView()
	defer g.Close()
	var best []int32
	bestScore := 0.0
	for i, ref := range usR {
		if i == 0 {
			continue
		}
		if i >= 8 {
			break
		}
		win := c.Excerpt(v, rc, models.Result{Ref: ref, Kind: models.User}, nil)
		seen := map[int32]bool{}
		score := 0.0
		for _, t := range win {
			if seen[t] {
				continue
			}
			seen[t] = true
			if df, n := g.DocFreq(t); df > 0 && n > 0 && (n <= 20 || float64(df) <= 0.3*float64(n)) {
				score += math.Log(1 + float64(n-df)/float64(df))
			}
		}
		if score > bestScore {
			best, bestScore = win, score
		}
	}
	if best != nil {
		out = append(out, best)
	}
	return out
}

// entityTokens narrows an excerpt of the user's history to the tokens that name something: rare in the user's own history (they occur in at
// most three of its blocks) yet known to the global scope. The filler around a fact ("my doctor prescribed me ... for my") would otherwise
// dominate the second-hop query. An excerpt without such tokens is returned unchanged (linked=false).
func entityTokens(v View, win []int32) (tokens []int32, linked bool) {
	if v.Ctx == nil || v.Ctx.UserScope() == nil {
		return win, false
	}
	us, g := v.UserMem.LexView(), v.Mem.Global().LexView()
	defer us.Close()
	defer g.Close()
	var out []int32
	for _, t := range win {
		du, _ := us.DocFreq(t)
		dg, _ := g.DocFreq(t)
		if du <= 3 && dg > 0 {
			out = append(out, t)
		}
	}
	if len(out) == 0 {
		return win, false
	}
	return out, true
}
