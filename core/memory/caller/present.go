package caller

import (
	"math"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// present.go: what the model sees of the memory (ex brain/memory_endless_recall.go, memory_endless_struct.go recallExtras/orientation, memory_endless_text_turn.go
// recallString): the excerpt window of a recalled block, the idf-weighted window search, the notes block, the mental map and the summaries.

// NoteHead and NoteTail frame the retrieved text in front of the question.
const (
	NoteHead = "Notes retrieved from your long-term memory (earlier conversation and reference documents):\n"
	NoteTail = "Use the notes only when they are relevant to the question, otherwise ignore them.\n\nQuestion: "
)

// Present is the final user message: the question, with the retrieved text in front of it when there is any.
func Present(recall, message string) string {
	if recall == "" {
		return message
	}
	return NoteHead + recall + NoteTail + message
}

// Excerpt cuts the part of a block that matches the question: the window of RecallWindow tokens with the highest sum of idf over the
// question's tokens (plus the first tokens of the block, which carry the title of a document chunk). Blocks without any overlap with
// the question (structure/summary candidates) give their first RecallWindow tokens. RecallWindow 0 returns the whole block.
func (c *Caller) Excerpt(v View, rc *Recall, r models.Result, toks []int32) []int32 {
	w := c.Cfg.RecallWindow
	userSide := false
	if r.Kind == models.Global {
		return toks // reference text is dense: the whole block (the stream blocks are mostly filler around one fact)
	}
	if r.Kind == models.User {
		ord, ok := v.Stream.Ord(r.Ref)
		if log := v.StreamLog(); ok && (ord+1)*models.StreamBlockTokens <= len(log) {
			// a fact can straddle a block boundary: the window is chosen over the block and its two stream neighbours
			toks, userSide = log[max(0, (ord-1)*models.StreamBlockTokens):min(len(log), (ord+2)*models.StreamBlockTokens)], true
		}
	}
	if w <= 0 || len(toks) <= w {
		return toks
	}
	sc := v.Mem.Global().Scope
	if r.Kind != models.Global && v.Ctx != nil { // the statistics of the scope the block belongs to (personal or group)
		if s, err := v.Ctx.ScopeOfRef(r.Ref); err == nil {
			sc = s
		} else if r.Kind == models.User && v.Ctx.UserScope() != nil {
			sc = v.Ctx.UserScope()
		}
	}
	q := IdfWeights(rc.QTokens, sc.DocFreq)
	bi, best := BestWindow(toks, q, w)
	if best <= 0 {
		return toks[:w]
	}
	const head = 16
	if bi > head && !userSide {
		return append(append([]int32(nil), toks[:head]...), toks[bi:bi+w]...)
	}
	return toks[:bi+w]
}

// BestWindow returns the start of the window of w tokens with the largest sum of the per-token weights q (and that sum). When several
// windows tie once they hold all the weighted tokens, the middle one is taken, so the tokens that follow the match are inside as well.
func BestWindow(toks []int32, q map[int32]float64, w int) (start int, best float64) {
	pre := make([]float64, len(toks)+1)
	for i, t := range toks {
		pre[i+1] = pre[i] + q[t]
	}
	best = -1.0
	for s := 0; s+w <= len(toks); s++ {
		if v := pre[s+w] - pre[s]; v > best {
			best = v
		}
	}
	lo, hi := -1, -1
	for s := 0; s+w <= len(toks); s++ {
		if pre[s+w]-pre[s] >= best*0.999 {
			if lo < 0 {
				lo = s
			}
			hi = s
		}
	}
	if lo >= 0 {
		start = (lo + hi) / 2
	}
	return start, best
}

// IdfWeights gives every question token its inverse document frequency in the scope (tokens in more than 30% of the blocks and tokens the
// scope has never seen weigh nothing).
func IdfWeights(qtoks []int32, docFreq func(int32) (df, n int)) map[int32]float64 {
	q := map[int32]float64{}
	for _, t := range qtoks {
		df, n := docFreq(t)
		if df == 0 || n == 0 {
			continue
		}
		if n > 20 && float64(df) > 0.3*float64(n) {
			continue
		}
		q[t] = math.Log(1 + float64(n-df)/float64(df))
	}
	return q
}

// Passage is one retrieved excerpt of a question: its text, the principal it came from and its retrieval value, the share of the idf mass of the question's
// words that the excerpt contains (0..1; 0 for a text that is not an excerpt of a block).
type Passage struct {
	Text      string
	Principal string
	Value     float64
	Result    models.Result // the block the excerpt was cut from (W11: the follow-up retrieval recognises passages it already shows)
}

// Evidence is the retrieved text of a question split into its units: Shared (the summaries and maps that precede every excerpt), the excerpts in rank order
// and Cards (the exact aggregates, which stand last, closest to the question). Notes joins them in the order the notes block shows them.
type Evidence struct {
	Shared   string
	Passages []Passage
	Cards    string
}

// Join renders the evidence as the text of the notes block: shared text, the excerpts, then the cards.
func (ev Evidence) Join() string {
	var sb strings.Builder
	sb.WriteString(ev.Shared)
	for _, p := range ev.Passages {
		writeExcerpt(&sb, p.Text)
	}
	if ev.Cards != "" {
		sb.WriteString(ev.Cards + "---\n")
	}
	return sb.String()
}

// With renders the notes block of ONE excerpt (index i) under the shared text and the cards.
func (ev Evidence) With(i int) string {
	var sb strings.Builder
	sb.WriteString(ev.Shared)
	writeExcerpt(&sb, ev.Passages[i].Text)
	if ev.Cards != "" {
		sb.WriteString(ev.Cards + "---\n")
	}
	return sb.String()
}

// Notes renders the best n candidates of a retrieval as the text of the notes block (the extras -- maps and summaries -- first), and the excerpts it
// shows with the principal each came from. hotOff is the stream offset where the hot turns start: blocks overlapping the hot region are visible in the
// prompt already and are skipped.
func (c *Caller) Notes(v View, rc *Recall, n, hotOff int) (string, []models.Note) {
	ev, notes := c.EvidenceOf(v, rc, n, hotOff)
	return ev.Join(), notes
}

// EvidenceOf is Notes with the units kept apart (see Evidence).
func (c *Caller) EvidenceOf(v View, rc *Recall, n, hotOff int) (Evidence, []models.Note) {
	var ev Evidence
	var notes []models.Note
	if ex := c.Extras(v, rc.QText); ex != "" {
		ev.Shared = ex
		notes = append(notes, models.Note{Text: strings.TrimSpace(ex), Principal: store.PersonID(v.User), Role: models.NoteShared}) // summaries and maps may mention the user's own content
	}
	var chosen []excerptCand
	for _, r := range rc.Results {
		if len(chosen) >= n {
			break
		}
		if cd, ok := c.candidateOf(v, rc, r, hotOff); ok {
			chosen = append(chosen, cd)
		}
	}
	for _, cd := range chosen {
		notes = append(notes, models.Note{Text: strings.TrimSpace(cd.text), Principal: cd.res.Principal, Role: models.NoteExcerpt, Value: cd.value})
		ev.Passages = append(ev.Passages, Passage{Text: cd.text, Principal: cd.res.Principal, Value: cd.value, Result: cd.res})
	}
	if rc.Cards != "" { // the exact facts stand last: closest to the question
		ev.Cards = rc.Cards
		notes = append(notes, models.Note{Text: strings.TrimSpace(rc.Cards), Principal: store.PersonID(v.User), Role: models.NoteCards})
	}
	return ev, notes
}

// excerptCand is one candidate excerpt of a retrieval: the result, the text the notes block shows, its retrieval value and its cost in tokens.
type excerptCand struct {
	res   models.Result
	text  string
	value float64
	cost  int
}

// candidateOf reads the excerpt of one result (false: the block is in the hot context already, unreadable or not decodable).
func (c *Caller) candidateOf(v View, rc *Recall, r models.Result, hotOff int) (excerptCand, bool) {
	ord, isStream := v.Stream.Ord(r.Ref)
	title, ctxLine := v.Mem.Titles.Of(r.Ref)
	if r.Kind == models.User && isStream && (ord+1)*models.StreamBlockTokens > hotOff {
		return excerptCand{}, false // already in the hot context
	}
	bt, ok := v.StreamBlockTokens(r)
	if !ok {
		blk, err := v.Ctx.ReadBlock(r.Ref)
		if err != nil {
			return excerptCand{}, false
		}
		bt = blk.Tokens
	}
	ex := c.Excerpt(v, rc, r, bt)
	s, err := c.Tok.Decode(ex)
	if err != nil {
		return excerptCand{}, false
	}
	if r.Kind != models.User && title != "" && !strings.HasPrefix(strings.TrimSpace(s), "["+title+"]") {
		s = "[" + title + "] " + ctxLine + s
	}
	return excerptCand{res: r, text: s, value: c.excerptValue(v, rc, r, ex), cost: len(ex)}, true
}

// excerptValue is the retrieval value of an excerpt: the share of the idf mass of the question's words (in the scope the block belongs to) that the
// excerpt contains, 0..1.
func (c *Caller) excerptValue(v View, rc *Recall, r models.Result, ex []int32) float64 {
	sc := v.Mem.Global().Scope
	if r.Kind != models.Global && v.Ctx != nil {
		if s, err := v.Ctx.ScopeOfRef(r.Ref); err == nil {
			sc = s
		} else if r.Kind == models.User && v.Ctx.UserScope() != nil {
			sc = v.Ctx.UserScope()
		}
	}
	q := IdfWeights(rc.QTokens, sc.DocFreq)
	var total, got float64
	for _, w := range q {
		total += w
	}
	if total <= 0 {
		return 0
	}
	seen := map[int32]bool{}
	for _, t := range ex {
		if w, ok := q[t]; ok && !seen[t] {
			seen[t] = true
			got += w
		}
	}
	return got / total
}

// Extras returns the text units that join the recalled blocks: the summaries the question (qtext) activates and, when Orientation is set, the mental
// map of the user's stream and of the global scope.
func (c *Caller) Extras(v View, qtext string) string {
	var sb strings.Builder
	if c.Cfg.Orientation > 0 {
		if u := v.UserIndex(); u != nil {
			if m := orientation(u, c.Cfg.Orientation, 14); m != "" {
				sb.WriteString("Map of your earlier conversation:\n" + m)
			}
		}
		if g := v.GlobalIndex(); g != nil {
			if m := orientation(g, c.Cfg.Orientation, 14); m != "" {
				sb.WriteString("Map of the reference documents:\n" + m)
			}
		}
	}
	if c.Cfg.RecallSummaries > 0 {
		for _, s := range []*store.Memory{v.UserIndex(), v.GlobalIndex()} {
			if s == nil {
				continue
			}
			sn := s.ReadView()
			for _, r := range sn.Summaries(qtext, c.Cfg.RecallSummaries) {
				sb.WriteString("Summary: " + r.Text + "\n")
			}
			sn.Close()
		}
	}
	return sb.String()
}

// orientation renders the compact mental map of an index (the largest source directories and the topics of the structure, one short line each).
func orientation(x *store.Memory, words, per int) string {
	var sb strings.Builder
	sn := x.ReadView()
	defer sn.Close()
	for _, m := range sn.Orientation(words, per) {
		sb.WriteString("- " + m.Text + "\n")
	}
	return sb.String()
}

// PresentNotes renders the notes block the Brain puts in front of a question for the given excerpts (identical to what a turn does with excerpts only).
func PresentNotes(excerpts []string, question string) string {
	var sb strings.Builder
	for _, s := range excerpts {
		writeExcerpt(&sb, s)
	}
	return Present(sb.String(), question)
}

// writeExcerpt lists one excerpt in the notes block.
func writeExcerpt(sb *strings.Builder, s string) {
	sb.WriteString(strings.TrimSpace(s))
	sb.WriteString("\n---\n")
}

// SharedOnly renders the notes block of an evidence without excerpts (the summaries and the cards).
func (ev Evidence) SharedOnly() string {
	if ev.Cards == "" {
		return ev.Shared
	}
	return ev.Shared + ev.Cards + "---\n"
}
