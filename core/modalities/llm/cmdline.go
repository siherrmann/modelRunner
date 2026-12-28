package llm

import (
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text/tokenmask"
)

// cmdline.go turns Commands into an automaton over tokens.
//
// The grammar is written over bytes, not over tokens: a command line is a phrase,
// then arguments, then the end of the line, and what a byte may be at each point
// follows from which command it is and what has been written. A token is legal
// when all of its bytes are, which is what lets one token carry a space and the
// start of a flag, or the end of a quoted text and the newline after it, without
// the grammar knowing anything about how the vocabulary cuts text.
//
// For a state the legal first bytes are found by trying all 256, and the legal
// tokens by walking the vocabulary entries that start with one of them. A state
// that allows nearly every byte (the inside of a quoted text) is open: it has no
// list, and a candidate token is checked on its own (see Accepts).

const (
	bTab    byte = 9
	bNL     byte = 10
	bSpace  byte = 32
	bDQuote byte = 34
	bSQuote byte = 39
	bDash   byte = 45
	bDot    byte = 46
	bColon  byte = 58
	bLT     byte = 60
	bBack   byte = 92

	// maxOpenBytes is how many legal first bytes make a state open.
	maxOpenBytes = 96
	// maxListed is how many legal tokens a state may list before it is open.
	maxListed = 1500

	terminator = "</execute>"
	fenceMark  = "```"
)

type stage uint8

const (
	stPhrase    stage = iota // writing the words of the command
	stAfter                  // a phrase, a value or a switch just ended
	stSpace                  // the space before an argument was written
	stValue                  // inside a positional value
	stFlag                   // inside the spelling of a flag
	stFlagSpace              // a valued flag was written; its space comes next
	stFlagValue              // inside the value of a flag
	stTerm                   // writing the closing tag
	stFence                  // writing the fence of a body
	stDone                   // the line is complete
)

// value is how far one argument value has been written.
type value struct {
	slot   *Slot
	n      int    // bytes (text), digits (int) or bytes after leaving the set
	quote  byte   // text: 0 for a bare word, else the quote character
	esc    bool   // text: the last byte was a backslash inside quotes
	closed bool   // text: the closing quote was written
	buf    string // enum and name: what has been written; path: the segment so far
	free   bool   // path and name: the value left its set and is now free
	// path
	segs   []string
	kids   []string
	isPath bool
	// name: lo..hi is the range of names that start with buf
	names  []string
	lo, hi int
	phase  uint8 // 0 first part, 2 after a dot, 3 after a colon
	q      *value
}

// lstate is a position in the grammar of one row.
type lstate struct {
	stage stage
	cmd   int
	typed string // phrase or flag spelling written so far
	slot  int    // the next positional slot
	used  uint32 // flags written
	flag  int    // flag whose value is being written
	prog  int    // progress through the terminator or the fence
	v     value
}

// lineGrammar is the compiled grammar of one set of commands.
type lineGrammar struct {
	cmds   []Command
	vocab  *vocabTable
	mu     sync.Mutex
	cache  map[string]*allowedSet
	reqEnd []int // per command: how many positionals must be written
}

// allowedSet is the answer for one state.
type allowedSet struct {
	tokens []int32
	open   bool
}

func newLineGrammar(cmds []Command, vocab *vocabTable) *lineGrammar {
	g := &lineGrammar{cmds: cmds, vocab: vocab, cache: map[string]*allowedSet{}, reqEnd: make([]int, len(cmds))}
	for i := range cmds {
		for j := range cmds[i].Slots {
			if cmds[i].Slots[j].Required {
				g.reqEnd[i] = j + 1
			}
		}
	}
	return g
}

func (g *lineGrammar) start() lstate { return lstate{stage: stPhrase, cmd: -1, flag: -1} }

// canEnd says whether the line may end after what is written.
func (g *lineGrammar) canEnd(s *lstate) bool {
	if s.cmd < 0 {
		return false
	}
	c := &g.cmds[s.cmd]
	if s.slot < g.reqEnd[s.cmd] {
		return false
	}
	for i := range c.Flags {
		if c.Flags[i].Required && s.used&(1<<uint(i)) == 0 {
			return false
		}
	}
	return true
}

// unusedFlags says whether some flag may still be written.
func (g *lineGrammar) unusedFlags(s *lstate) bool {
	c := &g.cmds[s.cmd]
	for i := range c.Flags {
		if c.Flags[i].Repeatable || s.used&(1<<uint(i)) == 0 {
			return true
		}
	}
	return false
}

// feed writes one byte. It does not change s.
func (g *lineGrammar) feed(s lstate, b byte) (lstate, bool) {
	switch s.stage {
	case stPhrase:
		if b == bSpace || b == bNL || b == bLT {
			// A phrase that is the start of a longer one ends where its writer
			// writes the end of a word: the longer phrase needs more letters.
			for i := range g.cmds {
				if g.cmds[i].Phrase == s.typed {
					s.stage, s.cmd, s.typed = stAfter, i, ""
					return g.feed(s, b)
				}
			}
		}
		t := s.typed + string([]byte{b})
		exact, longer := -1, false
		for i := range g.cmds {
			p := g.cmds[i].Phrase
			if !strings.HasPrefix(p, t) {
				continue
			}
			if p == t {
				exact = i
			} else {
				longer = true
			}
		}
		switch {
		case exact >= 0 && !longer:
			s.stage, s.cmd, s.typed = stAfter, exact, ""
			return s, true
		case exact >= 0 || longer:
			s.typed = t
			return s, true
		}
		return s, false

	case stAfter:
		switch b {
		case bSpace:
			if s.slot < len(g.cmds[s.cmd].Slots) || g.unusedFlags(&s) {
				s.stage = stSpace
				return s, true
			}
		case bNL:
			if g.canEnd(&s) {
				if g.cmds[s.cmd].Body == BODY_REQUIRED {
					s.stage, s.prog = stFence, 0
				} else {
					s.stage = stDone
				}
				return s, true
			}
		case bLT:
			if g.canEnd(&s) {
				s.stage, s.prog = stTerm, 1
				return s, true
			}
		}
		return s, false

	case stSpace:
		c := &g.cmds[s.cmd]
		if b == bDash && g.unusedFlags(&s) && g.flagViable(&s, "-") {
			s.stage, s.typed = stFlag, "-"
			return s, true
		}
		if s.slot < len(c.Slots) {
			if nv, ok := feedValue(newValue(&c.Slots[s.slot]), b); ok {
				s.stage, s.v = stValue, nv
				return s, true
			}
		}
		return s, false

	case stValue, stFlagValue:
		if nv, ok := feedValue(s.v, b); ok {
			s.v = nv
			return s, true
		}
		if !canEndValue(s.v) {
			return s, false
		}
		if s.stage == stValue {
			s.slot++
		} else {
			s.used |= 1 << uint(s.flag)
			s.flag = -1
		}
		s.stage, s.v = stAfter, value{}
		return g.feed(s, b)

	case stFlag:
		if b == bSpace || b == bNL || b == bLT {
			// A spelling that is the start of a longer one (-d and -declaration)
			// ends where its writer writes the end of a word.
			if next, ok := g.endFlag(s); ok {
				return g.feed(next, b)
			}
			return s, false
		}
		t := s.typed + string([]byte{b})
		if !g.flagViable(&s, t) {
			return s, false
		}
		s.typed = t
		if g.flagLonger(&s, t) {
			return s, true
		}
		if next, ok := g.endFlag(s); ok {
			return next, true
		}
		return s, true

	case stFlagSpace:
		if b != bSpace {
			return s, false
		}
		s.stage = stFlagValue
		s.v = newValue(g.cmds[s.cmd].Flags[s.flag].Value)
		return s, true

	case stTerm:
		if s.prog < len(terminator) && b == terminator[s.prog] {
			s.prog++
			if s.prog == len(terminator) {
				s.stage = stDone
			}
			return s, true
		}
		return s, false

	case stFence:
		if s.prog < len(fenceMark) && b == fenceMark[s.prog] {
			s.prog++
			if s.prog == len(fenceMark) {
				s.stage = stDone
			}
			return s, true
		}
		return s, false
	}
	return s, false
}

// flagLonger says whether t is the start of a longer spelling of a flag that may
// be written now.
func (g *lineGrammar) flagLonger(s *lstate, t string) bool {
	c := &g.cmds[s.cmd]
	for i := range c.Flags {
		if s.used&(1<<uint(i)) != 0 && !c.Flags[i].Repeatable {
			continue
		}
		for _, sp := range c.Flags[i].Spellings {
			if len(sp) > len(t) && strings.HasPrefix(sp, t) {
				return true
			}
		}
	}
	return false
}

// endFlag finishes the flag whose spelling is typed, if it is one.
func (g *lineGrammar) endFlag(s lstate) (lstate, bool) {
	c := &g.cmds[s.cmd]
	for i := range c.Flags {
		if s.used&(1<<uint(i)) != 0 && !c.Flags[i].Repeatable {
			continue
		}
		for _, sp := range c.Flags[i].Spellings {
			if sp != s.typed {
				continue
			}
			if c.Flags[i].Value == nil {
				s.used |= 1 << uint(i)
				s.stage, s.typed = stAfter, ""
			} else {
				s.stage, s.typed, s.flag = stFlagSpace, "", i
			}
			return s, true
		}
	}
	return s, false
}

// flagViable says whether t is the start of the spelling of a flag that may be
// written now.
func (g *lineGrammar) flagViable(s *lstate, t string) bool {
	c := &g.cmds[s.cmd]
	for i := range c.Flags {
		if s.used&(1<<uint(i)) != 0 && !c.Flags[i].Repeatable {
			continue
		}
		for _, sp := range c.Flags[i].Spellings {
			if strings.HasPrefix(sp, t) {
				return true
			}
		}
	}
	return false
}

// feedBytes writes a token.
func (g *lineGrammar) feedBytes(s lstate, bs []byte) (lstate, bool) {
	if len(bs) == 0 {
		return s, false
	}
	for _, b := range bs {
		var ok bool
		if s, ok = g.feed(s, b); !ok {
			return s, false
		}
	}
	return s, true
}

func newValue(slot *Slot) value {
	v := value{slot: slot}
	switch slot.Kind {
	case SLOT_PATH:
		if slot.Tree == nil {
			return value{slot: &Slot{Kind: SLOT_TEXT}}
		}
		v.kids, v.isPath = slot.Tree.Children()
		if len(v.kids) == 0 && !v.isPath {
			v.free = true
		}
	case SLOT_NAME:
		if slot.Names == nil {
			return value{slot: &Slot{Kind: SLOT_TEXT}}
		}
		names := slot.Names()
		if len(names) == 0 {
			return value{slot: &Slot{Kind: SLOT_TEXT}}
		}
		if !sort.StringsAreSorted(names) {
			names = append([]string(nil), names...)
			sort.Strings(names)
		}
		v.names, v.lo, v.hi = names, 0, len(names)
		if slot.Qualifier != nil {
			q := newValue(&Slot{Kind: SLOT_PATH, Tree: slot.Qualifier})
			if !q.free {
				v.q = &q
			}
		}
	}
	return v
}

// prefixRange is the part of the sorted list whose entries start with p.
func prefixRange(list []string, p string) (int, int) {
	lo := sort.SearchStrings(list, p)
	hi := lo
	for hi < len(list) && strings.HasPrefix(list[hi], p) {
		hi++
	}
	return lo, hi
}

func wordByte(b byte) bool {
	return b != bSpace && b != bNL && b != bTab && b != bLT && b != bDQuote && b != bSQuote
}

func feedValue(v value, b byte) (value, bool) {
	switch v.slot.Kind {
	case SLOT_INT:
		if b >= 48 && b <= 57 {
			v.n++
			return v, true
		}
		return v, false

	case SLOT_ENUM:
		t := v.buf + string([]byte{b})
		for _, e := range v.slot.Values {
			if strings.HasPrefix(e, t) {
				v.buf = t
				return v, true
			}
		}
		return v, false

	case SLOT_PATH:
		return feedPath(v, b)

	case SLOT_NAME:
		return feedName(v, b)
	}
	return feedText(v, b)
}

func feedText(v value, b byte) (value, bool) {
	if v.n == 0 {
		switch {
		case b == bDQuote || b == bSQuote:
			v.quote, v.n = b, 1
			return v, true
		case wordByte(b):
			v.n = 1
			return v, true
		}
		return v, false
	}
	if v.quote == 0 {
		if wordByte(b) {
			v.n++
			return v, true
		}
		return v, false
	}
	if v.closed {
		return v, false
	}
	switch {
	case v.esc:
		v.esc = false
	case b == bBack:
		v.esc = true
	case b == v.quote:
		v.closed = true
	case b == bNL:
		return v, false
	}
	v.n++
	return v, true
}

func feedPath(v value, b byte) (value, bool) {
	if v.free {
		if wordByte(b) {
			v.n++
			return v, true
		}
		return v, false
	}
	sep := byte(47)
	if v.slot.Sep != "" {
		sep = v.slot.Sep[0]
	}
	if b == sep {
		if v.buf == "" {
			return v, false
		}
		i := sort.SearchStrings(v.kids, v.buf)
		if i >= len(v.kids) || v.kids[i] != v.buf {
			return v, false
		}
		segs := append(append([]string(nil), v.segs...), v.buf)
		kids, isPath := v.slot.Tree.Children(segs...)
		if len(kids) == 0 && !v.slot.Open {
			return v, false
		}
		v.segs, v.kids, v.isPath, v.buf = segs, kids, isPath, ""
		return v, true
	}
	nb := v.buf + string([]byte{b})
	if lo, hi := prefixRange(v.kids, nb); lo < hi {
		v.buf = nb
		return v, true
	}
	if v.slot.Open && wordByte(b) {
		v.free, v.buf = true, nb
		v.n++
		return v, true
	}
	return v, false
}

func feedName(v value, b byte) (value, bool) {
	if v.free {
		if wordByte(b) {
			v.n++
			return v, true
		}
		return v, false
	}
	if v.phase == 0 {
		if v.q != nil && b == bColon && canEndValue(*v.q) {
			v.phase, v.buf, v.lo, v.hi, v.q = 3, "", 0, len(v.names), nil
			return v, true
		}
		if b == bDot && v.hi > v.lo && hasName(v.names, v.buf) {
			v.phase, v.buf, v.lo, v.hi, v.q = 2, "", 0, len(v.names), nil
			return v, true
		}
		var nameOK, qOK bool
		nb := v.buf + string([]byte{b})
		lo, hi := 0, 0
		if v.hi > v.lo {
			lo, hi = prefixRange(v.names, nb)
			nameOK = lo < hi
		}
		var nq value
		if v.q != nil {
			nq, qOK = feedValue(*v.q, b)
		}
		if !nameOK && !qOK {
			return v, false
		}
		v.buf = nb
		if nameOK {
			v.lo, v.hi = lo, hi
		} else {
			v.lo, v.hi = 0, 0
		}
		if qOK {
			v.q = &nq
		} else {
			v.q = nil
		}
		return v, true
	}
	nb := v.buf + string([]byte{b})
	lo, hi := prefixRange(v.names, nb)
	if lo >= hi {
		return v, false
	}
	v.buf, v.lo, v.hi = nb, lo, hi
	return v, true
}

func hasName(names []string, name string) bool {
	i := sort.SearchStrings(names, name)
	return i < len(names) && names[i] == name
}

// canEndValue says whether a value may end where it is.
func canEndValue(v value) bool {
	switch v.slot.Kind {
	case SLOT_INT:
		return v.n > 0
	case SLOT_ENUM:
		for _, e := range v.slot.Values {
			if e == v.buf {
				return true
			}
		}
		return false
	case SLOT_PATH:
		if v.free {
			return v.n > 0
		}
		if v.buf == "" {
			return len(v.segs) > 0 && v.isPath
		}
		i := sort.SearchStrings(v.kids, v.buf)
		if i >= len(v.kids) || v.kids[i] != v.buf {
			return false
		}
		_, isPath := v.slot.Tree.Children(append(append([]string(nil), v.segs...), v.buf)...)
		return isPath
	case SLOT_NAME:
		if v.free {
			return v.n > 0
		}
		return v.hi > v.lo && hasName(v.names, v.buf)
	}
	if v.quote != 0 {
		return v.closed
	}
	return v.n > 0
}

// key names a state, for caching what is legal in it.
func (s *lstate) key() string {
	var sb strings.Builder
	sb.WriteString(strconv.Itoa(int(s.stage)))
	sb.WriteByte(58)
	sb.WriteString(strconv.Itoa(s.cmd))
	sb.WriteByte(58)
	sb.WriteString(s.typed)
	sb.WriteByte(58)
	sb.WriteString(strconv.Itoa(s.slot))
	sb.WriteByte(58)
	sb.WriteString(strconv.Itoa(int(s.used)))
	sb.WriteByte(58)
	sb.WriteString(strconv.Itoa(s.flag))
	sb.WriteByte(58)
	sb.WriteString(strconv.Itoa(s.prog))
	if s.v.slot != nil {
		sb.WriteByte(58)
		s.v.writeKey(&sb)
	}
	return sb.String()
}

func (v *value) writeKey(sb *strings.Builder) {
	sb.WriteString(strconv.Itoa(v.n))
	sb.WriteByte(124)
	sb.WriteByte(v.quote)
	if v.esc {
		sb.WriteByte(101)
	}
	if v.closed {
		sb.WriteByte(99)
	}
	if v.free {
		sb.WriteByte(102)
	}
	sb.WriteByte(124)
	sb.WriteString(v.buf)
	sb.WriteByte(124)
	sb.WriteString(strings.Join(v.segs, "/"))
	sb.WriteByte(124)
	sb.WriteString(strconv.Itoa(v.lo))
	sb.WriteByte(44)
	sb.WriteString(strconv.Itoa(v.hi))
	sb.WriteByte(44)
	sb.WriteString(strconv.Itoa(int(v.phase)))
	if v.q != nil {
		sb.WriteByte(124)
		v.q.writeKey(sb)
	}
}

// vocabTable is the vocabulary as bytes: what each token writes, and which
// tokens start with each byte. A token that writes nothing (a special token) is
// not in it, so no command line can contain one.
type vocabTable struct {
	bytes   [][]byte
	byFirst [256][]int32
}

// newVocabTable builds the table from a function that gives the bytes of one token.
func newVocabTable(size int, tokenBytes func(id int32) []byte) *vocabTable {
	t := &vocabTable{bytes: make([][]byte, size)}
	for id := 0; id < size; id++ {
		bs := tokenBytes(int32(id))
		if len(bs) == 0 {
			continue
		}
		t.bytes[id] = bs
		t.byFirst[bs[0]] = append(t.byFirst[bs[0]], int32(id))
	}
	return t
}

// firstBytes are the bytes that may be written in state s.
func (g *lineGrammar) firstBytes(s lstate) (mask [256]bool, count int) {
	for b := 0; b < 256; b++ {
		if _, ok := g.feed(s, byte(b)); ok {
			mask[b] = true
			count++
		}
	}
	return mask, count
}

// allowed is what may be written in state s as tokens, or open when that is too
// much to list.
func (g *lineGrammar) allowed(s lstate) *allowedSet {
	key := s.key()
	g.mu.Lock()
	if set, ok := g.cache[key]; ok {
		g.mu.Unlock()
		return set
	}
	g.mu.Unlock()

	set := &allowedSet{}
	mask, count := g.firstBytes(s)
	switch {
	case count == 0:
	case count > maxOpenBytes:
		set.open = true
	default:
	scan:
		for b := 0; b < 256; b++ {
			if !mask[b] {
				continue
			}
			for _, id := range g.vocab.byFirst[b] {
				if _, ok := g.feedBytes(s, g.vocab.bytes[id]); !ok {
					continue
				}
				set.tokens = append(set.tokens, id)
				if len(set.tokens) > maxListed {
					set.tokens, set.open = nil, true
					break scan
				}
			}
		}
		sort.Slice(set.tokens, func(i, j int) bool { return set.tokens[i] < set.tokens[j] })
	}

	g.mu.Lock()
	g.cache[key] = set
	g.mu.Unlock()
	return set
}

// accepts says whether token may be written in state s.
func (g *lineGrammar) accepts(s lstate, token int32) bool {
	if token < 0 || int(token) >= len(g.vocab.bytes) {
		return false
	}
	_, ok := g.feedBytes(s, g.vocab.bytes[token])
	return ok
}

// LineAutomaton walks the grammar of a set of commands for one row. It is a
// tokenmask.Automaton, and in the states that allow too much to list also an
// OpenAutomaton.
type LineAutomaton struct {
	g      *lineGrammar
	states []lstate
	index  map[string]tokenmask.State
}

func (g *lineGrammar) newAutomaton() *LineAutomaton {
	a := &LineAutomaton{g: g, index: map[string]tokenmask.State{}}
	s := g.start()
	a.states = append(a.states, s)
	a.index[s.key()] = 0
	return a
}

// Allowed lists the tokens that may come next, nil when the state is open.
func (a *LineAutomaton) Allowed(state tokenmask.State) []int32 {
	return a.g.allowed(a.states[state]).tokens
}

// Open says that any token Accepts allows may come next, which is too many to list.
func (a *LineAutomaton) Open(state tokenmask.State) bool {
	return a.g.allowed(a.states[state]).open
}

// Accepts says whether token may come next.
func (a *LineAutomaton) Accepts(state tokenmask.State, token int32) bool {
	return a.g.accepts(a.states[state], token)
}

// Step writes token.
func (a *LineAutomaton) Step(state tokenmask.State, token int32) (tokenmask.State, bool) {
	if token < 0 || int(token) >= len(a.g.vocab.bytes) {
		return state, false
	}
	next, ok := a.g.feedBytes(a.states[state], a.g.vocab.bytes[token])
	if !ok {
		return state, false
	}
	key := next.key()
	if id, seen := a.index[key]; seen {
		return id, true
	}
	id := intconv.To[tokenmask.State](len(a.states))
	a.states = append(a.states, next)
	a.index[key] = id
	return id, true
}

// Terminal says that the line is complete.
func (a *LineAutomaton) Terminal(state tokenmask.State) bool {
	return a.states[state].stage == stDone
}

// OpenAutomaton is an Automaton with states that cannot be listed.
type OpenAutomaton interface {
	tokenmask.Automaton
	Open(state tokenmask.State) bool
	Accepts(state tokenmask.State, token int32) bool
}

// CheckLine says whether the grammar of cmds lets text be written as a complete
// command line from its start (the end of the line, and the fence of a body if the
// command needs one), and when it does not, how many bytes were accepted before
// the first one that was refused. It is the decoder grammar without a model: what
// a row could write is exactly what CheckLine accepts, which makes it the way to
// test a tool definition against its own examples.
func CheckLine(cmds []Command, text string) (accepted int, ok bool) {
	g := newLineGrammar(cmds, &vocabTable{})
	s := g.start()
	for i := 0; i < len(text); i++ {
		next, fine := g.feed(s, text[i])
		if !fine {
			return i, false
		}
		s = next
	}
	return len(text), s.stage == stDone
}
