package store

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
)

// turnfacts.go (W9): the time axis and the measures of a person's stream. A history ("my diary", "our chat of the last year") is asked for counts, averages and
// patterns over time -- "how many days in 2022 did I sleep less than five hours", "what was my average rating in March", "which month was the lowest" -- and no
// retrieved excerpt holds such an answer. The facts of each turn are found by one generic scan of its text and kept in an index that is extended turn by turn:
//
//	when      the first date the turn names in its first line (any common written form; month names in English and German). A turn without date has none.
//	measures  every number that is followed by a word or by "out of N" ("7 out of 10", "4.5 hours", "80%"), as (label, value) with the clause it stands in
//	words     the words of the turn (an inverted index for exact counts: "Marta" is named in 23 turns of 2022)
//
// The index is derived data over Stream.Turns (which is resident anyway); Facts() catches up with the turns appended since the last call, so a question costs
// O(new turns), and it is rebuilt when the stream was cut back (rollback). Nothing in it knows what a rating, a sleep or a visit is: labels and words are the
// text's own.

// Measure is a number with the word that follows it.
type Measure struct {
	Label string  // "hours", "out of 10", "%"
	V     float64 // the number
	Ctx   string  // the clause it stands in
}

type turnFact struct {
	day  int32 // days since 1970-01-01 of the date the turn names (math.MinInt32 = none)
	meas []Measure
}

const noDay = math.MinInt32

// TurnFacts is the index over the turns of one stream.
type TurnFacts struct {
	facts  []turnFact
	post   map[string][]int32 // lower-case word -> turns
	dayIx  []dayTurn          // turns with a date, in turn order
	sorted bool
	text   func(turn int) string // the text of a turn
}

type dayTurn struct {
	day  int32
	turn int32
}

// Facts returns the facts index of the stream, extended with the turns appended since the last call (rebuilt when the stream has fewer turns than the index).
func (s *Stream) Facts() *TurnFacts {
	s.mu.Lock()
	defer s.mu.Unlock()
	f := s.facts
	if f == nil || len(f.facts) > len(s.Turns) {
		f = &TurnFacts{post: map[string][]int32{}, text: func(i int) string { return s.Turns[i].U }}
		s.facts = f
	}
	for i := len(f.facts); i < len(s.Turns); i++ {
		f.add(intconv.To[int32](i), s.Turns[i].U)
	}
	return f
}

// NumTurns is the number of turns the index covers.
func (f *TurnFacts) NumTurns() int { return len(f.facts) }

func (f *TurnFacts) add(i int32, text string) {
	tf := turnFact{day: noDay}
	head := text
	if k := strings.IndexByte(head, '\n'); k >= 0 {
		head = head[:k]
	}
	headEnd := 0
	if d, _, e, ok := firstDate(head); ok {
		tf.day = intconv.To[int32](d.Unix() / 86400)
		headEnd = e
		f.dayIx = append(f.dayIx, dayTurn{tf.day, i})
		f.sorted = false
	}
	tf.meas = scanMeasures(text, headEnd)
	seen := map[string]bool{}
	for _, w := range lowerWords(text) {
		if len(w) >= 4 && !seen[w] {
			seen[w] = true
			f.post[w] = append(f.post[w], i)
		}
	}
	f.facts = append(f.facts, tf)
}

// ---- dates ----

var monthNames = map[string]time.Month{}

func init() {
	en := []string{"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}
	de := []string{"januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"}
	for i := range en {
		m := time.Month(i + 1)
		monthNames[en[i]] = m
		monthNames[de[i]] = m
		monthNames[en[i][:3]] = m
		monthNames[string([]rune(de[i])[:3])] = m
	}
	monthNames["maerz"] = time.March
	monthNames["sept"] = time.September
}

// MonthByName maps a month name (English or German, full or abbreviated) to the month.
func MonthByName(w string) (time.Month, bool) {
	m, ok := monthNames[strings.ToLower(strings.TrimSuffix(w, "."))]
	return m, ok
}

// firstDate finds the first calendar date in s: "March 5, 2022", "5 March 2022", "5th of March, 2022", "2022-03-05", "5.3.2022". It returns the date (UTC) and
// the byte range of the match.
func firstDate(s string) (d time.Time, start, end int, ok bool) {
	ds := AllDates(s)
	if len(ds) == 0 {
		return time.Time{}, 0, 0, false
	}
	return ds[0].Day, ds[0].Start, ds[0].End, true
}

// DateMatch is a date found in a text.
type DateMatch struct {
	Day        time.Time
	Start, End int
}

// AllDates finds the calendar dates in s, in text order.
func AllDates(s string) []DateMatch {
	toks := dateTokens(s)
	var out []DateMatch
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		next := func(k int) *dtok {
			if i+k < len(toks) {
				return &toks[i+k]
			}
			return nil
		}
		switch {
		case t.num && t.val > 999 && t.val < 3000 && t.sep == '-': // 2022-03-05
			a, b := next(1), next(2)
			if a != nil && b != nil && a.num && b.num && a.sep == '-' && a.adj && b.adj {
				if d, ok := mkDate(int(t.val), int(a.val), int(b.val)); ok {
					out = append(out, DateMatch{d, t.start, b.end})
					i += 2
				}
			}
		case t.num && t.sep == '.' && t.val >= 1 && t.val <= 31: // 5.3.2022
			a, b := next(1), next(2)
			if a != nil && b != nil && a.num && b.num && a.sep == '.' && a.adj && b.adj && b.val > 999 {
				if d, ok := mkDate(int(b.val), int(a.val), int(t.val)); ok {
					out = append(out, DateMatch{d, t.start, b.end})
					i += 2
				}
			}
		case !t.num: // a month name: "March 5, 2022" | "5 March 2022" | "5th of March, 2022"
			m, isM := MonthByName(t.word)
			if !isM || len(t.word) < 3 {
				continue
			}
			a := next(1)
			if a != nil && a.num && a.val >= 1 && a.val <= 31 { // March 5, 2022
				if y := next(2); y != nil && y.num && y.val > 999 && y.val < 3000 {
					if d, ok := mkDate(int(y.val), int(m), int(a.val)); ok {
						out = append(out, DateMatch{d, t.start, y.end})
						i += 2
						continue
					}
				}
			}
			// day in front: [5] [th|of] March [,] 2022
			j := i - 1
			for j >= 0 && !toks[j].num && (strings.EqualFold(toks[j].word, "of") || isOrdinalSuffix(toks[j].word)) {
				j--
			}
			if j >= 0 && toks[j].num && toks[j].val >= 1 && toks[j].val <= 31 && a != nil && a.num && a.val > 999 && a.val < 3000 {
				if d, ok := mkDate(int(a.val), int(m), int(toks[j].val)); ok {
					out = append(out, DateMatch{d, toks[j].start, a.end})
					i++
				}
			}
		}
	}
	return out
}

func isOrdinalSuffix(w string) bool {
	switch strings.ToLower(w) {
	case "st", "nd", "rd", "th":
		return true
	}
	return false
}

func mkDate(y, m, d int) (time.Time, bool) {
	if m < 1 || m > 12 || d < 1 || d > 31 {
		return time.Time{}, false
	}
	t := time.Date(y, time.Month(m), d, 0, 0, 0, 0, time.UTC)
	return t, t.Day() == d
}

// dtok is a number or a word of a text with the punctuation that follows it.
type dtok struct {
	num        bool
	val        float64
	word       string
	start, end int
	sep        byte // the byte right behind it ('-' or '.' when a number is directly followed by it and the next token directly follows that)
	adj        bool // directly behind the previous token's separator
}

func dateTokens(s string) []dtok {
	var out []dtok
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c >= '0' && c <= '9':
			j := i
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
			}
			v, _ := strconv.ParseFloat(s[i:j], 64)
			t := dtok{num: true, val: v, start: i, end: j}
			if j < len(s) && (s[j] == '-' || s[j] == '.') && j+1 < len(s) && s[j+1] >= '0' && s[j+1] <= '9' {
				t.sep = s[j]
				j++
			}
			if n := len(out); n > 0 && out[n-1].sep != 0 && out[n-1].end+1 == i {
				t.adj = true
			}
			out = append(out, t)
			i = j
		case c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80:
			j := i
			for j < len(s) && (s[j] >= 'a' && s[j] <= 'z' || s[j] >= 'A' && s[j] <= 'Z' || s[j] >= 0x80) {
				j++
			}
			w := s[i:j]
			if j < len(s) && s[j] == '.' && len(w) <= 4 { // "Sept." "Mar."
				w += "."
				j++
			}
			out = append(out, dtok{word: w, start: i, end: j})
			i = j
		default:
			i++
		}
	}
	return out
}

// ---- measures ----

// scanMeasures finds the numbers of the text (outside the first skip bytes: the date line) that are followed by a word or by "out of N".
func scanMeasures(text string, skip int) []Measure {
	var out []Measure
	for i := skip; i < len(text); {
		c := text[i]
		if !(c >= '0' && c <= '9') {
			i++
			continue
		}
		if i > 0 { // a number glued to a word or to another number part ("w123", "v2.1", "12-3") is an identifier, not a measure
			p := text[i-1]
			if p >= 'a' && p <= 'z' || p >= 'A' && p <= 'Z' || p == '_' || p == '.' || p == '-' || p == '/' || p == ':' {
				for i < len(text) && (text[i] >= '0' && text[i] <= '9' || text[i] == '.') {
					i++
				}
				continue
			}
		}
		j := i
		for j < len(text) && text[j] >= '0' && text[j] <= '9' {
			j++
		}
		if j+1 < len(text) && (text[j] == '.' || text[j] == ',') && text[j+1] >= '0' && text[j+1] <= '9' {
			j++
			for j < len(text) && text[j] >= '0' && text[j] <= '9' {
				j++
			}
		}
		numEnd := j
		v, err := strconv.ParseFloat(strings.ReplaceAll(text[i:j], ",", "."), 64)
		if err != nil || (j < len(text) && (text[j] == '-' || text[j] == '/' || text[j] == ':' || text[j] == '.' && j+1 < len(text) && text[j+1] >= '0' && text[j+1] <= '9')) {
			i = j
			continue
		}
		label := ""
		k := j
		for k < len(text) && (text[k] == ' ' || text[k] == ' ') {
			k++
		}
		switch {
		case k < len(text) && text[k] == '%':
			label = "%"
		case k < len(text):
			ws := lowerWords(text[k:min(len(text), k+40)])
			if len(ws) >= 3 && ws[0] == "out" && ws[1] == "of" {
				// "out of 10"
				m := 0
				for m < len(text[k:]) && !(text[k+m] >= '0' && text[k+m] <= '9') && m < 12 {
					m++
				}
				e := k + m
				for e < len(text) && text[e] >= '0' && text[e] <= '9' {
					e++
				}
				if e > k+m {
					label = "out of " + text[k+m:e]
				}
			} else if len(ws) >= 1 && len(ws[0]) >= 2 && len(ws[0]) <= 14 && k < len(text) && isWordByte(text[k]) && !(text[k] >= '0' && text[k] <= '9') {
				label = ws[0]
			}
		}
		if label != "" {
			out = append(out, Measure{label, v, clauseAround(text, i, numEnd)})
		}
		i = numEnd
	}
	return out
}

// clauseAround returns the sentence a span stands in (at most 140 bytes); a period inside a number or a name ("4.5", "e.g.x") does not end it.
func clauseAround(text string, a, b int) string {
	end := func(i int) bool {
		switch text[i] {
		case '!', '?', '\n':
			return true
		case '.':
			return i+1 >= len(text) || text[i+1] == ' ' || text[i+1] == '\n' || text[i+1] == '\t'
		}
		return false
	}
	lo := a
	for lo > 0 && !end(lo-1) {
		lo--
	}
	hi := b
	for hi < len(text) && !end(hi) {
		hi++
	}
	if hi < len(text) {
		hi++
	}
	return cutRunes(strings.TrimSpace(strings.ReplaceAll(text[lo:hi], "\n", " ")), 140)
}

// ---- queries ----

// Period is a half-open range of days; the zero value is "always".
type Period struct{ From, To time.Time }

// Year is the period of a calendar year.
func Year(y int) Period {
	return Period{time.Date(y, 1, 1, 0, 0, 0, 0, time.UTC), time.Date(y+1, 1, 1, 0, 0, 0, 0, time.UTC)}
}

// MonthOf is the period of a calendar month.
func MonthOf(y int, m time.Month) Period {
	return Period{time.Date(y, m, 1, 0, 0, 0, 0, time.UTC), time.Date(y, m+1, 1, 0, 0, 0, 0, time.UTC)}
}

// DayOf is the period of one day.
func DayOf(d time.Time) Period {
	d = time.Date(d.Year(), d.Month(), d.Day(), 0, 0, 0, 0, time.UTC)
	return Period{d, d.AddDate(0, 0, 1)}
}

func (p Period) has(day int32) bool {
	if day == noDay {
		return false
	}
	t := time.Unix(int64(day)*86400, 0).UTC()
	return (p.From.IsZero() || !t.Before(p.From)) && (p.To.IsZero() || t.Before(p.To))
}

// Turns lists the turns that name a date inside the period (turn order).
func (f *TurnFacts) Turns(p Period) []int {
	var out []int
	for _, dt := range f.dayIx {
		if p.has(dt.day) {
			out = append(out, int(dt.turn))
		}
	}
	sort.Ints(out)
	return out
}

// DateOf is the date a turn names (ok=false: none).
func (f *TurnFacts) DateOf(turn int) (time.Time, bool) {
	if turn < 0 || turn >= len(f.facts) || f.facts[turn].day == noDay {
		return time.Time{}, false
	}
	return time.Unix(int64(f.facts[turn].day)*86400, 0).UTC(), true
}

// MeasuresOf are the measures of a turn.
func (f *TurnFacts) MeasuresOf(turn int) []Measure {
	if turn < 0 || turn >= len(f.facts) {
		return nil
	}
	return f.facts[turn].meas
}

// WordTurns counts the turns of the period (with a date) that contain the word (lower case, >= 4 letters).
func (f *TurnFacts) WordTurns(p Period, w string) (n int) {
	for _, t := range f.post[strings.ToLower(w)] {
		if p.has(f.facts[t].day) {
			n++
		}
	}
	return n
}

// LabelStat summarises the values of one label over a period (one value per turn: the first measure of the label in the turn).
type LabelStat struct {
	Label         string
	N             int
	Avg, Min, Max float64
}

// Labels summarises every label that occurs in at least minN turns of the period, most turns first.
func (f *TurnFacts) Labels(p Period, minN int) []LabelStat {
	acc := map[string]*LabelStat{}
	for _, dt := range f.dayIx {
		if !p.has(dt.day) {
			continue
		}
		seen := map[string]bool{}
		for _, m := range f.facts[dt.turn].meas {
			if seen[m.Label] {
				continue
			}
			seen[m.Label] = true
			s := acc[m.Label]
			if s == nil {
				s = &LabelStat{Label: m.Label, Min: m.V, Max: m.V}
				acc[m.Label] = s
			}
			s.N++
			s.Avg += m.V
			s.Min = math.Min(s.Min, m.V)
			s.Max = math.Max(s.Max, m.V)
		}
	}
	var out []LabelStat
	for _, s := range acc {
		if s.N >= minN {
			s.Avg /= float64(s.N)
			out = append(out, *s)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].N != out[j].N {
			return out[i].N > out[j].N
		}
		return out[i].Label < out[j].Label
	})
	return out
}

// values returns the first value of the label in every turn of the period that has one, with the turn.
func (f *TurnFacts) values(p Period, label string) (vs []float64, turns []int) {
	for _, dt := range f.dayIx {
		if !p.has(dt.day) {
			continue
		}
		for _, m := range f.facts[dt.turn].meas {
			if m.Label == label {
				vs = append(vs, m.V)
				turns = append(turns, int(dt.turn))
				break
			}
		}
	}
	return
}

// Compare says how a value is held against a threshold.
type Compare int

// The comparisons of CountWhere.
const (
	Below Compare = iota
	AtMost
	Above
	AtLeast
	Equal
)

// CountWhere counts the turns of the period whose value of the label compares to the threshold.
func (f *TurnFacts) CountWhere(p Period, label string, c Compare, thr float64) int {
	vs, _ := f.values(p, label)
	n := 0
	for _, v := range vs {
		switch c {
		case Below:
			if v < thr {
				n++
			}
		case AtMost:
			if v <= thr {
				n++
			}
		case Above:
			if v > thr {
				n++
			}
		case AtLeast:
			if v >= thr {
				n++
			}
		case Equal:
			if v == thr {
				n++
			}
		}
	}
	return n
}

// PeriodStat is the average of a label over one calendar month or weekday.
type PeriodStat struct {
	Key string
	N   int
	Avg float64
}

// ByMonth averages the label per calendar month (year and month) of the period, in time order.
func (f *TurnFacts) ByMonth(p Period, label string) []PeriodStat {
	return f.group(p, label, func(t time.Time) string { return t.Format("2006-01") })
}

// ByWeekday averages the label per weekday.
func (f *TurnFacts) ByWeekday(p Period, label string) []PeriodStat {
	st := f.group(p, label, func(t time.Time) string { return strconv.Itoa(int(t.Weekday())) })
	for i := range st {
		n, _ := strconv.Atoi(st[i].Key)
		st[i].Key = time.Weekday(n).String()
	}
	return st
}

func (f *TurnFacts) group(p Period, label string, key func(time.Time) string) []PeriodStat {
	acc := map[string]*PeriodStat{}
	var order []string
	for _, dt := range f.dayIx {
		if !p.has(dt.day) {
			continue
		}
		t := time.Unix(int64(dt.day)*86400, 0).UTC()
		for _, m := range f.facts[dt.turn].meas {
			if m.Label != label {
				continue
			}
			k := key(t)
			s := acc[k]
			if s == nil {
				s = &PeriodStat{Key: k}
				acc[k] = s
				order = append(order, k)
			}
			s.N++
			s.Avg += m.V
			break
		}
	}
	sort.Strings(order)
	out := make([]PeriodStat, 0, len(order))
	for _, k := range order {
		s := acc[k]
		s.Avg /= float64(s.N)
		out = append(out, *s)
	}
	return out
}

// WordAssoc is a word (with the words that occur in exactly the same turns) together with the average value of the label in the turns that contain it.
type WordAssoc struct {
	Word    string
	Also    []string
	N       int
	Avg     float64
	Z       float64
	Example string // the clause of the turn with the lowest value in which the word stands
}

// CellAssoc is a calendar cell (a weekday, a weekday in a season) whose turns have a clearly lower average of the label.
type CellAssoc struct {
	Name string
	N    int
	Avg  float64
	Z    float64
}

// minZ is how many standard errors below the overall average a word or a cell has to lie to be reported (the candidates are hundreds: p < 0.0005 one-sided).
const minZ = 3.3

type labelSample struct {
	vs    []float64
	turns []int
	val   map[int]float64
	mean  float64
	sd    float64
}

func (f *TurnFacts) sample(p Period, label string) labelSample {
	var ls labelSample
	ls.vs, ls.turns = f.values(p, label)
	ls.val = map[int]float64{}
	var sum, sq float64
	for i, v := range ls.vs {
		sum += v
		sq += v * v
		ls.val[ls.turns[i]] = v
	}
	if n := float64(len(ls.vs)); n > 0 {
		ls.mean = sum / n
		ls.sd = math.Sqrt(math.Max(0, sq/n-ls.mean*ls.mean))
	}
	return ls
}

func (ls labelSample) z(n int, avg float64) float64 {
	if n == 0 || ls.sd == 0 {
		return 0
	}
	return (ls.mean - avg) / (ls.sd / math.Sqrt(float64(n)))
}

// Associations finds the words that go with low values of the label: words that occur in at least minN and at most a third of the turns that carry the label and
// whose turns lie at least minZ standard errors below the overall average, strongest first; words that occur in exactly the same turns are one entry.
func (f *TurnFacts) Associations(p Period, label string, minN, top int) (all float64, out []WordAssoc) {
	ls := f.sample(p, label)
	if len(ls.vs) < 2*minN {
		return 0, nil
	}
	n := float64(len(ls.vs))
	type group struct {
		w   []string
		ts  []int32
		n   int
		avg float64
		z   float64
	}
	groups := map[string]*group{}
	var keys []string
	for w, ts := range f.post {
		var c int
		var s float64
		var in []int32
		for _, t := range ts {
			if v, ok := ls.val[int(t)]; ok {
				c++
				s += v
				in = append(in, t)
			}
		}
		if c < minN || float64(c) > n/3 {
			continue
		}
		avg := s / float64(c)
		z := ls.z(c, avg)
		if z < minZ {
			continue
		}
		sig := fmt.Sprint(in)
		g := groups[sig]
		if g == nil {
			g = &group{ts: in, n: c, avg: avg, z: z}
			groups[sig] = g
			keys = append(keys, sig)
		}
		g.w = append(g.w, w)
	}
	var gs []*group
	for _, k := range keys {
		g := groups[k]
		sort.Slice(g.w, func(i, j int) bool {
			if len(g.w[i]) != len(g.w[j]) {
				return len(g.w[i]) > len(g.w[j])
			}
			return g.w[i] < g.w[j]
		})
		gs = append(gs, g)
	}
	sort.Slice(gs, func(i, j int) bool {
		if gs[i].z != gs[j].z {
			return gs[i].z > gs[j].z
		}
		return gs[i].w[0] < gs[j].w[0]
	})
	for i, g := range gs {
		if i >= top {
			break
		}
		wa := WordAssoc{Word: g.w[0], N: g.n, Avg: g.avg, Z: g.z}
		if len(g.w) > 1 {
			wa.Also = g.w[1:min(len(g.w), 4)]
		}
		low := g.ts[0]
		for _, t := range g.ts {
			if ls.val[int(t)] < ls.val[int(low)] {
				low = t
			}
		}
		if f.text != nil {
			txt := f.text(int(low))
			if k := strings.Index(strings.ToLower(txt), g.w[0]); k >= 0 {
				wa.Example = clauseAround(txt, k, k+len(g.w[0]))
			}
		}
		out = append(out, wa)
	}
	return ls.mean, out
}

var seasons = [4]struct {
	name   string
	months [3]time.Month
}{{"December to February", [3]time.Month{12, 1, 2}}, {"March to May", [3]time.Month{3, 4, 5}}, {"June to August", [3]time.Month{6, 7, 8}}, {"September to November", [3]time.Month{9, 10, 11}}}

// LowCells finds the calendar cells -- a weekday, a month, a weekday within a season of three months -- whose turns have a clearly lower average of the label than all
// turns (minZ standard errors, at least minN turns), strongest first.
func (f *TurnFacts) LowCells(p Period, label string, minN int) []CellAssoc {
	ls := f.sample(p, label)
	type acc struct {
		n   int
		sum float64
	}
	cells := map[string]*acc{}
	put := func(k string, v float64) {
		a := cells[k]
		if a == nil {
			a = &acc{}
			cells[k] = a
		}
		a.n++
		a.sum += v
	}
	for i, t := range ls.turns {
		d, ok := f.DateOf(t)
		if !ok {
			continue
		}
		v := ls.vs[i]
		wd := d.Weekday().String() + "s"
		put(wd, v)
		put("in "+d.Month().String(), v)
		for _, se := range seasons {
			for _, m := range se.months {
				if m == d.Month() {
					put(wd+" in "+se.name, v)
				}
			}
		}
	}
	var out []CellAssoc
	for k, a := range cells {
		if a.n < minN {
			continue
		}
		avg := a.sum / float64(a.n)
		if z := ls.z(a.n, avg); z >= minZ {
			out = append(out, CellAssoc{k, a.n, avg, z})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Z != out[j].Z {
			return out[i].Z > out[j].Z
		}
		return out[i].Name < out[j].Name
	})
	return out
}
