package caller

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// ask_stream.go (W9): the question cards of a history. A question about the user's own stream asks for something over TIME -- the entry of a date, a count, an
// average, the lowest month, "when do I tend to ..." -- and the facts index of the stream (store/turnfacts.go: the date each turn names, the numbers with the word
// that follows them, an inverted word index) answers it exactly. The card lists the periods, labels and counts the question names as plain lines; which label
// is the one meant ("hours", "out of 10") is for the model to read, the numbers are not.

var (
	reYear   = regexp.MustCompile(`\b(1[89]\d\d|20\d\d)\b`)
	reThresh = regexp.MustCompile(`(?i)\b(less than|fewer than|under|below|more than|over|above|at least|at most|up to|exactly)\s+(\d+(?:[.,]\d+)?|[a-z]+)\s*([a-z%]*)`)
)

var numberWords = map[string]float64{"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
	"fifteen": 15, "twenty": 20, "thirty": 30, "fifty": 50, "hundred": 100}

// streamAsk is what a question about a history asks.
type streamAsk struct {
	dates                       []time.Time
	period                      store.Period
	periodName                  string
	hasPeriod                   bool
	count, avg, extreme, pattrn bool
	cmp                         store.Compare
	thr                         float64
	unit                        string
	hasThr                      bool
	terms                       []string
}

func parseStreamAsk(q string, years []int) streamAsk {
	var a streamAsk
	l := strings.ToLower(q)
	for _, m := range store.AllDates(q) {
		a.dates = append(a.dates, m.Day)
	}
	a.count = has(l, "how many", "how often", "number of", "wie viele", "wie oft", "anzahl")
	a.avg = has(l, "average", "mean ", "typical", "durchschnitt")
	a.extreme = has(l, "lowest", "highest", "worst", "best", "most ", "least", "fewest", "minimum", "maximum", "niedrig", "höchst", "hoechst")
	a.pattrn = has(l, "tend to", "usually", "pattern", "typically", "when do i", "what makes", "what affects", "was beeinflusst", "meistens")
	if m := reThresh.FindStringSubmatch(q); m != nil {
		thr := 0.0
		if v, err := strconv.ParseFloat(strings.ReplaceAll(m[2], ",", "."), 64); err == nil {
			thr = v
			a.hasThr = true
		} else if v, ok := numberWords[strings.ToLower(m[2])]; ok {
			thr = v
			a.hasThr = true
		}
		if a.hasThr {
			a.thr, a.unit = thr, strings.ToLower(m[3])
			switch strings.ToLower(m[1]) {
			case "less than", "fewer than", "under", "below":
				a.cmp = store.Below
			case "more than", "over", "above":
				a.cmp = store.Above
			case "at least":
				a.cmp = store.AtLeast
			case "at most", "up to":
				a.cmp = store.AtMost
			default:
				a.cmp = store.Equal
			}
		}
	}
	// the period: month + year, a year, a month of the only year of the stream
	year := 0
	if m := reYear.FindString(q); m != "" {
		year, _ = strconv.Atoi(m)
	}
	month := time.Month(0)
	words := strings.Fields(q)
	for i, w := range words {
		w = strings.Trim(w, trimSet)
		if mm, ok := store.MonthByName(w); ok && monthWord(words, i) {
			month = mm
			break
		}
	}
	if year == 0 && month != 0 && len(years) == 1 {
		year = years[0]
	}
	switch {
	case len(a.dates) > 0:
		// a full date asks for its entry
	case year != 0 && month != 0:
		a.period, a.periodName, a.hasPeriod = store.MonthOf(year, month), fmt.Sprintf("%s %d", month, year), true
	case year != 0:
		a.period, a.periodName, a.hasPeriod = store.Year(year), strconv.Itoa(year), true
	}
	// names asked about: capitalised words inside the sentence that are no month or weekday
	for i, w := range words {
		w = strings.Trim(w, trimSet)
		if i == 0 || len(w) < 4 || w[0] < 'A' || w[0] > 'Z' || strings.ContainsAny(words[i-1][len(words[i-1])-1:], ".?!") {
			continue // the first word of a sentence is capitalised for its own sake
		}
		if _, isM := store.MonthByName(w); isM || weekdayByName(w) {
			continue
		}
		a.terms = append(a.terms, w)
	}
	return a
}

func weekdayByName(w string) bool {
	switch strings.ToLower(strings.TrimSuffix(w, "s")) {
	case "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag":
		return true
	}
	return false
}

// StreamCards renders the aggregates of the active user's stream the question asks for, "" when the question names no time, count or pattern or the stream has
// no dated turn.
func StreamCards(stm *store.Stream, q string) string {
	if stm == nil || len(stm.Turns) == 0 {
		return ""
	}
	f := stm.Facts()
	all := f.Turns(store.Period{})
	if len(all) == 0 {
		return ""
	}
	yearSet := map[int]bool{}
	for _, t := range all {
		if d, ok := f.DateOf(t); ok {
			yearSet[d.Year()] = true
		}
	}
	var years []int
	for y := range yearSet {
		years = append(years, y)
	}
	sort.Ints(years)
	a := parseStreamAsk(q, years)
	if len(a.dates) == 0 && !a.hasPeriod && !a.pattrn {
		return ""
	}
	var out []string
	add := func(format string, args ...any) { out = append(out, fmt.Sprintf(format, args...)) }
	for i, d := range a.dates {
		if i >= 2 {
			break
		}
		ts := f.Turns(store.DayOf(d))
		name := d.Format("January 2, 2006")
		if len(ts) == 0 {
			add("No entry that names the date %s is stored.", name)
			continue
		}
		for j, t := range ts {
			if j >= 2 {
				break
			}
			var parts []string
			for _, m := range f.MeasuresOf(t) {
				parts = append(parts, fmt.Sprintf("%q", m.Ctx))
			}
			text := stm.Turns[t].U
			if len(parts) > 0 {
				add("Your entry of %s: %s", name, strings.Join(parts, "; "))
			} else {
				add("Your entry of %s begins: %q", name, cutWords(text, 40))
			}
		}
	}
	p := a.period
	scope := a.periodName
	if !a.hasPeriod {
		p, scope = store.Period{}, "the whole history"
	}
	if a.hasPeriod || a.pattrn {
		turns := f.Turns(p)
		if len(turns) > 0 {
			first, _ := f.DateOf(turns[0])
			last, _ := f.DateOf(turns[len(turns)-1])
			add("%s: %d stored entries name a date in it (%s to %s).", capFirst(scope), len(turns), first.Format("2006-01-02"), last.Format("2006-01-02"))
		}
		labels := f.Labels(p, max(3, len(turns)/10))
		if len(labels) > 4 {
			labels = labels[:4]
		}
		for _, ls := range labels {
			if a.pattrn && !a.hasPeriod {
				break // a pattern question reads the patterns, not the list of numbers
			}
			add("Numbers followed by %q in %s: found in %d entries, average %s, lowest %s, highest %s.", ls.Label, scope, ls.N, num(ls.Avg), num(ls.Min), num(ls.Max))
		}
		if a.hasThr {
			for _, ls := range labels {
				if a.unit != "" && !strings.HasPrefix(ls.Label, a.unit) && !strings.HasPrefix(a.unit, ls.Label) {
					continue
				}
				add("Entries of %s whose %q number is %s %s: %d.", scope, ls.Label, cmpWords(a.cmp), num(a.thr), f.CountWhere(p, ls.Label, a.cmp, a.thr))
			}
		}
		for _, t := range a.terms {
			add("Entries of %s that mention %s: %d.", scope, t, f.WordTurns(p, t))
		}
		if a.extreme || a.avg && !a.hasPeriod {
			for _, ls := range labels {
				if ls.N < 12 {
					continue
				}
				ms := f.ByMonth(p, ls.Label)
				if len(ms) >= 2 && len(ms) <= 14 {
					var rs []string
					for _, m := range ms {
						rs = append(rs, fmt.Sprintf("%s %s (%d)", monthLabel(m.Key), num(m.Avg), m.N))
					}
					add("Average %q number by month, with the number of entries: %s.", ls.Label, strings.Join(rs, ", "))
				}
			}
		}
		if a.pattrn {
			if lab := patternLabel(labels); lab != "" {
				if cells := f.LowCells(p, lab, 6); len(cells) > 0 {
					var rs []string
					for i, c := range cells {
						if i >= 4 {
							break
						}
						rs = append(rs, fmt.Sprintf("%s: average %s (%d entries)", c.Name, num(c.Avg), c.N))
					}
					add("Calendar cells with a clearly lower average %q number: %s.", lab, strings.Join(rs, "; "))
				}
				all, assoc := f.Associations(p, lab, 3, 6)
				if len(assoc) > 0 {
					var rs []string
					for _, w := range assoc {
						r := fmt.Sprintf("%s (%d entries, average %s", w.Word, w.N, num(w.Avg))
						if w.Example != "" {
							r += fmt.Sprintf("; e.g. %q", w.Example)
						}
						rs = append(rs, r+")")
					}
					add("Words in the entries that go with a clearly lower %q number (overall average %s): %s.", lab, num(all), strings.Join(rs, "; "))
				}
				ws := f.ByWeekday(p, lab)
				if len(ws) > 1 {
					var rs []string
					for _, w := range ws {
						rs = append(rs, fmt.Sprintf("%s %s (%d)", w.Key, num(w.Avg), w.N))
					}
					add("Average %q number by weekday: %s.", lab, strings.Join(rs, ", "))
				}
			}
		}
	}
	if len(out) == 0 {
		return ""
	}
	return "Exact facts from the time index of your stored history (counts and averages are computed over all entries):\n" + strings.Join(out, "\n") + "\n"
}

// patternLabel is the label whose values the pattern question is about: the one with "out of" (a scale) that most entries have, else the one most entries have.
func patternLabel(ls []store.LabelStat) string {
	best := ""
	for _, l := range ls {
		if strings.HasPrefix(l.Label, "out of") {
			return l.Label
		}
		if best == "" {
			best = l.Label
		}
	}
	return best
}

func monthLabel(key string) string {
	if t, err := time.Parse("2006-01", key); err == nil {
		return t.Format("January 2006")
	}
	return key
}

func cmpWords(c store.Compare) string {
	return [...]string{"below", "at most", "above", "at least", "equal to"}[c]
}

func num(v float64) string {
	if v == float64(int64(v)) {
		return strconv.FormatInt(int64(v), 10)
	}
	return strconv.FormatFloat(v, 'f', 1, 64)
}

func capFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func cutWords(s string, n int) string {
	f := strings.Fields(s)
	if len(f) <= n {
		return strings.Join(f, " ")
	}
	return strings.Join(f[:n], " ") + " ..."
}

// monthWord: the word at i is used as a month name (not "may" the verb, not an abbreviation of an ordinary word).
func monthWord(words []string, i int) bool {
	w := strings.Trim(words[i], trimSet)
	if len(w) < 3 {
		return false
	}
	if len(w) == 3 || strings.EqualFold(w, "may") {
		if w[0] < 'A' || w[0] > 'Z' {
			return false
		}
		prev, next := "", ""
		if i > 0 {
			prev = strings.ToLower(strings.Trim(words[i-1], trimSet))
		}
		if i+1 < len(words) {
			next = strings.Trim(words[i+1], trimSet)
		}
		if _, err := strconv.Atoi(strings.TrimRight(next, "stndrh")); err == nil {
			return true
		}
		switch prev {
		case "in", "of", "during", "since", "until", "from", "to", "im", "seit", "bis", "von":
			return true
		}
		return false
	}
	return true
}
