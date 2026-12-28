package caller

import (
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// moodStream has one entry per day from January 1 to April 30, 2022: 8 out of 10, but 3 out of 10 with a migraine on the 17 Sundays.
func moodStream() *store.Stream {
	s := &store.Stream{}
	start := time.Date(2022, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := 0; i < 120; i++ {
		d := start.AddDate(0, 0, i)
		text := "\nRated 8 out of 10."
		if d.Weekday() == time.Sunday {
			text = "\nA migraine again. Rated 3 out of 10."
		}
		s.Turns = append(s.Turns, store.Turn{U: d.Format("January 2, 2006") + text, A: "ok"})
	}
	return s
}

func TestStreamCards(t *testing.T) {
	mood := moodStream()
	t.Run("no stream or no dated entry gives no card", func(t *testing.T) {
		assert.Empty(t, StreamCards(nil, "How many days in 2022?"))
		assert.Empty(t, StreamCards(&store.Stream{Turns: []store.Turn{{U: "hello there"}}}, "How many days in 2022?"))
	})
	t.Run("a date without an entry is said to have none", func(t *testing.T) {
		assert.Contains(t, StreamCards(mood, "What happened on May 5, 2023?"), "No entry that names the date May 5, 2023 is stored.")
	})
	t.Run("at most two dates are shown", func(t *testing.T) {
		c := StreamCards(mood, "Compare January 3, 2022 with January 4, 2022 and January 5, 2022")
		assert.Contains(t, c, "Your entry of January 3, 2022")
		assert.Contains(t, c, "Your entry of January 4, 2022")
		assert.NotContains(t, c, "January 5, 2022")
	})
	t.Run("an entry without numbers is shown by its beginning, at most two of a day", func(t *testing.T) {
		long := "March 1, 2022 " + strings.Repeat("word ", 60)
		s := &store.Stream{Turns: []store.Turn{{U: long}, {U: "March 1, 2022 second"}, {U: "March 1, 2022 third"}}}
		c := StreamCards(s, "What did I write on March 1, 2022?")
		assert.Contains(t, c, `begins: "March 1, 2022 `+strings.TrimSpace(strings.Repeat("word ", 37))+` ..."`)
		assert.Contains(t, c, `begins: "March 1, 2022 second"`)
		assert.NotContains(t, c, "third")
	})
	for q, want := range map[string]string{
		"On how many days in 2022 was it at least eight?": `Entries of 2022 whose "out of 10" number is at least 8: 103.`,
		"On how many days in 2022 was it at most 3?":      `Entries of 2022 whose "out of 10" number is at most 3: 17.`,
		"On how many days in 2022 was it more than 3?":    `Entries of 2022 whose "out of 10" number is above 3: 103.`,
		"On how many days in 2022 was it under 8?":        `Entries of 2022 whose "out of 10" number is below 8: 17.`,
		"On how many days in 2022 was it exactly 8?":      `Entries of 2022 whose "out of 10" number is equal to 8: 103.`,
	} {
		t.Run(q, func(t *testing.T) { assert.Contains(t, StreamCards(mood, q), want) })
	}
	t.Run("a threshold of another unit is not counted", func(t *testing.T) {
		assert.NotContains(t, StreamCards(mood, "On how many days in 2022 did I sleep less than 5 hours?"), "whose")
	})
	t.Run("the lowest month is read from the averages per month", func(t *testing.T) {
		assert.Contains(t, StreamCards(mood, "Which month of 2022 was the worst?"),
			`Average "out of 10" number by month, with the number of entries: January 2022 7.2 (31), February 2022 7.3 (28), March 2022 7.4 (31), April 2022 7.3 (30).`)
	})
	t.Run("a pattern question gets the calendar cells, the words and the weekdays of the low entries", func(t *testing.T) {
		c := StreamCards(mood, "When do I usually feel bad?")
		assert.Contains(t, c, "The whole history: 120 stored entries name a date in it (2022-01-01 to 2022-04-30).")
		assert.Contains(t, c, `lower average "out of 10" number: Sundays: average 3 (17 entries)`)
		assert.Contains(t, c, `(overall average 7.3): migraine (17 entries, average 3; e.g. "A migraine again`)
		assert.Contains(t, c, "Monday 8 (17)")
		assert.Contains(t, c, "Sunday 3 (17)")
		assert.NotContains(t, c, "Numbers followed by")
	})
}

func Test_parseStreamAsk(t *testing.T) {
	t.Run("a month alone means the only year of the history", func(t *testing.T) {
		a := parseStreamAsk("How was my mood in March?", []int{2021})
		assert.True(t, a.hasPeriod)
		assert.Equal(t, "March 2021", a.periodName)
		assert.Equal(t, store.MonthOf(2021, time.March), a.period)
		assert.False(t, parseStreamAsk("How was my mood in March?", []int{2021, 2022}).hasPeriod)
	})
	t.Run("a full date is no period", func(t *testing.T) {
		a := parseStreamAsk("What was on March 5, 2022?", nil)
		assert.Equal(t, []time.Time{time.Date(2022, 3, 5, 0, 0, 0, 0, time.UTC)}, a.dates)
		assert.False(t, a.hasPeriod)
	})
	t.Run("a comparison without a number is no threshold", func(t *testing.T) {
		assert.False(t, parseStreamAsk("What did I do over summer?", nil).hasThr)
	})
	t.Run("up to is an upper bound with its unit", func(t *testing.T) {
		a := parseStreamAsk("days with up to 2,5 Hours", nil)
		assert.True(t, a.hasThr)
		assert.Equal(t, store.AtMost, a.cmp)
		assert.Equal(t, 2.5, a.thr)
		assert.Equal(t, "hours", a.unit)
	})
	t.Run("names are the capitalised words inside a sentence that are no month or weekday", func(t *testing.T) {
		assert.Equal(t, []string{"Marta"}, parseStreamAsk("Yesterday was fine. Where did Marta go on Mondays in April?", nil).terms)
	})
}

func Test_weekdayByName(t *testing.T) {
	t.Run("English and German, one or many", func(t *testing.T) {
		for _, w := range []string{"Monday", "sundays", "Dienstag"} {
			assert.True(t, weekdayByName(w), w)
		}
		assert.False(t, weekdayByName("Marta"))
	})
}

func Test_patternLabel(t *testing.T) {
	t.Run("a scale goes before the more frequent label", func(t *testing.T) {
		assert.Equal(t, "out of 10", patternLabel([]store.LabelStat{{Label: "hours"}, {Label: "out of 10"}}))
	})
	t.Run("without a scale the most frequent one", func(t *testing.T) {
		assert.Equal(t, "hours", patternLabel([]store.LabelStat{{Label: "hours"}, {Label: "km"}}))
	})
	t.Run("nothing", func(t *testing.T) { assert.Empty(t, patternLabel(nil)) })
}

func Test_monthLabel(t *testing.T) {
	t.Run("a month is written out, anything else is kept", func(t *testing.T) {
		assert.Equal(t, "February 2022", monthLabel("2022-02"))
		assert.Equal(t, "x", monthLabel("x"))
	})
}

func Test_num(t *testing.T) {
	t.Run("whole numbers without a fraction, others with one digit", func(t *testing.T) {
		assert.Equal(t, "-3", num(-3))
		assert.Equal(t, "7.3", num(7.29))
	})
}

func Test_capFirst(t *testing.T) {
	t.Run("the first letter only", func(t *testing.T) {
		assert.Equal(t, "The whole", capFirst("the whole"))
		assert.Empty(t, capFirst(""))
	})
}

func Test_cutWords(t *testing.T) {
	t.Run("only a longer text is cut", func(t *testing.T) {
		assert.Equal(t, "a b", cutWords(" a  b ", 2))
		assert.Equal(t, "a b ...", cutWords("a b c", 2))
	})
}

func Test_monthWord(t *testing.T) {
	for _, tc := range []struct {
		text string
		i    int
		want bool
	}{
		{"it was march", 2, true},
		{"in ma", 1, false},
		{"what may help", 1, false},
		{"May I ask", 0, false},
		{"during May?", 1, true},
		{"on May 5th", 1, true},
		{"the Mar show", 1, false},
		{"since Jan", 1, true},
	} {
		t.Run(tc.text, func(t *testing.T) { assert.Equal(t, tc.want, monthWord(strings.Fields(tc.text), tc.i)) })
	}
}
