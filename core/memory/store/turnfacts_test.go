package store

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAllDatesInManyForms(t *testing.T) {
	d := func(y int, m time.Month, dd int) time.Time { return time.Date(y, m, dd, 0, 0, 0, 0, time.UTC) }
	cases := map[string]time.Time{
		"March 5, 2022 (Saturday)":   d(2022, 3, 5),
		"on 5 March 2022 we":         d(2022, 3, 5),
		"the 5th of March, 2022":     d(2022, 3, 5),
		"2022-03-05 was":             d(2022, 3, 5),
		"am 5.3.2022 war":            d(2022, 3, 5),
		"Sept. 9, 2023":              d(2023, 9, 9),
		"Am 24. Dezember 2021 war":   d(2021, 12, 24),
		"dated February 30, 2022 ok": {},
	}
	for s, want := range cases {
		got := AllDates(s)
		if want.IsZero() {
			require.Empty(t, got, s)
			continue
		}
		require.Len(t, got, 1, s)
		require.Equal(t, want, got[0].Day, s)
	}
	require.Len(t, AllDates("from June 1, 2022 to July 2, 2022"), 2)
	require.Empty(t, AllDates("version 2.1.3 and 12 may"))
}

func TestScanMeasures(t *testing.T) {
	ms := scanMeasures("I slept badly, only 4.5 hours. If I had to rate today, I would say 7 out of 10. Used 80% of w123 and v2.1 in 3-4 days.", 0)
	got := map[string]float64{}
	for _, m := range ms {
		got[m.Label] = m.V
	}
	require.Equal(t, 4.5, got["hours"])
	require.Equal(t, 7.0, got["out of 10"])
	require.Equal(t, 80.0, got["%"])
	require.NotContains(t, got, "days") // "3-4" is a range, not a measure
	for _, m := range ms {
		if m.Label == "out of 10" {
			require.Equal(t, "If I had to rate today, I would say 7 out of 10.", m.Ctx)
		}
		if m.Label == "hours" {
			require.Equal(t, "I slept badly, only 4.5 hours.", m.Ctx)
		}
	}
}

func diaryStream() *Stream {
	s := &Stream{}
	start := time.Date(2022, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := 0; i < 120; i++ {
		d := start.AddDate(0, 0, i)
		rating := 7
		extra := ""
		if d.Weekday() == time.Sunday {
			rating = 3
		}
		if i%10 == 0 {
			extra = "My sister Marta came to visit. "
		}
		hours := 7.0
		if i%7 == 3 {
			hours = 4.5
		}
		s.Turns = append(s.Turns, Turn{U: fmt.Sprintf("%s (%s)\nI slept about %.1f hours. %sIf I had to rate today, I would say %d out of 10. Nothing else happened that day.\n",
			d.Format("January 2, 2006"), d.Weekday(), hours, extra, rating), A: "Noted."})
	}
	return s
}

func TestTurnFactsAnswerCountsAveragesAndPatterns(t *testing.T) {
	s := diaryStream()
	f := s.Facts()
	require.Equal(t, 120, f.NumTurns())
	// the entry of a date
	ts := f.Turns(DayOf(time.Date(2022, 2, 14, 0, 0, 0, 0, time.UTC)))
	require.Len(t, ts, 1)
	require.Equal(t, 44, ts[0])
	// counts in a period
	require.Equal(t, 12, f.WordTurns(Period{}, "marta"))
	require.Equal(t, 4, f.WordTurns(MonthOf(2022, 1), "marta"))
	n := f.CountWhere(Year(2022), "hours", Below, 5)
	want := 0
	for i := 0; i < 120; i++ {
		if i%7 == 3 {
			want++
		}
	}
	require.Equal(t, want, n)
	// labels and monthly averages
	var found bool
	for _, l := range f.Labels(MonthOf(2022, 1), 3) {
		if l.Label == "out of 10" {
			found = true
			require.Equal(t, 31, l.N)
		}
	}
	require.True(t, found)
	require.Len(t, f.ByMonth(Year(2022), "out of 10"), 4)
	// the pattern: Sundays are low; the cell finds it
	cells := f.LowCells(Period{}, "out of 10", 6)
	require.NotEmpty(t, cells)
	require.Contains(t, cells[0].Name, "Sundays")
	// the facts follow the stream: a turn appended later is covered, a cut-back stream rebuilds the index
	s.Turns = append(s.Turns, Turn{U: "March 1, 2022\nOnly 2 hours of sleep. I would say 1 out of 10.\n"})
	require.Equal(t, 121, s.Facts().NumTurns())
	s.Turns = s.Turns[:50]
	require.Equal(t, 50, s.Facts().NumTurns())
	require.Empty(t, s.Facts().Turns(MonthOf(2022, 3)))
}

// factsOf builds the index of the given turns.
func factsOf(turns ...string) *TurnFacts {
	s := &Stream{}
	for _, u := range turns {
		s.Turns = append(s.Turns, Turn{U: u})
	}
	return s.Facts()
}

func TestStream_Facts(t *testing.T) {
	t.Run("a cut-back stream reads the texts it has now", func(t *testing.T) {
		s := diaryStream()
		s.Facts()
		s.Turns = s.Turns[:1]
		f := s.Facts()
		assert.Equal(t, 1, f.NumTurns())
		assert.Contains(t, f.text(0), "January 1, 2022")
	})
}

func TestMonthByName(t *testing.T) {
	for w, want := range map[string]time.Month{"MARCH": 3, "märz": 3, "maerz": 3, "Sept.": 9, "Dezember": 12, "oct": 10, "Mär.": 3, "Okt": 10, "Dez.": 12} {
		t.Run(w, func(t *testing.T) {
			m, ok := MonthByName(w)
			assert.True(t, ok)
			assert.Equal(t, want, m)
		})
	}
	t.Run("another word", func(t *testing.T) {
		_, ok := MonthByName("monday")
		assert.False(t, ok)
	})
}

func Test_firstDate(t *testing.T) {
	t.Run("the first of several with its place", func(t *testing.T) {
		d, a, b, ok := firstDate("on 2022-03-05 and 2023-01-01")
		require.True(t, ok)
		assert.Equal(t, time.Date(2022, 3, 5, 0, 0, 0, 0, time.UTC), d)
		assert.Equal(t, "2022-03-05", "on 2022-03-05 and 2023-01-01"[a:b])
	})
	t.Run("no date", func(t *testing.T) {
		_, _, _, ok := firstDate("no date here, 12 of them")
		assert.False(t, ok)
	})
}

func Test_mkDate(t *testing.T) {
	cases := []struct {
		name    string
		y, m, d int
		ok      bool
	}{{"leap day", 2024, 2, 29, true}, {"no leap year", 2023, 2, 29, false}, {"month 13", 2022, 13, 1, false}, {"month 0", 2022, 0, 1, false}, {"day 0", 2022, 1, 0, false}}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, ok := mkDate(c.y, c.m, c.d)
			assert.Equal(t, c.ok, ok)
		})
	}
}

func TestPeriod_has(t *testing.T) {
	day := int32(time.Date(2022, 5, 1, 0, 0, 0, 0, time.UTC).Unix() / 86400)
	t.Run("half-open range", func(t *testing.T) {
		assert.True(t, MonthOf(2022, 5).has(day))
		assert.False(t, MonthOf(2022, 4).has(day))
	})
	t.Run("always contains every date but not a missing one", func(t *testing.T) {
		assert.True(t, Period{}.has(day))
		assert.False(t, Period{}.has(noDay))
	})
}

func TestTurnFacts_DateOf(t *testing.T) {
	f := factsOf("March 5, 2022\nfine", "no date")
	t.Run("the date a turn names", func(t *testing.T) {
		d, ok := f.DateOf(0)
		assert.True(t, ok)
		assert.Equal(t, time.Date(2022, 3, 5, 0, 0, 0, 0, time.UTC), d)
	})
	for _, turn := range []int{-1, 1, 2} {
		t.Run(fmt.Sprintf("turn %d has none", turn), func(t *testing.T) {
			_, ok := f.DateOf(turn)
			assert.False(t, ok)
		})
	}
}

func TestTurnFacts_MeasuresOf(t *testing.T) {
	f := factsOf("March 5, 2022\nI slept 4.5 hours.")
	t.Run("the date line is no measure", func(t *testing.T) {
		assert.Equal(t, []Measure{{Label: "hours", V: 4.5, Ctx: "I slept 4.5 hours."}}, f.MeasuresOf(0))
	})
	t.Run("outside the stream", func(t *testing.T) {
		assert.Nil(t, f.MeasuresOf(-1))
		assert.Nil(t, f.MeasuresOf(1))
	})
}

func TestTurnFacts_Labels(t *testing.T) {
	f := factsOf("March 5, 2022\n2 cups and 4 cups, 3 pages", "March 6, 2022\n6 cups", "April 1, 2022\n9 cups")
	t.Run("the first value of a turn counts, frequent labels first", func(t *testing.T) {
		assert.Equal(t, []LabelStat{
			{Label: "cups", N: 2, Avg: 4, Min: 2, Max: 6},
			{Label: "pages", N: 1, Avg: 3, Min: 3, Max: 3},
		}, f.Labels(MonthOf(2022, 3), 1))
	})
	t.Run("rare labels are left out", func(t *testing.T) {
		got := f.Labels(Period{}, 2)
		require.Len(t, got, 1)
		assert.Equal(t, "cups", got[0].Label)
	})
}

func TestTurnFacts_CountWhere(t *testing.T) {
	f := factsOf("March 1, 2022\n4 cups", "March 2, 2022\n5 cups", "March 3, 2022\n5 cups", "March 4, 2022\n6 cups", "April 1, 2022\n5 cups")
	for _, c := range []struct {
		name string
		cmp  Compare
		want int
	}{{"below", Below, 1}, {"at most", AtMost, 3}, {"above", Above, 1}, {"at least", AtLeast, 3}, {"equal", Equal, 2}, {"unknown comparison", Compare(99), 0}} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, f.CountWhere(MonthOf(2022, 3), "cups", c.cmp, 5)) })
	}
}

func TestTurnFacts_ByMonth(t *testing.T) {
	t.Run("time order inside the period", func(t *testing.T) {
		f := factsOf("April 1, 2022\n9 cups", "March 5, 2022\n2 cups", "March 6, 2022\n4 cups", "March 7, 2023\n1 cups")
		assert.Equal(t, []PeriodStat{{Key: "2022-03", N: 2, Avg: 3}, {Key: "2022-04", N: 1, Avg: 9}}, f.ByMonth(Year(2022), "cups"))
	})
}

func TestTurnFacts_ByWeekday(t *testing.T) {
	t.Run("named weekdays, Sunday first", func(t *testing.T) {
		f := factsOf("March 5, 2022\n2 cups", "March 6, 2022\n4 cups", "March 12, 2022\n6 cups")
		assert.Equal(t, []PeriodStat{{Key: "Sunday", N: 1, Avg: 4}, {Key: "Saturday", N: 2, Avg: 4}}, f.ByWeekday(Period{}, "cups"))
	})
}

func TestTurnFacts_Associations(t *testing.T) {
	// 40 days in January and February; the visits lie in five of the January days and cost points, the rain in five others and costs fewer
	var turns []string
	start := time.Date(2022, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := 0; i < 40; i++ {
		pts, extra := 8, ""
		switch {
		case i >= 5 && i < 10:
			pts, extra = 1, " Marta had a migraine."
			if i == 7 {
				pts, extra = 0, " Poor Marta, the migraine was bad."
			}
		case i >= 15 && i < 20:
			pts, extra = 2, " Heavy rainfall."
		case i == 25:
			extra = " A picnic."
		}
		turns = append(turns, fmt.Sprintf("%s\nThe day got %d points.%s", start.AddDate(0, 0, i).Format("January 2, 2006"), pts, extra))
	}
	f := factsOf(turns...)
	t.Run("words of low turns, strongest first, with the words of the same turns and the lowest example", func(t *testing.T) {
		mean, got := f.Associations(Period{}, "points", 3, 10)
		assert.InDelta(t, (30*8+4*1+0+5*2)/40.0, mean, 1e-9)
		require.Len(t, got, 2)
		assert.Equal(t, "migraine", got[0].Word)
		assert.Equal(t, []string{"marta"}, got[0].Also)
		assert.Equal(t, 5, got[0].N)
		assert.InDelta(t, 0.8, got[0].Avg, 1e-9)
		assert.Equal(t, "Poor Marta, the migraine was bad.", got[0].Example)
		assert.Equal(t, "rainfall", got[1].Word)
		assert.Greater(t, got[0].Z, got[1].Z)
	})
	t.Run("the list is cut", func(t *testing.T) {
		_, got := f.Associations(Period{}, "points", 3, 1)
		assert.Len(t, got, 1)
	})
	t.Run("too few turns say nothing", func(t *testing.T) {
		mean, got := f.Associations(Period{}, "points", 21, 10)
		assert.Zero(t, mean)
		assert.Nil(t, got)
	})
	t.Run("values that never change say nothing", func(t *testing.T) {
		_, got := factsOf("March 1, 2022\n4 cups alpha", "March 2, 2022\n4 cups", "March 3, 2022\n4 cups").Associations(Period{}, "cups", 1, 10)
		assert.Empty(t, got)
	})
}

func TestTurnFacts_LowCells(t *testing.T) {
	t.Run("cells with too few turns are left out", func(t *testing.T) {
		f := diaryStream().Facts()
		for _, c := range f.LowCells(Period{}, "out of 10", 15) {
			assert.GreaterOrEqual(t, c.N, 15)
		}
		assert.Empty(t, f.LowCells(Period{}, "out of 10", 200))
	})
}
