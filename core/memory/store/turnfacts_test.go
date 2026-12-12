package store

import (
	"fmt"
	"testing"
	"time"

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
