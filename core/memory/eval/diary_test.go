package eval

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGenerateAndPatterns(t *testing.T) {
	c := GenerateDiary(1, 3)
	if len(c.Entries) != 1095 {
		t.Fatal(len(c.Entries))
	}
	w := 0
	for _, e := range c.Entries {
		n := len(strings.Fields(e.Text))
		if n < 70 || n > 300 {
			t.Fatalf("entry length %d", n)
		}
		w += n
	}
	if a := float64(w) / 1095; a < 100 || a > 250 {
		t.Fatalf("avg words %.0f", a)
	}
	t.Logf("avg words %.0f, %d questions", float64(w)/1095, len(c.Questions))
	if d := winterSundayDiff(c); d < 1.2 || d > 3 {
		t.Fatalf("winter sunday diff %.2f", d)
	}
	if GenerateDiary(1, 3).Entries[500].Text != c.Entries[500].Text {
		t.Fatal("not deterministic")
	}
}

func TestScoring(t *testing.T) {
	c := GenerateDiary(1, 3)
	truth := map[string]string{}
	wrong := map[string]string{}
	for _, q := range c.Questions {
		truth[q.ID] = "The answer is " + q.Truth + "."
		wrong[q.ID] = "I do not know"
		if q.Kind == "when" {
			truth[q.ID] = "Sunday winter sleep board review"
		}
	}
	if r := ScoreDiary(c, truth); r.Mean < 0.97 {
		t.Fatalf("oracle mean %.3f %v", r.Mean, r.ByKind)
	}
	if r := ScoreDiary(c, wrong); r.Mean != 0 {
		t.Fatalf("blank mean %.3f", r.Mean)
	}
	q := DiaryQuestion{Numeric: num(10), Tol: 1}
	if DiaryScore(q, "about 10.5 days") != 1 || DiaryScore(q, "20") != 0 {
		t.Fatal("tolerance")
	}
}

func TestHistoryQuestions(t *testing.T) {
	c := GenerateDiary(1, 1)
	qs := HistoryQuestions(c, 4, false)
	again := HistoryQuestions(c, 4, false)
	if len(qs) != len(again) || qs[0].Text != again[0].Text {
		t.Fatal("the selection is not deterministic")
	}
	kinds := map[string]int{}
	for _, q := range qs {
		kinds[q.Kind]++
		if q.Truth == "" || q.ID == "" {
			t.Fatalf("question without truth or id: %+v", q)
		}
		// the truth, said as the answer, scores 1; an unrelated answer scores 0
		if s := DiaryScore(q, q.Truth); s < 1 && q.Kind != "when" {
			t.Fatalf("%s: truth %q scores %v", q.Kind, q.Truth, s)
		}
		if q.Kind != "when" && DiaryScore(q, "I do not know") != 0 {
			t.Fatalf("%s: a non-answer scores", q.Kind)
		}
	}
	if kinds["point"] != 4 || kinds["count"] != 2 || kinds["aggregate"] != 3 || kinds["when"] != 1 {
		t.Fatalf("question mix %v", kinds)
	}
	if all := HistoryQuestions(c, 4, true); len(all) != len(qs)+10 {
		t.Fatalf("all twelve months: %d questions, want %d", len(all), len(qs)+10)
	}
}

func Test_moodBand(t *testing.T) {
	for _, c := range []struct {
		m    float64
		want int
	}{{1, 0}, {3, 1}, {5, 2}, {6.5, 3}, {8, 4}, {10, 4}} {
		t.Run(fmt.Sprint(c.m), func(t *testing.T) {
			assert.Equal(t, c.want, moodBand(c.m))
		})
	}
}

func Test_pick(t *testing.T) {
	t.Run("an element of the list", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		for i := 0; i < 10; i++ {
			assert.Contains(t, []string{"a", "b"}, pick(r, []string{"a", "b"}))
		}
	})
}

func TestGenerateDiary(t *testing.T) {
	t.Run("one entry per day and the question set", func(t *testing.T) {
		c := GenerateDiary(2, 1)
		require.Len(t, c.Entries, 365)
		assert.Equal(t, c.Start, c.Entries[0].Date)
		assert.NotEmpty(t, c.Questions)
		for _, e := range c.Entries {
			assert.True(t, e.Mood >= 1 && e.Mood <= 10)
			assert.Equal(t, e.SleepHrs < 5, e.PoorSleep)
		}
	})
}

func Test_renderEntry(t *testing.T) {
	t.Run("the date, the mood word and the planted events", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		e := &DiaryEntry{Date: time.Date(2022, 9, 5, 0, 0, 0, 0, time.UTC), Mood: 2, PoorSleep: true, SleepHrs: 4}
		s := renderEntry(r, e)
		assert.True(t, strings.HasPrefix(s, "September 5, 2022 (Monday)\n"))
		assert.Contains(t, s, "only 4.0 hours")
		assert.Contains(t, s, "joined Orbit Labs")
		assert.True(t, strings.HasSuffix(s, "\n"))
		e = &DiaryEntry{Date: time.Date(2023, 5, 20, 0, 0, 0, 0, time.UTC), Mood: 9}
		assert.Contains(t, renderEntry(r, e), "Linden Street")
	})
}

func TestDiary_Turns(t *testing.T) {
	t.Run("the entry texts in order", func(t *testing.T) {
		c := &Diary{Entries: []DiaryEntry{{Text: "a"}, {Text: "b"}}}
		assert.Equal(t, []string{"a", "b"}, c.Turns())
		assert.Empty(t, (&Diary{}).Turns())
	})
}

func TestDiary_Index(t *testing.T) {
	c := GenerateDiary(1, 1)
	t.Run("a day of the diary", func(t *testing.T) {
		assert.Equal(t, 0, c.Index(c.Start))
		assert.Equal(t, 31, c.Index(time.Date(2022, 2, 1, 0, 0, 0, 0, time.UTC)))
	})
	t.Run("outside", func(t *testing.T) {
		assert.Equal(t, -1, c.Index(c.Start.AddDate(0, 0, -1)))
		assert.Equal(t, -1, c.Index(c.Start.AddDate(1, 0, 0)))
	})
}
