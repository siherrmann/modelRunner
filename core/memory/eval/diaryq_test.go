package eval

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_num(t *testing.T) {
	t.Run("a pointer to the value", func(t *testing.T) {
		p := num(2.5)
		require.NotNil(t, p)
		assert.Equal(t, 2.5, *p)
	})
}

func Test_buildQuestions(t *testing.T) {
	t.Run("every kind over three years", func(t *testing.T) {
		qs := buildQuestions(GenerateDiary(1, 3))
		kinds := map[string]int{}
		for i, q := range qs {
			kinds[q.Kind]++
			assert.NotEmpty(t, q.Truth, q.ID)
			if i == 0 {
				assert.Equal(t, "q001", q.ID)
			}
		}
		assert.Equal(t, 8, kinds["point"])
		assert.Equal(t, 6, kinds["count"])
		assert.Equal(t, 2, kinds["trend"])
		assert.Equal(t, 2, kinds["periodic"])
		assert.Equal(t, 1, kinds["when"])
		assert.Equal(t, 2, kinds["multihop"])
		assert.GreaterOrEqual(t, kinds["aggregate"], 1)
	})
	t.Run("nothing about days the diary does not cover", func(t *testing.T) {
		c := GenerateDiary(1, 3)
		c.Entries = c.Entries[:200] // ends in summer 2022
		kinds := map[string]int{}
		for _, q := range buildQuestions(c) {
			kinds[q.Kind]++
		}
		assert.Zero(t, kinds["trend"])
		assert.Zero(t, kinds["multihop"])
		assert.Equal(t, 2, kinds["count"], "one year of three")
	})
}

func Test_ratingNear(t *testing.T) {
	c := &Diary{Entries: []DiaryEntry{{Mood: 3.4}, {Rating: 0, Mood: 5}, {Rating: 7}}}
	t.Run("the next explicit rating", func(t *testing.T) {
		assert.Equal(t, 7, ratingNear(c, 1))
	})
	t.Run("the rounded mood without a rating nearby", func(t *testing.T) {
		c2 := &Diary{Entries: []DiaryEntry{{Mood: 3.6}}}
		assert.Equal(t, 4, ratingNear(c2, 0))
	})
}

func Test_trendDrop(t *testing.T) {
	t.Run("July minus September of 2023", func(t *testing.T) {
		c := &Diary{Entries: []DiaryEntry{{Date: time.Date(2023, 7, 1, 0, 0, 0, 0, time.UTC), Mood: 8}, {Date: time.Date(2023, 9, 1, 0, 0, 0, 0, time.UTC), Mood: 5},
			{Date: time.Date(2022, 9, 1, 0, 0, 0, 0, time.UTC), Mood: 1}}}
		assert.Equal(t, 3.0, trendDrop(c))
	})
}

func Test_winterSundayDiff(t *testing.T) {
	t.Run("other winter days minus winter Sundays", func(t *testing.T) {
		sunday := time.Date(2023, 1, 1, 0, 0, 0, 0, time.UTC) // a Sunday
		c := &Diary{Entries: []DiaryEntry{{Date: sunday, Mood: 4}, {Date: sunday.AddDate(0, 0, 1), Mood: 7}, {Date: time.Date(2023, 6, 4, 0, 0, 0, 0, time.UTC), Mood: 1}}}
		assert.Equal(t, 3.0, winterSundayDiff(c))
	})
}

func TestDiaryScore(t *testing.T) {
	for _, c := range []struct {
		name   string
		q      DiaryQuestion
		answer string
		want   float64
	}{
		{"a number within the tolerance", DiaryQuestion{Numeric: num(10), Tol: 1}, "about 10.5 days", 1},
		{"a number outside", DiaryQuestion{Numeric: num(10), Tol: 1}, "20 or -3", 0},
		{"the share of keyword groups", DiaryQuestion{Keywords: [][]string{{"sunday"}, {"winter", "december"}}}, "On Sundays.", 0.5},
		{"no keywords", DiaryQuestion{}, "anything", 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, DiaryScore(c.q, c.answer))
		})
	}
}

func TestScoreDiary(t *testing.T) {
	t.Run("per kind and the mean, missing answers score 0", func(t *testing.T) {
		c := &Diary{Questions: []DiaryQuestion{{ID: "a", Kind: "k", Numeric: num(1)}, {ID: "b", Kind: "k", Numeric: num(2)}}}
		rp := ScoreDiary(c, map[string]string{"a": "1"})
		assert.Equal(t, 0.5, rp.Mean)
		assert.Equal(t, [2]float64{1, 2}, rp.ByKind["k"])
	})
}
