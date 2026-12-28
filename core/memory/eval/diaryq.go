package eval

import (
	"fmt"
	"math"
	"math/rand"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// DiaryQuestion has a computed ground truth. Exactly one of Numeric / Keywords is
// the scoring mode (Keywords: fraction of the groups that are matched, each
// group is a list of acceptable alternatives).
type DiaryQuestion struct {
	ID       string
	Kind     string // point, count, trend, periodic, when, multihop, aggregate
	Text     string
	Numeric  *float64
	Tol      float64 // absolute tolerance for Numeric
	Keywords [][]string
	Truth    string // human-readable truth
}

func num(v float64) *float64 { return &v }

// buildQuestions asks only about days the diary covers.
func buildQuestions(c *Diary) []DiaryQuestion {
	r := rand.New(rand.NewSource(99)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var qs []DiaryQuestion
	add := func(q DiaryQuestion) { q.ID = fmt.Sprintf("q%03d", len(qs)+1); qs = append(qs, q) }
	// point lookups (explicit ratings)
	for k := 0; k < 8; k++ {
		for {
			e := c.Entries[r.Intn(len(c.Entries))]
			if e.Rating == 0 {
				continue
			}
			add(DiaryQuestion{Kind: "point", Text: fmt.Sprintf("What rating did I give my day on %s?", e.Date.Format("January 2, 2006")),
				Numeric: num(float64(e.Rating)), Tol: 0.5, Truth: fmt.Sprint(e.Rating)})
			break
		}
	}
	// counts
	for _, y := range []int{2022, 2023, 2024} {
		if c.Index(time.Date(y, 1, 1, 0, 0, 0, 0, time.UTC)) < 0 {
			continue
		}
		n, marta := 0, 0
		for _, e := range c.Entries {
			if e.Date.Year() == y {
				if e.PoorSleep {
					n++
				}
				if e.Marta {
					marta++
				}
			}
		}
		add(DiaryQuestion{Kind: "count", Text: fmt.Sprintf("On how many days in %d did I sleep less than five hours?", y), Numeric: num(float64(n)), Tol: math.Max(2, 0.1*float64(n)), Truth: fmt.Sprint(n)})
		add(DiaryQuestion{Kind: "count", Text: fmt.Sprintf("How many times did my sister Marta visit me in %d?", y), Numeric: num(float64(marta)), Tol: math.Max(2, 0.1*float64(marta)), Truth: fmt.Sprint(marta)})
	}
	// aggregate: monthly averages
	for k := 0; k < 6; k++ {
		y, m := 2022+r.Intn(3), time.Month(1+r.Intn(12))
		var s float64
		var n int
		for _, e := range c.Entries {
			if e.Date.Year() == y && e.Date.Month() == m {
				s += e.Mood
				n++
			}
		}
		if n == 0 {
			continue
		}
		add(DiaryQuestion{Kind: "aggregate", Text: fmt.Sprintf("What was my average mood in %s %d on a scale of 1 to 10?", m, y), Numeric: num(s / float64(n)), Tol: 0.7, Truth: fmt.Sprintf("%.2f", s/float64(n))})
	}
	sum := map[string][2]float64{}
	for _, e := range c.Entries {
		k := e.Date.Format("January 2006")
		v := sum[k]
		v[0] += e.Mood
		v[1]++
		sum[k] = v
	}
	worst, wv := "", 99.0
	for k, v := range sum {
		if v[0]/v[1] < wv {
			worst, wv = k, v[0]/v[1]
		}
	}
	add(DiaryQuestion{Kind: "aggregate", Text: "Which month (with year) had my lowest average mood?", Keywords: [][]string{{strings.ToLower(worst)}}, Truth: worst})
	// trend
	if c.Index(time.Date(2023, 9, 30, 0, 0, 0, 0, time.UTC)) >= 0 {
		add(DiaryQuestion{Kind: "trend", Text: "Did my mood trend up or down over July to September of 2023?", Keywords: [][]string{{"down", "declin", "decreas", "worse", "fell", "drop"}}, Truth: "down"})
		add(DiaryQuestion{Kind: "trend", Text: "How many points did my average mood drop between July 2023 and September 2023 on the 10 scale?",
			Numeric: num(trendDrop(c)), Tol: 1.2, Truth: fmt.Sprintf("%.1f", trendDrop(c))})
	}
	// periodic
	add(DiaryQuestion{Kind: "periodic", Text: "In winter (December to February), on which day of the week is my mood usually the lowest?", Keywords: [][]string{{"sunday"}}, Truth: "Sunday"})
	add(DiaryQuestion{Kind: "periodic", Text: "How many points lower is my mood on winter Sundays than on other winter days?", Numeric: num(winterSundayDiff(c)), Tol: 0.9, Truth: fmt.Sprintf("%.1f", winterSundayDiff(c))})
	// when do I tend to feel bad: the planted patterns
	add(DiaryQuestion{Kind: "when", Text: "When do I tend to feel bad? Name every pattern you can find.",
		Keywords: [][]string{{"sunday"}, {"winter", "december", "january", "february"}, {"sleep", "slept"}, {"board review", "quarterly", "review"}}, Truth: "Sundays in winter; after poor sleep; around the quarterly board review"})
	// multi-hop
	moved := c.Index(time.Date(2023, 5, 20, 0, 0, 0, 0, time.UTC))
	joined := c.Index(time.Date(2022, 9, 5, 0, 0, 0, 0, time.UTC))
	if joined >= 0 && moved >= 0 {
		add(DiaryQuestion{Kind: "multihop", Text: "What did I rate my day on the day after we moved into the Linden Street apartment?", Numeric: num(float64(ratingNear(c, moved+1))), Tol: 1.5, Truth: fmt.Sprint(ratingNear(c, moved+1))})
		add(DiaryQuestion{Kind: "multihop", Text: "How many days after I joined Orbit Labs did we move to Linden Street?", Numeric: num(float64(moved - joined)), Tol: 3, Truth: fmt.Sprint(moved - joined)})
	}
	return qs
}

func ratingNear(c *Diary, i int) int {
	for d := 0; d < 5; d++ {
		if i+d < len(c.Entries) && c.Entries[i+d].Rating > 0 {
			return c.Entries[i+d].Rating
		}
	}
	return int(math.Round(c.Entries[i].Mood))
}

func trendDrop(c *Diary) float64 {
	avg := func(m time.Month) float64 {
		var s, n float64
		for _, e := range c.Entries {
			if e.Date.Year() == 2023 && e.Date.Month() == m {
				s += e.Mood
				n++
			}
		}
		return s / n
	}
	return avg(time.July) - avg(time.September)
}

func winterSundayDiff(c *Diary) float64 {
	var a, an, b, bn float64
	for _, e := range c.Entries {
		if e.Date.Month() == time.December || e.Date.Month() <= time.February {
			if e.Date.Weekday() == time.Sunday {
				a += e.Mood
				an++
			} else {
				b += e.Mood
				bn++
			}
		}
	}
	return b/bn - a/an
}

var numRe = regexp.MustCompile(`-?\d+(?:\.\d+)?`)

// Score returns 0..1 for an answer text.
func DiaryScore(q DiaryQuestion, answer string) float64 {
	a := strings.ToLower(answer)
	if q.Numeric != nil {
		for _, m := range numRe.FindAllString(a, -1) {
			v, _ := strconv.ParseFloat(m, 64)
			if math.Abs(v-*q.Numeric) <= q.Tol {
				return 1
			}
		}
		return 0
	}
	if len(q.Keywords) == 0 {
		return 0
	}
	hit := 0
	for _, g := range q.Keywords {
		for _, k := range g {
			if strings.Contains(a, k) {
				hit++
				break
			}
		}
	}
	return float64(hit) / float64(len(q.Keywords))
}

// DiaryReport aggregates scores per question kind.
type DiaryReport struct {
	ByKind map[string][2]float64 // sum, count
	Mean   float64
}

// ScoreDiary scores answers (id -> text); missing answers score 0.
func ScoreDiary(c *Diary, answers map[string]string) DiaryReport {
	rp := DiaryReport{ByKind: map[string][2]float64{}}
	var tot float64
	for _, q := range c.Questions {
		s := DiaryScore(q, answers[q.ID])
		v := rp.ByKind[q.Kind]
		v[0] += s
		v[1]++
		rp.ByKind[q.Kind] = v
		tot += s
	}
	rp.Mean = tot / float64(len(c.Questions))
	return rp
}

// HistoryQuestions is the question set of the overview suite's history part: point questions (the rating on a random date), counts, monthly averages (two
// months, or all twelve), the lowest month and the pattern question. Truth is computed from the generated diary; the seed of the selection is fixed (77).
func HistoryQuestions(c *Diary, points int, allMonths bool) []DiaryQuestion {
	r := rand.New(rand.NewSource(77)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var qs []DiaryQuestion
	add := func(q DiaryQuestion) { q.ID = fmt.Sprintf("d%02d", len(qs)+1); qs = append(qs, q) }
	n := 0
	for n < points {
		e := c.Entries[r.Intn(len(c.Entries))]
		if e.Rating == 0 {
			continue
		}
		v := float64(e.Rating)
		add(DiaryQuestion{Kind: "point", Text: fmt.Sprintf("What rating did I give my day on %s?", e.Date.Format("January 2, 2006")), Numeric: &v, Tol: 0.5, Truth: fmt.Sprint(e.Rating)})
		n++
	}
	y := c.Entries[0].Date.Year()
	poor, marta := 0, 0
	for _, e := range c.Entries {
		if e.PoorSleep {
			poor++
		}
		if e.Marta {
			marta++
		}
	}
	pv, mv := float64(poor), float64(marta)
	add(DiaryQuestion{Kind: "count", Text: fmt.Sprintf("On how many days in %d did I sleep less than five hours?", y), Numeric: &pv, Tol: math.Max(3, 0.15*pv), Truth: fmt.Sprint(poor)})
	add(DiaryQuestion{Kind: "count", Text: fmt.Sprintf("How many times did my sister Marta visit me in %d?", y), Numeric: &mv, Tol: math.Max(2, 0.15*mv), Truth: fmt.Sprint(marta)})
	sum := map[time.Month][2]float64{}
	for _, e := range c.Entries {
		v := sum[e.Date.Month()]
		v[0] += e.Mood
		v[1]++
		sum[e.Date.Month()] = v
	}
	months := []time.Month{time.March, time.August}
	if allMonths {
		months = months[:0]
		for m := time.January; m <= time.December; m++ {
			months = append(months, m)
		}
	}
	for _, m := range months {
		v := sum[m][0] / sum[m][1]
		add(DiaryQuestion{Kind: "aggregate", Text: fmt.Sprintf("What was my average mood in %s %d on a scale of 1 to 10?", m, y), Numeric: &v, Tol: 0.8, Truth: fmt.Sprintf("%.1f", v)})
	}
	worst, wv := time.January, 99.0
	for m, v := range sum {
		if v[0]/v[1] < wv {
			worst, wv = m, v[0]/v[1]
		}
	}
	add(DiaryQuestion{Kind: "aggregate", Text: fmt.Sprintf("Which month of %d had my lowest average mood?", y), Keywords: [][]string{{strings.ToLower(worst.String())}}, Truth: worst.String()})
	add(DiaryQuestion{Kind: "when", Text: "When do I tend to feel bad? Name every pattern you can find.",
		Keywords: [][]string{{"sunday"}, {"winter", "december", "january", "february"}, {"sleep", "slept"}, {"board review", "quarterly", "review"}}, Truth: "Sundays in winter; after poor sleep; around the quarterly board review"})
	return qs
}
