// diary.go: generates a realistic synthetic multi-year diary with planted
// ground-truth patterns, a question set with computed answers and a scorer.
// It needs no model: entries come from templates and small vocabularies.
//
// Planted patterns (the "when do I tend to feel bad" ground truth):
//  1. Sundays in winter (Dec-Feb): mood -2.0
//  2. nights with poor sleep (< 5 h, mentioned in the entry): mood -2.0
//  3. the quarterly board review (15th of Mar/Jun/Sep/Dec) and the day before: -1.5
//  4. a slow decline over Q3 of the second year (linear, -3.5 at the end)
//     plus a positive pattern: visits of the sister Marta: +1.5.

package eval

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"time"
)

// DiaryEntry is one diary day.
type DiaryEntry struct {
	Date      time.Time
	Text      string
	Mood      float64 // latent mood 1..10 (ground truth)
	Rating    int     // explicit rating written in the text (0 = none)
	SleepHrs  float64
	PoorSleep bool
	Marta     bool
	Review    bool
}

// Diary is the generated diary plus questions.
type Diary struct {
	Entries   []DiaryEntry
	Questions []DiaryQuestion
	Start     time.Time
}

var (
	moodWords = [][]string{
		{"awful", "miserable", "wretched", "drained and hopeless"},
		{"low", "down", "heavy", "gloomy", "flat and tired"},
		{"okay", "so-so", "neutral", "steady", "fine, nothing special"},
		{"good", "pleasant", "bright", "content", "light"},
		{"great", "wonderful", "energetic", "joyful", "on top of the world"},
	}
	weather = []string{"rain all day", "a clear cold sky", "thick fog over the river", "warm sun", "wind and grey clouds", "a light snowfall", "a humid grey afternoon", "perfect blue skies"}
	meals   = []string{"lentil soup", "pasta with garlic", "a bakery sandwich", "leftover curry", "scrambled eggs and toast", "noodles from the corner stand", "a big salad", "dumplings"}
	chores  = []string{"did the laundry", "cleaned the kitchen", "paid the electricity bill", "watered the plants", "fixed the bike tyre", "sorted old papers", "went grocery shopping", "booked a dentist appointment"}
	work    = []string{"wrote the migration script", "sat in three long meetings", "reviewed a colleague's design", "finally closed the flaky ticket", "debugged a caching issue", "prepared slides for the planning round", "answered a mountain of email", "paired with Jonas on the parser"}
	hobby   = []string{"practised the guitar for an hour", "went for a run along the canal", "read two chapters of my novel", "worked on the model railway", "baked bread", "sketched in the park", "did a short swim", "played chess online"}
	friends = []string{"Jonas", "Elena", "Pavel", "Nadia", "Tom", "Ines"}
	closers = []string{"Tomorrow is another day.", "Going to bed early.", "Need to remember to call back.", "Let's see what the week brings.", "Lights out soon.", "More of the same tomorrow."}
)

func moodBand(m float64) int {
	switch {
	case m < 3:
		return 0
	case m < 5:
		return 1
	case m < 6.5:
		return 2
	case m < 8:
		return 3
	}
	return 4
}

func pick(r *rand.Rand, s []string) string { return s[r.Intn(len(s))] }

// GenerateDiary builds `years` years of daily entries.
func GenerateDiary(seed int64, years int) *Diary {
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	start := time.Date(2022, 1, 1, 0, 0, 0, 0, time.UTC)
	days := years * 365
	c := &Diary{Start: start}
	for i := 0; i < days; i++ {
		d := start.AddDate(0, 0, i)
		e := DiaryEntry{Date: d}
		m := 6.5 + r.NormFloat64()*0.8
		winter := d.Month() == time.December || d.Month() == time.January || d.Month() == time.February
		if d.Weekday() == time.Sunday && winter {
			m -= 2.0
		}
		e.SleepHrs = math.Round((7.0+r.NormFloat64()*1.0)*2) / 2
		if r.Float64() < 0.14 {
			e.SleepHrs = 3 + float64(r.Intn(4))*0.5 // 3 .. 4.5
		}
		if e.SleepHrs < 5 {
			e.PoorSleep = true
			m -= 2.0
		}
		if (d.Month()%3 == 0) && (d.Day() == 15 || d.Day() == 14) {
			e.Review = true
			m -= 1.5
		}
		if i/365 == 1 && d.Month() >= time.July && d.Month() <= time.September {
			qs := time.Date(d.Year(), time.July, 1, 0, 0, 0, 0, time.UTC)
			frac := float64(d.Sub(qs).Hours()/24) / 92.0
			m -= 3.5 * frac
		}
		if r.Float64() < 0.06 {
			e.Marta = true
			m += 1.5
		}
		m = math.Max(1, math.Min(10, m))
		e.Mood = m
		e.Text = renderEntry(r, &e)
		c.Entries = append(c.Entries, e)
	}
	c.Questions = buildQuestions(c)
	return c
}

func renderEntry(r *rand.Rand, e *DiaryEntry) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%s (%s)\n", e.Date.Format("January 2, 2006"), e.Date.Weekday())
	band := moodBand(e.Mood)
	feel := pick(r, moodWords[band])
	switch r.Intn(3) {
	case 0:
		fmt.Fprintf(&sb, "I woke up feeling %s. ", feel)
	case 1:
		fmt.Fprintf(&sb, "Overall today felt %s. ", feel)
	default:
		fmt.Fprintf(&sb, "Honestly I am %s tonight. ", feel)
	}
	if e.PoorSleep {
		fmt.Fprintf(&sb, "I slept badly, only %.1f hours. ", e.SleepHrs)
	} else if r.Float64() < 0.5 {
		fmt.Fprintf(&sb, "I slept about %.1f hours. ", e.SleepHrs)
	}
	if e.Review {
		sb.WriteString("The quarterly board review looms over everything. ")
	}
	if e.Marta {
		sb.WriteString("My sister Marta came to visit and we talked for hours. ")
	}
	// filler: unrelated life content, 11-18 sentences
	n := 11 + r.Intn(8)
	for i := 0; i < n; i++ {
		switch r.Intn(7) {
		case 0:
			fmt.Fprintf(&sb, "The weather was %s. ", pick(r, weather))
		case 1:
			fmt.Fprintf(&sb, "For dinner I had %s. ", pick(r, meals))
		case 2:
			fmt.Fprintf(&sb, "I %s. ", pick(r, chores))
		case 3:
			fmt.Fprintf(&sb, "At work I %s. ", pick(r, work))
		case 4:
			fmt.Fprintf(&sb, "In the evening I %s. ", pick(r, hobby))
		case 5:
			fmt.Fprintf(&sb, "I had a short call with %s about nothing in particular. ", pick(r, friends))
		default:
			fmt.Fprintf(&sb, "I thought about the %s for a while. ", pick(r, []string{"garden", "old photographs", "holiday plans", "book club", "neighbours", "train timetable"}))
		}
	}
	if r.Float64() < 0.7 {
		e.Rating = int(math.Round(e.Mood))
		fmt.Fprintf(&sb, "If I had to rate today, I would say %d out of 10. ", e.Rating)
	}
	// planted life events (multi-hop facts)
	switch e.Date.Format("2006-01-02") {
	case "2022-09-05":
		sb.WriteString("Today I joined Orbit Labs and met the new team. ")
	case "2023-05-20":
		sb.WriteString("We finally moved into the new apartment on Linden Street. ")
	}
	sb.WriteString(pick(r, closers))
	sb.WriteString("\n")
	return sb.String()
}

// Turns returns the entries as user messages for the endless stream.
func (c *Diary) Turns() []string {
	out := make([]string, len(c.Entries))
	for i, e := range c.Entries {
		out[i] = e.Text
	}
	return out
}

// Index returns the entry index of a date (-1 if outside).
func (c *Diary) Index(d time.Time) int {
	i := int(d.Sub(c.Start).Hours() / 24)
	if i < 0 || i >= len(c.Entries) {
		return -1
	}
	return i
}
