package eval

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The six facts of every generated sheet are read back out of its text, and an answer that states them in other words is recognised.
func TestParaphraseFactsOfTheGeneratedSheets(t *testing.T) {
	for _, s := range MakeSheets(1100, 20) {
		fs := paraFacts(s.Text)
		require.Len(t, fs, 6, s.ID)
		var dose, half, egfr, inter, code, class string
		for _, f := range fs {
			switch f.Name {
			case "dose":
				dose = f.Alt[0]
			case "half-life":
				half = f.Alt[0]
			case "egfr":
				egfr = f.Alt[0]
			case "interaction":
				inter = f.Alt[0]
			case "code":
				code = f.Alt[0]
			case "class":
				class = f.Alt[0]
			}
		}
		ans := fmt.Sprintf("It is a %ss agent; up to %s mg per day, a half life of %s hours, reduce below an eGFR of %s, never with %s, protocol %s.", class, dose, half, egfr, inter, code)
		for _, f := range fs {
			require.True(t, f.states(ans), "%s: %s in %q", s.ID, f.Name, ans)
		}
		// a wrong number and a missing name are not accepted
		for _, f := range fs {
			if f.Num {
				require.False(t, f.states("it is 99999 or 88888"), f.Name)
			}
		}
		require.False(t, fs[4].states("no interaction is known"))
	}
	// numbers are matched by value, not as substrings
	require.False(t, paraFact{Alt: []string{"5"}, Num: true}.states("a dose of 25 mg"))
	require.True(t, paraFact{Alt: []string{"25"}, Num: true}.states("a dose of 25 mg"))
}

func Test_paraphraseSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "paraphrase", paraphraseSuite{}.Name())
	})
}

func Test_paraphraseSuite_Doc(t *testing.T) {
	t.Run("mentions the summaries", func(t *testing.T) {
		assert.Contains(t, paraphraseSuite{}.Doc(), "own words")
	})
}

func Test_paraphraseSuite_NeedsModel(t *testing.T) {
	t.Run("needs a model", func(t *testing.T) {
		assert.True(t, paraphraseSuite{}.NeedsModel())
	})
}

func Test_paraphraseSuite_Thresholds(t *testing.T) {
	t.Run("the facts of the asked variant", func(t *testing.T) {
		ts := paraphraseSuite{}.Thresholds()
		require.Len(t, ts, 1)
		assert.Equal(t, "paraphrase.asked.facts", ts[0].Metric)
	})
}

func Test_paraFacts(t *testing.T) {
	t.Run("the six facts of a sheet", func(t *testing.T) {
		fs := paraFacts(MakeSheets(1, 2)[0].Text)
		var names []string
		for _, f := range fs {
			names = append(names, f.Name)
		}
		assert.Equal(t, []string{"class", "dose", "half-life", "egfr", "interaction", "code"}, names)
		assert.Len(t, fs[0].Alt, 4, "the class with hyphen and plural forms")
	})
	t.Run("only the facts the text holds", func(t *testing.T) {
		fs := paraFacts("The maximum daily dose of x is 40 mg. Pharmacy protocol identifier: PX-1234.")
		require.Len(t, fs, 2)
		assert.Equal(t, paraFact{Name: "dose", Alt: []string{"40"}, Num: true}, fs[0])
		assert.Equal(t, paraFact{Name: "code", Alt: []string{"PX-1234"}}, fs[1])
	})
}

func Test_paraFact_states(t *testing.T) {
	for _, c := range []struct {
		name   string
		f      paraFact
		answer string
		want   bool
	}{
		{"a number by value", paraFact{Alt: []string{"1200"}, Num: true}, "up to 1,200 mg", true},
		{"not a substring of a number", paraFact{Alt: []string{"5"}, Num: true}, "a dose of 25 mg", false},
		{"a word through emphasis", paraFact{Alt: []string{"Brakel"}}, "never with **brakel**", true},
		{"a word inside a longer name", paraFact{Alt: []string{"brak"}}, "never with brakel", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, c.f.states(c.answer))
		})
	}
}

func Test_paraphraseSuite_Setup(t *testing.T) {
	t.Run("both variants of every question", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ParaSheets, env.Opts.ParaItems = 10, 5
		fx, err := paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		d := fx.Data.(*paraphraseData)
		assert.Equal(t, 10, len(d.sheets))
		require.Equal(t, 10, len(d.qs))
		assert.Equal(t, "asked", d.qs[4].Variant)
		assert.Equal(t, "plain", d.qs[5].Variant)
		assert.Len(t, d.qs[0].Facts, 6)
		assert.Contains(t, d.qs[0].Text, "in your own words")
	})
	t.Run("at least eight sheets and four questions, no more questions than sheets", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ParaSheets, env.Opts.ParaItems = 0, 0
		fx, err := paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		d := fx.Data.(*paraphraseData)
		assert.Equal(t, 8, len(d.sheets))
		assert.Equal(t, 8, len(d.qs))
		env.Opts.ParaItems = 50
		fx, err = paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, 16, fx.Items)
	})
}

func Test_paraphraseSuite_Run(t *testing.T) {
	t.Run("without a model", func(t *testing.T) {
		_, err := paraphraseSuite{}.Run(context.Background(), NewEnv(nil), Fixture{Data: &paraphraseData{}})
		assert.ErrorContains(t, err, "--model is required")
	})
	t.Run("the facts stated per variant", func(t *testing.T) {
		env, out := modelEnv(t)
		fx, err := paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		r, err := paraphraseSuite{}.Run(context.Background(), env, fx)
		require.NoError(t, err)
		for _, n := range []string{"paraphrase.asked.facts", "paraphrase.asked.all_facts", "paraphrase.plain.facts", "paraphrase.plain.seconds_per_answer"} {
			_, ok := metricOf(r, n)
			assert.True(t, ok, n)
		}
		assert.Len(t, r.Rows, fx.Items)
		assert.Contains(t, out.String(), "[asked] ")
	})
	t.Run("the memory cannot be opened", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		env.Opts.Data = fileAt(t)
		_, err = paraphraseSuite{}.Run(context.Background(), env, fx)
		assert.Error(t, err)
	})
	t.Run("a canceled run", func(t *testing.T) {
		env, _ := modelEnv(t)
		fx, err := paraphraseSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = paraphraseSuite{}.Run(ctx, env, fx)
		assert.Error(t, err)
	})
}

func Test_paraSummary(t *testing.T) {
	t.Run("the rates and means of a variant", func(t *testing.T) {
		var out strings.Builder
		res := NewEnv(&out).NewResult("paraphrase")
		paraSummary(res, "asked", []paraRow{{hit: 6, n: 6, ntok: 10, sec: 1, ttft: 0.1}, {hit: 3, n: 6, ntok: 30, sec: 1, ttft: 0.3}})
		m, _ := metricOf(res, "paraphrase.asked.facts")
		assert.Equal(t, 0.75, m.Value)
		m, _ = metricOf(res, "paraphrase.asked.all_facts")
		assert.Equal(t, 0.5, m.Value)
		m, _ = metricOf(res, "paraphrase.asked.tokens_per_s")
		assert.Equal(t, 20.0, m.Value)
		m, _ = metricOf(res, "paraphrase.asked.ttft_mean_ms")
		assert.InDelta(t, 200.0, m.Value, 1e-9)
		assert.Contains(t, out.String(), "[asked] facts 9/12")
	})
	t.Run("no time measured", func(t *testing.T) {
		res := NewEnv(nil).NewResult("paraphrase")
		paraSummary(res, "plain", []paraRow{{hit: 1, n: 1}})
		_, ok := metricOf(res, "paraphrase.plain.tokens_per_s")
		assert.False(t, ok)
	})
	t.Run("no rows", func(t *testing.T) {
		res := NewEnv(nil).NewResult("paraphrase")
		paraSummary(res, "plain", nil)
		assert.Empty(t, res.Metrics)
	})
}
