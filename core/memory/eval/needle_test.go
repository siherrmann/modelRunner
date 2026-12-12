package eval

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEvalMatch(t *testing.T) {
	require.True(t, EvalMatch("It costs 1,849 US dollars.", []string{"1,849|1849"}))
	require.True(t, EvalMatch("Room 508, departs 06:45", []string{"508", "06:45|6:45"}))
	require.False(t, EvalMatch("Room 508", []string{"508", "06:45|6:45"}))
}

func Test_evalWord(t *testing.T) {
	t.Run("capitalised syllables", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		for i := 0; i < 20; i++ {
			w := evalWord(r, 2, 3)
			assert.Equal(t, strings.ToUpper(w[:1]), w[:1])
			assert.GreaterOrEqual(t, len(w), 3)
		}
	})
}

func Test_evalCode(t *testing.T) {
	t.Run("four digits and two letters", func(t *testing.T) {
		assert.Regexp(t, `^\d{4}-[A-Z]{2}$`, evalCode(rand.New(rand.NewSource(1))))
	})
}

func TestMakeNeedleFacts(t *testing.T) {
	t.Run("every template with its expected values in the statement", func(t *testing.T) {
		fs := MakeNeedleFacts(3, 17)
		require.Len(t, fs, 17)
		seen := map[string]bool{}
		for i, f := range fs {
			assert.NotEmpty(t, f.Expect, i)
			for _, x := range f.Expect {
				assert.Contains(t, f.Statement, x, i)
			}
			assert.True(t, strings.HasSuffix(f.Question, "?"), i)
			seen[f.Question] = true
		}
		assert.Len(t, seen, 16, "sixteen templates, the seventeenth repeats the first")
		assert.InDelta(t, 0.02, fs[0].At, 1e-9)
		assert.InDelta(t, 0.90, fs[16].At, 1e-9)
	})
	t.Run("one fact", func(t *testing.T) {
		fs := MakeNeedleFacts(1, 1)
		require.Len(t, fs, 1)
		assert.InDelta(t, 0.02, fs[0].At, 1e-9)
	})
}

func TestFillerParagraphs(t *testing.T) {
	t.Run("paragraphs of 40 to 160 words in order", func(t *testing.T) {
		var words []string
		for i := 0; i < 1000; i++ {
			words = append(words, fmt.Sprintf("w%d", i))
		}
		ps := FillerParagraphs(strings.Join(words, " "), 1)
		require.NotEmpty(t, ps)
		assert.Equal(t, strings.Join(words, " "), strings.Join(ps, " "))
		for _, p := range ps[:len(ps)-1] {
			n := len(strings.Fields(p))
			assert.True(t, n >= 40 && n <= 160, n)
		}
	})
}

func TestBuildStream(t *testing.T) {
	t.Run("the facts at their fractions among the filler", func(t *testing.T) {
		facts := MakeNeedleFacts(1, 3)
		turns := BuildStream([]string{"one two three four five"}, facts, 100, 1)
		var at []int
		for i, tn := range turns {
			if tn.Assistant == "Okay, I will remember that." {
				at = append(at, i)
			}
		}
		require.Len(t, at, 3)
		assert.Less(t, at[0], at[1])
		assert.Equal(t, facts[0].Statement, turns[at[0]].User)
	})
	t.Run("the facts behind a short stream are appended", func(t *testing.T) {
		facts := []NeedleFact{{Statement: "late fact", At: 2}}
		turns := BuildStream([]string{"filler words here"}, facts, 3, 1)
		require.Len(t, turns, 2)
		assert.Equal(t, "late fact", turns[1].User)
	})
}

func TestStreamText(t *testing.T) {
	t.Run("the Flint chat format", func(t *testing.T) {
		assert.Equal(t, "<|user|>a b<|assistant|>c<|user|>d<|assistant|>e", StreamText([]StreamTurn{{"a b", "c"}, {"d", "e"}}))
		assert.Equal(t, "", StreamText(nil))
	})
}

func TestMakeSheets(t *testing.T) {
	t.Run("distinct drugs with the expected answer in the sheet", func(t *testing.T) {
		ss := MakeSheets(1, 12)
		require.Len(t, ss, 12)
		ids := map[string]bool{}
		for _, s := range ss {
			assert.False(t, ids[s.ID])
			ids[s.ID] = true
			assert.True(t, strings.HasSuffix(s.ID, ".txt"))
			assert.True(t, EvalAny(s.Text, s.Expect), s.ID)
		}
		assert.Equal(t, ss, MakeSheets(1, 12))
	})
	t.Run("one sheet", func(t *testing.T) {
		ss := MakeSheets(1, 1)
		require.Len(t, ss, 1)
		assert.True(t, EvalAny(ss[0].Text, ss[0].Expect))
		drug := strings.TrimSuffix(ss[0].ID, ".txt")
		assert.NotContains(t, strings.ToLower(ss[0].Text), "combined with "+drug, "the drug does not interact with itself")
	})
}

func TestEvalAny(t *testing.T) {
	t.Run("one alternative is enough", func(t *testing.T) {
		assert.True(t, EvalAny("The dose is 40 MG.", []string{"40 mg", "40"}))
	})
	t.Run("none named", func(t *testing.T) {
		assert.False(t, EvalAny("no idea", []string{"40"}))
	})
}

func TestEvalNorm(t *testing.T) {
	t.Run("lower case without separators and emphasis", func(t *testing.T) {
		assert.Equal(t, "€6215 is 'x' a-b", EvalNorm("€6,215 is **’X’** a‑b"))
	})
}

func TestEvalAll(t *testing.T) {
	t.Run("every fact", func(t *testing.T) {
		assert.True(t, EvalAll("Brakel, 1,200 euros", []string{"brakel", "1200"}))
	})
	t.Run("one missing", func(t *testing.T) {
		assert.False(t, EvalAll("Brakel", []string{"brakel", "1200"}))
	})
}

func TestEvalAnyNorm(t *testing.T) {
	t.Run("normalised on both sides", func(t *testing.T) {
		assert.True(t, EvalAnyNorm("It costs **1,200**.", []string{"1,200"}))
		assert.False(t, EvalAnyNorm("It costs 1300.", []string{"1,200"}))
	})
}
