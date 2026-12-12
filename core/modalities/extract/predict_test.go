package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSplitWords(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []string
	}{
		{"plain words", "hello world", []string{"hello", "world"}},
		{"trailing punctuation becomes its own word", "Germany.", []string{"Germany", "."}},
		{"hyphen joined chunks stay one word", "state-of-the-art model", []string{"state-of-the-art", "model"}},
		{"underscore joined chunks stay one word", "snake_case_name", []string{"snake_case_name"}},
		{"leading hyphen is split off", "-foo", []string{"-", "foo"}},
		{"trailing hyphen is split off", "foo-", []string{"foo", "-"}},
		{"unicode letters are word characters", "Zürich 42 größer", []string{"Zürich", "42", "größer"}},
		{"each punctuation mark is its own word", "a,b;c", []string{"a", ",", "b", ";", "c"}},
		{"runs of whitespace collapse", "a \t\n  b", []string{"a", "b"}},
		{"empty string yields no words", "", nil},
		{"whitespace only yields no words", "  \n\t ", nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, splitWords(tc.in))
		})
	}
}

func TestLoadedGliner_ExtractEntities(t *testing.T) {
	g := loadSynthGliner(t)

	t.Run("no labels errors", func(t *testing.T) {
		ents, words, err := g.ExtractEntities("hello world", nil, 0.5)
		assert.ErrorContains(t, err, "no labels given")
		assert.Nil(t, ents)
		assert.Nil(t, words)
	})

	t.Run("text without words errors", func(t *testing.T) {
		for _, text := range []string{"", "   \n\t"} {
			_, _, err := g.ExtractEntities(text, []string{"foo"}, 0.5)
			assert.ErrorContains(t, err, "no words in input text", "text=%q", text)
		}
	})

	t.Run("threshold above 1 yields no entities but still returns the words", func(t *testing.T) {
		ents, words, err := g.ExtractEntities("hello world", []string{"foo", "bar"}, 2)
		require.NoError(t, err)
		assert.Empty(t, ents)
		assert.Equal(t, []string{"hello", "world"}, words)
	})

	t.Run("negative threshold admits candidates, which are valid, sorted and non-overlapping", func(t *testing.T) {
		labels := []string{"foo", "bar"}
		ents, words, err := g.ExtractEntities("hello world foo bar the", labels, -1)
		require.NoError(t, err)
		require.Len(t, words, 5)
		require.NotEmpty(t, ents)

		prevEnd := -1
		for _, e := range ents {
			assert.GreaterOrEqual(t, e.Start, 0)
			assert.Less(t, e.End, len(words))
			assert.LessOrEqual(t, e.Start, e.End)
			assert.LessOrEqual(t, e.End-e.Start, synthMaxWidth-1, "span wider than max_width")
			assert.Contains(t, labels, e.Label)
			assert.Greater(t, e.Score, float32(0))
			assert.Less(t, e.Score, float32(1)+1e-6)
			assert.Greater(t, e.Start, prevEnd, "spans must not overlap and must be ordered by start")
			prevEnd = e.End
		}
	})

	t.Run("raising the threshold never adds entities", func(t *testing.T) {
		labels := []string{"foo", "bar"}
		low, _, err := g.ExtractEntities("hello world foo", labels, 0.0001)
		require.NoError(t, err)
		high, _, err := g.ExtractEntities("hello world foo", labels, 0.9999)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(high), len(low))
		for _, e := range high {
			assert.Greater(t, e.Score, float32(0.9999))
		}
	})

	t.Run("deterministic across repeated calls", func(t *testing.T) {
		a, wa, err := g.ExtractEntities("hello world foo", []string{"foo"}, 0.0001)
		require.NoError(t, err)
		b, wb, err := g.ExtractEntities("hello world foo", []string{"foo"}, 0.0001)
		require.NoError(t, err)
		assert.Equal(t, a, b)
		assert.Equal(t, wa, wb)
	})

	t.Run("single word text produces only single-word spans", func(t *testing.T) {
		ents, words, err := g.ExtractEntities("hello", []string{"foo"}, -1)
		require.NoError(t, err)
		assert.Equal(t, []string{"hello"}, words)
		require.Len(t, ents, 1)
		assert.Equal(t, 0, ents[0].Start)
		assert.Equal(t, 0, ents[0].End)
	})

}
