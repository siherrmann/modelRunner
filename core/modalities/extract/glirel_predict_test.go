package extract

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadedGlirel_ExtractRelationsForSpans(t *testing.T) {
	g := loadSynthGlirel(t)
	ents := []EntityRef{{Start: 0, End: 0, Text: "hello"}, {Start: 1, End: 1, Text: "world"}, {Start: 2, End: 2, Text: "foo"}}

	t.Run("fewer than two entities returns nil without error", func(t *testing.T) {
		for _, e := range [][]EntityRef{nil, {}, ents[:1]} {
			rels, err := g.ExtractRelationsForSpans("hello world foo", e, []string{"in"}, 0.5)
			require.NoError(t, err)
			assert.Nil(t, rels)
		}
	})

	t.Run("no relation types errors", func(t *testing.T) {
		rels, err := g.ExtractRelationsForSpans("hello world foo", ents, nil, 0.5)
		assert.ErrorContains(t, err, "no relation types given")
		assert.Nil(t, rels)
	})

	t.Run("invalid entity spans error", func(t *testing.T) {
		bad := map[string][]EntityRef{
			"negative start":    {{Start: -1, End: 0}, ents[1]},
			"end beyond words":  {ents[0], {Start: 1, End: 3}},
			"start after end":   {ents[0], {Start: 2, End: 1}},
			"start beyond text": {ents[0], {Start: 5, End: 6}},
		}
		for name, e := range bad {
			rels, err := g.ExtractRelationsForSpans("hello world foo", e, []string{"in"}, 0.5)
			assert.ErrorContains(t, err, "out of range", name)
			assert.Nil(t, rels, name)
		}
	})

	t.Run("threshold above 1 returns no relations", func(t *testing.T) {
		rels, err := g.ExtractRelationsForSpans("hello world foo", ents, []string{"in"}, 2)
		require.NoError(t, err)
		assert.Empty(t, rels)
	})

	t.Run("negative threshold yields one triple per ordered entity pair and relation type", func(t *testing.T) {
		types := []string{"in", "foo"}
		rels, err := g.ExtractRelationsForSpans("hello world foo", ents, types, -1)
		require.NoError(t, err)
		require.Len(t, rels, len(ents)*(len(ents)-1)*len(types))

		seen := map[[3]string]bool{}
		for _, r := range rels {
			assert.NotEqual(t, r.Source, r.Target, "an entity is never paired with itself")
			assert.Contains(t, types, r.Relation)
			assert.Greater(t, r.Score, float32(0))
			assert.Less(t, r.Score, float32(1)+1e-6)
			key := [3]string{r.Source, r.Relation, r.Target}
			assert.False(t, seen[key], "duplicate triple %v", key)
			seen[key] = true
		}
	})

	t.Run("raising the threshold never adds relations", func(t *testing.T) {
		low, err := g.ExtractRelationsForSpans("hello world foo", ents, []string{"in"}, 0.01)
		require.NoError(t, err)
		high, err := g.ExtractRelationsForSpans("hello world foo", ents, []string{"in"}, 0.99)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(high), len(low))
		for _, r := range high {
			assert.Greater(t, r.Score, float32(0.99))
		}
	})

	t.Run("deterministic across repeated calls", func(t *testing.T) {
		a, err := g.ExtractRelationsForSpans("hello world foo", ents, []string{"in"}, -1)
		require.NoError(t, err)
		b, err := g.ExtractRelationsForSpans("hello world foo", ents, []string{"in"}, -1)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

}
