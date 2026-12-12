package extract

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
)

func checkRelationsMatchReference(t *testing.T) {
	dir := requireCheckpoint(t)
	refPath := dir + "/relation_reference.json"
	data, err := os.ReadFile(refPath)
	if err != nil {
		t.Skipf("skipping: no %s", refPath)
	}
	var ref relationRef
	require.NoError(t, json.Unmarshal(data, &ref))

	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	eng := cpumath.NewMathEngine(d)
	defer eng.Close()
	ctx := backend.DriverContext{Driver: d}

	g, err := LoadGliner(ctx, eng, dir)
	require.NoError(t, err)
	defer g.Close()

	relations, err := g.ExtractRelations(ref.Text, ref.EntitiesLabels, ref.Relations, 0.5, 0.5)
	require.NoError(t, err)

	want := ref.FinalResults[0]
	require.Len(t, relations, len(want))
	for i, r := range relations {
		w := want[i]
		assert.Equal(t, w.Source, r.Source)
		assert.Equal(t, w.Relation, r.Relation)
		assert.Equal(t, w.Target, r.Target)
		assert.InDelta(t, w.Score, r.Score, 1e-4)
	}
}

func checkRelationPromptSpacing(t *testing.T) {
	dir := requireCheckpoint(t)
	refPath := dir + "/relation_reference.json"
	data, err := os.ReadFile(refPath)
	if err != nil {
		t.Skipf("skipping: no %s", refPath)
	}
	var ref relationRef
	require.NoError(t, json.Unmarshal(data, &ref))

	got := RELATION_EXTRACTION_PROMPT + " \n " + ref.Text
	assert.Equal(t, ref.Prompt, got)
}

func checkRelationsNoEntities(t *testing.T) {
	dir := requireCheckpoint(t)
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	eng := cpumath.NewMathEngine(d)
	defer eng.Close()
	ctx := backend.DriverContext{Driver: d}

	g, err := LoadGliner(ctx, eng, dir)
	require.NoError(t, err)
	defer g.Close()

	relations, err := g.ExtractRelations("xyz qwerty asdf.", []string{"city"}, []string{"capital of"}, 0.99, 0.5)
	require.NoError(t, err)
	assert.Empty(t, relations)
}

func TestEntityText(t *testing.T) {
	words := []string{"Angela", "Merkel", "visited", "Berlin"}

	t.Run("single word span", func(t *testing.T) {
		assert.Equal(t, "Berlin", entityText(words, EntitySpan{Start: 3, End: 3}))
	})

	t.Run("multi word span is joined by single spaces", func(t *testing.T) {
		assert.Equal(t, "Angela Merkel", entityText(words, EntitySpan{Start: 0, End: 1}))
	})

	t.Run("full range", func(t *testing.T) {
		assert.Equal(t, "Angela Merkel visited Berlin", entityText(words, EntitySpan{Start: 0, End: 3}))
	})

	t.Run("span end before start yields empty text", func(t *testing.T) {
		assert.Equal(t, "", entityText(words, EntitySpan{Start: 2, End: 1}))
	})

	t.Run("out of range index panics", func(t *testing.T) {
		assert.Panics(t, func() { entityText(words, EntitySpan{Start: 3, End: 4}) })
	})
}

func TestLoadedGliner_ExtractRelations(t *testing.T) {
	g := loadSynthGliner(t)

	t.Run("no entity labels fails in stage 1", func(t *testing.T) {
		rels, err := g.ExtractRelations("hello world", nil, []string{"in"}, 0.5, 0.5)
		assert.ErrorContains(t, err, "stage 1 (NER)")
		assert.Nil(t, rels)
	})

	t.Run("text without words fails in stage 1", func(t *testing.T) {
		_, err := g.ExtractRelations("", []string{"foo"}, []string{"in"}, 0.5, 0.5)
		assert.ErrorContains(t, err, "stage 1 (NER)")
	})

	t.Run("no entities above the NER threshold returns no relations and no error", func(t *testing.T) {
		rels, err := g.ExtractRelations("hello world", []string{"foo"}, []string{"in"}, 2, 0.5)
		require.NoError(t, err)
		assert.Empty(t, rels)
	})

	t.Run("relation threshold above 1 returns no relations", func(t *testing.T) {
		rels, err := g.ExtractRelations("hello world", []string{"foo"}, []string{"in"}, -1, 2)
		require.NoError(t, err)
		assert.Empty(t, rels)
	})

	t.Run("no relation types means no relation labels and stage 2 fails", func(t *testing.T) {
		_, err := g.ExtractRelations("hello world", []string{"foo"}, nil, -1, 0.5)
		assert.ErrorContains(t, err, "stage 2 (relations)")
	})

	t.Run("returned triples carry the relation type, trimmed source and a probability score", func(t *testing.T) {
		rels, err := g.ExtractRelations("hello world", []string{"foo"}, []string{"in"}, -1, -1)
		require.NoError(t, err)
		for _, r := range rels {
			assert.Equal(t, "in", r.Relation)
			assert.NotEmpty(t, r.Source)
			assert.Equal(t, r.Source, strings.TrimSpace(r.Source))
			assert.Greater(t, r.Score, float32(0))
			assert.Less(t, r.Score, float32(1)+1e-6)
		}
	})

	t.Run("deterministic across repeated calls", func(t *testing.T) {
		a, err := g.ExtractRelations("hello world", []string{"foo"}, []string{"in"}, -1, -1)
		require.NoError(t, err)
		b, err := g.ExtractRelations("hello world", []string{"foo"}, []string{"in"}, -1, -1)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("real checkpoint relation prompt keeps the reference spacing", func(t *testing.T) {
		checkRelationPromptSpacing(t)
	})

	t.Run("real checkpoint matches the reference relations", checkRelationsMatchReference)

	t.Run("real checkpoint finds nothing in gibberish", checkRelationsNoEntities)
}
