package modelrunner

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/modalities/extract"
	"github.com/siherrmann/modelrunner/model"
)

// fakeExtractor records the input it was given and returns res or err.
type fakeExtractor struct {
	plainEngine
	in  extract.ExtractInput
	res []extract.ExtractResult
	err error
}

// CreateExtraction records in and returns res, or fails with err.
func (f *fakeExtractor) CreateExtraction(_ context.Context, in extract.ExtractInput) ([]extract.ExtractResult, error) {
	f.in = in
	return f.res, f.err
}

func TestModelRunner_loadExtraction(t *testing.T) {
	t.Run("a folder without a checkpoint fails", func(t *testing.T) {
		mr, err := Open(context.Background(), Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		_, err = mr.loadExtraction(context.Background(), &model.Model{Kind: model.KIND_EXTRACTION, Path: t.TempDir(), RelationPath: t.TempDir()})
		assert.ErrorContains(t, err, "load extraction")
		assert.ErrorContains(t, err, "gliner")
	})

	t.Run("a cancelled context loads nothing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := testRunner(t).loadExtraction(ctx, &model.Model{Kind: model.KIND_EXTRACTION, Path: filepath.Join("models", "x")})
		assert.ErrorIs(t, err, context.Canceled)
	})
}

func TestModelRunner_CreateExtraction(t *testing.T) {
	ctx := context.Background()
	set := func(m string) *model.ExtractionSet {
		return &model.ExtractionSet{
			Model:     m,
			Items:     []model.Extraction{{Text: "Marie Curie lived in Paris."}, {Text: "Köln liegt am Rhein."}},
			Labels:    []string{"person", "city"},
			Threshold: 0.3, Relations: []string{"lives in"}, RelationThreshold: 0.4,
		}
	}

	t.Run("returns the entities and relations of every item in their order", func(t *testing.T) {
		mr := testRunner(t)
		f := &fakeExtractor{res: []extract.ExtractResult{
			{
				Entities:  []extract.EntitySpan{{Start: 0, End: 1, Label: "person", Score: 0.9}, {Start: 4, End: 4, Label: "city", Score: 0.8}},
				Relations: []extract.Relation{{Relation: "lives in", Score: 0.7, HeadIdx: 0, TailIdx: 1}},
			},
			{Entities: []extract.EntitySpan{{Start: 0, End: 0, Label: "city", Score: 0.6}}},
		}}
		addFake(mr, "x", model.KIND_EXTRACTION, f)

		got, err := mr.CreateExtraction(ctx, set("x"))
		require.NoError(t, err)
		assert.Equal(t, extract.ExtractInput{
			Texts:  []string{"Marie Curie lived in Paris.", "Köln liegt am Rhein."},
			Labels: []string{"person", "city"}, Threshold: 0.3, Relations: []string{"lives in"}, RelationThreshold: 0.4,
		}, f.in)
		require.Len(t, got.Items, 2)
		assert.Equal(t, []model.Entity{
			{Text: "Marie Curie", Label: "person", Start: 0, End: 11, Score: 0.9},
			{Text: "Paris", Label: "city", Start: 21, End: 26, Score: 0.8},
		}, got.Items[0].Entities)
		assert.Equal(t, []model.Relation{{Head: 0, Tail: 1, Type: "lives in", Score: 0.7}}, got.Items[0].Relations)
		assert.Equal(t, []model.Entity{{Text: "Köln", Label: "city", Start: 0, End: 5, Score: 0.6}}, got.Items[1].Entities)
	})

	t.Run("an invalid set is refused", func(t *testing.T) {
		mr := testRunner(t)
		_, err := mr.CreateExtraction(ctx, &model.ExtractionSet{Model: "x", Items: []model.Extraction{{Text: "a"}}})
		assert.ErrorIs(t, err, model.ErrInvalid)
		_, err = mr.CreateExtraction(ctx, &model.ExtractionSet{Model: "x", Labels: []string{"a"}})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an item without text is refused", func(t *testing.T) {
		mr := testRunner(t)
		s := set("x")
		s.Items[1].Text = ""
		_, err := mr.CreateExtraction(ctx, s)
		assert.ErrorIs(t, err, model.ErrInvalid)
		assert.ErrorContains(t, err, "item 1")
	})

	t.Run("an unknown model is not found", func(t *testing.T) {
		_, err := testRunner(t).CreateExtraction(ctx, set("nope"))
		assert.ErrorIs(t, err, model.ErrNotFound)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &fakeEmbedder{})
		_, err := mr.CreateExtraction(ctx, set("e"))
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("the error of the engine is returned", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "x", model.KIND_EXTRACTION, &fakeExtractor{err: boom})
		_, err := mr.CreateExtraction(ctx, set("x"))
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a result count that does not match the items is an error", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "x", model.KIND_EXTRACTION, &fakeExtractor{res: make([]extract.ExtractResult, 1)})
		_, err := mr.CreateExtraction(ctx, set("x"))
		assert.ErrorContains(t, err, "1 results for 2 items")
	})

	t.Run("an entity outside the words of its text is an error", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "x", model.KIND_EXTRACTION, &fakeExtractor{res: []extract.ExtractResult{{}, {Entities: []extract.EntitySpan{{Start: 0, End: 99}}}}})
		_, err := mr.CreateExtraction(ctx, set("x"))
		assert.ErrorContains(t, err, "item 1")
	})
}

func Test_extraction(t *testing.T) {
	t.Run("word spans become byte offsets", func(t *testing.T) {
		got, err := extraction("Grüße aus Köln-Süd.", extract.ExtractResult{Entities: []extract.EntitySpan{{Start: 2, End: 2, Label: "city", Score: 0.5}}})
		require.NoError(t, err)
		assert.Equal(t, []model.Entity{{Text: "Köln-Süd", Label: "city", Start: 12, End: 22, Score: 0.5}}, got.Entities)
		assert.Equal(t, "Grüße aus Köln-Süd.", got.Text)
	})

	t.Run("a span past the words is an error", func(t *testing.T) {
		_, err := extraction("a b", extract.ExtractResult{Entities: []extract.EntitySpan{{Start: 1, End: 2}}})
		assert.ErrorContains(t, err, "outside the 2 words")
	})

	t.Run("a reversed span is an error", func(t *testing.T) {
		_, err := extraction("a b", extract.ExtractResult{Entities: []extract.EntitySpan{{Start: 1, End: 0}}})
		assert.Error(t, err)
	})

	t.Run("a relation to an entity that is not there is an error", func(t *testing.T) {
		_, err := extraction("a b", extract.ExtractResult{
			Entities:  []extract.EntitySpan{{Start: 0, End: 0}},
			Relations: []extract.Relation{{Relation: "r", HeadIdx: 0, TailIdx: 1}},
		})
		assert.ErrorContains(t, err, "between entities 0 and 1 of 1")
	})
}

func Test_runeBytes(t *testing.T) {
	t.Run("maps code points to byte offsets with the end appended", func(t *testing.T) {
		assert.Equal(t, []int{0, 1, 3, 4}, runeBytes("aüb"))
	})

	t.Run("an empty string has only its end", func(t *testing.T) {
		assert.Equal(t, []int{0}, runeBytes(""))
	})
}
