package extraction

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// found is what the extraction of "Berlin is the capital of Germany." finds.
var found = model.Extraction{
	Text:      "Berlin is the capital of Germany.",
	Entities:  []model.Entity{{Text: "Berlin", Label: "city", Start: 0, End: 6, Score: 0.9}, {Text: "Germany", Label: "country", Start: 25, End: 32, Score: 0.8}},
	Relations: []model.Relation{{Head: 0, Tail: 1, Type: "capital of", Score: 0.7}},
}

// want is the set the command hands the API for args.
var want = &model.ExtractionSet{
	Model: "x", Items: []model.Extraction{{Text: found.Text}}, Labels: []string{"city", "country"},
	Threshold: 0.3, Relations: []string{"capital of"}, RelationThreshold: 0.4,
}

// args is the command line of want.
var args = []string{
	"create", "extraction", "--model", "./gliner", "--relation-model", "./glirel", "--text", found.Text,
	"--label", "city", "-l", "country", "--threshold", "0.3", "--relation", "capital of", "--relation-threshold", "0.4",
}

// withExtraction is a mock API on which the GLiNER model with its GLiREL
// checkpoint loads as "x" and extracts want.
func withExtraction(t *testing.T) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_EXTRACTION, Path: "./gliner", RelationPath: "./glirel"}).Return(&model.Model{ID: "x"}, nil)
	out := *want
	out.Items = []model.Extraction{found}
	api.EXPECT().CreateExtraction(mock.Anything, want).Return(&out, nil)
	return api
}

func TestSet_Columns(t *testing.T) {
	t.Run("item, type, label, text and score", func(t *testing.T) {
		assert.Equal(t, []string{"item", "type", "label", "text", "score"}, (&Set{}).Columns())
	})
}

func TestSet_Rows(t *testing.T) {
	t.Run("the entities then the relations of every item", func(t *testing.T) {
		s := &Set{Items: []model.Extraction{found, {Text: "nothing here"}, {Entities: []model.Entity{{Text: "Rome", Label: "city", Score: 0.5}}}}}
		assert.Equal(t, [][]string{
			{"0", "entity", "city", "Berlin", "0.9000"},
			{"0", "entity", "country", "Germany", "0.8000"},
			{"0", "relation", "capital of", "Berlin -> Germany", "0.7000"},
			{"2", "entity", "city", "Rome", "0.5000"},
		}, s.Rows())
	})
}

func Test_score(t *testing.T) {
	t.Run("four decimals", func(t *testing.T) {
		assert.Equal(t, "0.1235", score(0.12345678))
	})
}

func TestResource(t *testing.T) {
	t.Run("create extraction prints the entities and relations", func(t *testing.T) {
		out, _, err := clitest.Run(t, withExtraction(t), Resource, "", args...)
		require.NoError(t, err)
		assert.Equal(t, "ITEM  TYPE      LABEL       TEXT               SCORE\n"+
			"0     entity    city        Berlin             0.9000\n"+
			"0     entity    country     Germany            0.8000\n"+
			"0     relation  capital of  Berlin -> Germany  0.7000\n", out)
	})

	t.Run("-o json prints the set with the offsets", func(t *testing.T) {
		out, _, err := clitest.Run(t, withExtraction(t), Resource, "", append(args, "-o", "json")...)
		require.NoError(t, err)
		assert.Contains(t, out, `"start": 25`)
		assert.Contains(t, out, `"type": "capital of"`)
	})

	t.Run("-o id is refused: an extraction has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, withExtraction(t), Resource, "", append(args, "-o", "id")...)
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("several texts are one set in their order", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_EXTRACTION, Path: "./gliner"}).Return(&model.Model{ID: "x"}, nil)
		set := &model.ExtractionSet{Model: "x", Items: []model.Extraction{{Text: "a"}, {Text: "b"}}, Labels: []string{"person"}}
		api.EXPECT().CreateExtraction(mock.Anything, set).Return(set, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "extraction", "--model", "./gliner", "-t", "a", "-t", "b", "-l", "person")
		require.NoError(t, err)
	})

	t.Run("without a text or a label the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "extraction", "--model", "./gliner", "--label", "a")
		assert.ErrorContains(t, err, "text")
		_, _, err = clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "extraction", "--model", "./gliner", "--text", "a")
		assert.ErrorContains(t, err, "label")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "x"}, nil)
		api.EXPECT().CreateExtraction(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", args...)
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", args...)
		assert.ErrorIs(t, err, boom)
	})
}
