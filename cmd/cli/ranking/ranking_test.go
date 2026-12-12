package ranking

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// ranked is the ranking of "capital of France" over two documents.
var ranked = &model.Ranking{
	Model: "r", Query: "capital of France", Documents: []string{"Berlin.", "Paris."},
	Results: []model.RankedEntry{{Index: 1, Document: "Paris.", Score: 8.5}, {Index: 0, Document: "Berlin.", Score: -3.25}},
}

// withRanking is a mock API on which the model loads as "r" and ranks.
func withRanking(t *testing.T) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_RANKING, Path: "./ce"}).Return(&model.Model{ID: "r"}, nil)
	api.EXPECT().CreateRanking(mock.Anything, &model.Ranking{Model: "r", Query: "capital of France", Documents: []string{"Berlin.", "Paris."}}).Return(ranked, nil)
	return api
}

// args is the command line of the ranking of ranked.
var args = []string{"create", "ranking", "--model", "./ce", "--query", "capital of France", "--document", "Berlin.", "-d", "Paris."}

func TestRanking_Columns(t *testing.T) {
	t.Run("rank, index, score and document", func(t *testing.T) {
		assert.Equal(t, []string{"rank", "index", "score", "document"}, (&Ranking{}).Columns())
	})
}

func TestRanking_Rows(t *testing.T) {
	t.Run("the documents best first", func(t *testing.T) {
		assert.Equal(t, [][]string{{"1", "1", "8.5000", "Paris."}, {"2", "0", "-3.2500", "Berlin."}}, (*Ranking)(ranked).Rows())
	})
}

func TestRanking_Keys(t *testing.T) {
	t.Run("the indexes of the documents best first", func(t *testing.T) {
		assert.Equal(t, []string{"1", "0"}, (*Ranking)(ranked).Keys())
	})
}

func TestResource(t *testing.T) {
	t.Run("create ranking prints the documents best first", func(t *testing.T) {
		out, _, err := clitest.Run(t, withRanking(t), Resource, "", args...)
		require.NoError(t, err)
		assert.Equal(t, "RANK  INDEX  SCORE    DOCUMENT\n1     1      8.5000   Paris.\n2     0      -3.2500  Berlin.\n", out)
	})

	t.Run("-o json prints the ranking", func(t *testing.T) {
		out, _, err := clitest.Run(t, withRanking(t), Resource, "", append(args, "-o", "json")...)
		require.NoError(t, err)
		assert.Contains(t, out, `"query": "capital of France"`)
		assert.Contains(t, out, `"score": 8.5`)
	})

	t.Run("-o id prints the indexes best first", func(t *testing.T) {
		out, _, err := clitest.Run(t, withRanking(t), Resource, "", append(args, "-o", "id")...)
		require.NoError(t, err)
		assert.Equal(t, "1\n0\n", out)
	})

	t.Run("without a query or documents the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "ranking", "--model", "./ce", "--document", "a")
		assert.ErrorContains(t, err, "query")
		_, _, err = clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "ranking", "--model", "./ce", "--query", "q")
		assert.ErrorContains(t, err, "document")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "r"}, nil)
		api.EXPECT().CreateRanking(mock.Anything, mock.Anything).Return(nil, boom)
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
