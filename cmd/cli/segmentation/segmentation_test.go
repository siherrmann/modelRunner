package segmentation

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

// split is the segmentation of "One. Two" into two sentences.
var split = []model.Sentence{{Text: "One. ", Start: 0, End: 5}, {Text: "Two", Start: 5, End: 8}}

// withSegmentation is a mock API on which the model loads as "s" and
// segments text with threshold.
func withSegmentation(t *testing.T, text string, threshold float32) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_SEGMENTATION, Path: "./sat"}).Return(&model.Model{ID: "s"}, nil)
	api.EXPECT().CreateSegmentation(mock.Anything, &model.Segmentation{Model: "s", Text: text, Threshold: threshold}).
		Return(&model.Segmentation{Model: "s", Text: text, Threshold: threshold, Sentences: split}, nil)
	return api
}

func TestSegmentation_Columns(t *testing.T) {
	t.Run("sentence, start, end and text", func(t *testing.T) {
		assert.Equal(t, []string{"sentence", "start", "end", "text"}, (&Segmentation{}).Columns())
	})
}

func TestSegmentation_Rows(t *testing.T) {
	t.Run("a row per sentence with its offsets", func(t *testing.T) {
		assert.Equal(t, [][]string{{"0", "0", "5", "One. "}, {"1", "5", "8", "Two"}}, (&Segmentation{Sentences: split}).Rows())
	})
}

func TestResource(t *testing.T) {
	t.Run("create segmentation prints a row per sentence", func(t *testing.T) {
		out, _, err := clitest.Run(t, withSegmentation(t, "One. Two", 0), Resource, "", "create", "segmentation", "--model", "./sat", "--text", "One. Two")
		require.NoError(t, err)
		assert.Equal(t, "SENTENCE  START  END  TEXT\n0         0      5    One. \n1         5      8    Two\n", out)
	})

	t.Run("--stdin and --threshold, -o json prints the sentences", func(t *testing.T) {
		out, _, err := clitest.Run(t, withSegmentation(t, "One. Two", 0.2), Resource, "One. Two", "create", "segmentation", "-m", "./sat", "--stdin", "--threshold", "0.2", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"sentences": [`)
		assert.Contains(t, out, `"text": "Two"`)
	})

	t.Run("-o id is refused: a segmentation has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, withSegmentation(t, "One. Two", 0), Resource, "", "create", "segmentation", "--model", "./sat", "--text", "One. Two", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("no text is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "segmentation", "--model", "./sat")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "s"}, nil)
		api.EXPECT().CreateSegmentation(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "segmentation", "--model", "./sat", "--text", "a")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "segmentation", "--model", "./sat", "--text", "a")
		assert.ErrorIs(t, err, boom)
	})
}
