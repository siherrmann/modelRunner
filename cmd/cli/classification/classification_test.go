package classification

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

// withClassification is a mock API on which the model loads as "c" and
// classifies text.
func withClassification(t *testing.T, text string) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_RANKING, Path: "./guard"}).Return(&model.Model{ID: "c"}, nil)
	api.EXPECT().CreateClassification(mock.Anything, &model.Classification{Model: "c", Text: text}).
		Return(&model.Classification{Model: "c", Text: text, Logits: []float32{1.5, -2}}, nil)
	return api
}

func TestClassification_Columns(t *testing.T) {
	t.Run("label and logit", func(t *testing.T) {
		assert.Equal(t, []string{"label", "logit"}, (&Classification{}).Columns())
	})
}

func TestClassification_Rows(t *testing.T) {
	t.Run("a row per label of the head", func(t *testing.T) {
		assert.Equal(t, [][]string{{"0", "1.5000"}, {"1", "-2.0000"}}, (&Classification{Logits: []float32{1.5, -2}}).Rows())
	})
}

func TestResource(t *testing.T) {
	t.Run("create classification prints a row per label", func(t *testing.T) {
		out, _, err := clitest.Run(t, withClassification(t, "rm -rf /"), Resource, "", "create", "classification", "--model", "./guard", "--text", "rm -rf /")
		require.NoError(t, err)
		assert.Equal(t, "LABEL  LOGIT\n0      1.5000\n1      -2.0000\n", out)
	})

	t.Run("--stdin classifies standard input, -o json prints the logits", func(t *testing.T) {
		out, _, err := clitest.Run(t, withClassification(t, "ls"), Resource, "ls", "create", "classification", "--model", "./guard", "--stdin", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"logits": [`)
	})

	t.Run("-o id is refused: a classification has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, withClassification(t, "ls"), Resource, "", "create", "classification", "--model", "./guard", "--text", "ls", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("no text is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "classification", "--model", "./guard")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a text and --stdin together are refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "x", "create", "classification", "--model", "./guard", "--text", "a", "--stdin")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "c"}, nil)
		api.EXPECT().CreateClassification(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "classification", "--model", "./guard", "--text", "a")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "classification", "--model", "./guard", "--text", "a")
		assert.ErrorIs(t, err, boom)
	})
}
