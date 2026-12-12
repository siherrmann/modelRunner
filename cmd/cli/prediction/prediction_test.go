package prediction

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

// withModel is a mock API on which the model file at path loads as "p".
func withModel(t *testing.T, path string) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_PREDICTION, Path: path}).Return(&model.Model{ID: "p"}, nil)
	return api
}

// predicted is the prediction of the rows [1 2] and [3 4].
var predicted = &model.Prediction{Model: "p", Inputs: [][]float32{{1, 2}, {3, 4}}, Outputs: [][]float32{{0.25}, {0.75}}}

func TestPrediction_Columns(t *testing.T) {
	t.Run("row, input and output", func(t *testing.T) {
		assert.Equal(t, []string{"row", "input", "output"}, (&Prediction{}).Columns())
	})
}

func TestPrediction_Rows(t *testing.T) {
	t.Run("a row per input with its outputs", func(t *testing.T) {
		assert.Equal(t, [][]string{{"0", "1.0000 2.0000", "0.2500"}, {"1", "3.0000 4.0000", "0.7500"}}, (*Prediction)(predicted).Rows())
	})
}

func Test_floats(t *testing.T) {
	t.Run("four decimals, space separated", func(t *testing.T) {
		assert.Equal(t, "0.5000 -1.0000", floats([]float32{0.5, -1}))
	})
}

func Test_parseInputs(t *testing.T) {
	t.Run("an array of rows", func(t *testing.T) {
		rows, err := parseInputs("[[1,2],[3,4]]")
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{1, 2}, {3, 4}}, rows)
	})

	t.Run("one row", func(t *testing.T) {
		rows, err := parseInputs(" [1, 2]\n")
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{1, 2}}, rows)
	})

	t.Run("no JSON is invalid", func(t *testing.T) {
		_, err := parseInputs("1,2")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestResource(t *testing.T) {
	t.Run("create prediction prints a row per input", func(t *testing.T) {
		api := withModel(t, "p.st")
		api.EXPECT().CreatePrediction(mock.Anything, &model.Prediction{Model: "p", Inputs: [][]float32{{1, 2}, {3, 4}}}).Return(predicted, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "prediction", "-m", "p.st", "--input", "[[1,2],[3,4]]")
		require.NoError(t, err)
		assert.Equal(t, "ROW  INPUT          OUTPUT\n0    1.0000 2.0000  0.2500\n1    3.0000 4.0000  0.7500\n", out)
	})

	t.Run("--stdin reads the rows, -o json prints the outputs", func(t *testing.T) {
		api := withModel(t, "p.st")
		api.EXPECT().CreatePrediction(mock.Anything, &model.Prediction{Model: "p", Inputs: [][]float32{{1, 2}}}).Return(predicted, nil)
		out, _, err := clitest.Run(t, api, Resource, "[1,2]", "create", "prediction", "-m", "p.st", "--stdin", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"outputs": [`)
	})

	t.Run("-o id is refused: a prediction has no keys", func(t *testing.T) {
		api := withModel(t, "p.st")
		api.EXPECT().CreatePrediction(mock.Anything, mock.Anything).Return(predicted, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "prediction", "-m", "p.st", "-i", "[1,2]", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("an input that is no JSON is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "prediction", "-m", "p.st", "-i", "x")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("--input and --stdin together are refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "[1]", "create", "prediction", "-m", "p.st", "-i", "[1]", "--stdin")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("without --model the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "prediction", "-i", "[1]")
		assert.ErrorContains(t, err, "model")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "p.st")
		boom := errors.New("boom")
		api.EXPECT().CreatePrediction(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "prediction", "-m", "p.st", "-i", "[1,2]")
		assert.ErrorIs(t, err, boom)
	})
}
