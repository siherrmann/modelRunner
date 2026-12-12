package token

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

// counting is a mock API on which the model loads as "lm" and text has n
// tokens.
func counting(t *testing.T, text string, n int) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "./lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
	api.EXPECT().CountToken(mock.Anything, "lm", text).Return(n, nil)
	return api
}

func TestCount_String(t *testing.T) {
	t.Run("the number of tokens", func(t *testing.T) {
		assert.Equal(t, "12", (&Count{Tokens: 12}).String())
	})
}

func TestResource(t *testing.T) {
	t.Run("count token prints the count", func(t *testing.T) {
		out, _, err := clitest.Run(t, counting(t, "hello world", 3), Resource, "", "count", "token", "--model", "./lm.gguf", "--text", "hello world")
		require.NoError(t, err)
		assert.Equal(t, "3\n", out)
	})

	t.Run("--stdin counts standard input, -o json prints the count", func(t *testing.T) {
		out, _, err := clitest.Run(t, counting(t, "piped text", 2), Resource, "piped text", "count", "token", "-m", "./lm.gguf", "--stdin", "-o", "json")
		require.NoError(t, err)
		assert.JSONEq(t, `{"tokens": 2}`, out)
	})

	t.Run("-o id is refused: a count has no keys", func(t *testing.T) {
		_, _, err := clitest.Run(t, counting(t, "x", 1), Resource, "", "count", "token", "-m", "./lm.gguf", "--text", "x", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("--text and --stdin together are refused before the load", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "x", "count", "token", "-m", "./lm.gguf", "--text", "x", "--stdin")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CountToken(mock.Anything, "lm", "x").Return(0, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "count", "token", "-m", "./lm.gguf", "--text", "x")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "count", "token", "-m", "./lm.gguf", "--text", "x")
		assert.ErrorIs(t, err, boom)
	})
}
