package choice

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

// withModel is a mock API on which the GGUF at path loads with adapter as "m".
func withModel(t *testing.T, path, adapter string) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_ADAPTER, Path: path, Adapter: adapter}).Return(&model.Model{ID: "m"}, nil)
	return api
}

// scored is the set of two prompts with the options yes and no.
var scored = &model.ChoiceSet{Model: "m", Prompts: []string{"a?", "b?"}, Options: []string{" yes", " no"}, Choices: []model.Choice{
	{Options: []string{" yes", " no"}, P: []float64{0.9, 0.1}},
	{Options: []string{" yes", " no"}, P: []float64{0.25, 0.75}},
}}

func TestSet_Columns(t *testing.T) {
	t.Run("prompt, choice, p and options", func(t *testing.T) {
		assert.Equal(t, []string{"prompt", "choice", "p", "options"}, (&Set{}).Columns())
	})
}

func TestSet_Rows(t *testing.T) {
	t.Run("a row per prompt with its most likely option", func(t *testing.T) {
		assert.Equal(t, [][]string{
			{"a?", " yes", "0.900", "yes=0.900 no=0.100"},
			{"b?", " no", "0.750", "yes=0.250 no=0.750"},
		}, (*Set)(scored).Rows())
	})

	t.Run("a choice without options has an empty row", func(t *testing.T) {
		assert.Equal(t, [][]string{{"a?", "", "0.000", ""}}, (&Set{Prompts: []string{"a?"}, Choices: []model.Choice{{}}}).Rows())
	})
}

func TestSet_Keys(t *testing.T) {
	t.Run("the chosen option of every prompt", func(t *testing.T) {
		assert.Equal(t, []string{" yes", " no"}, (*Set)(scored).Keys())
	})
}

func Test_prob(t *testing.T) {
	t.Run("three decimals", func(t *testing.T) {
		assert.Equal(t, "0.333", prob(1.0/3))
	})
}

func Test_options(t *testing.T) {
	t.Run("every option with its probability", func(t *testing.T) {
		assert.Equal(t, "yes=0.900 no=0.100", options(scored.Choices[0]))
	})
}

func TestResource(t *testing.T) {
	t.Run("create choice prints a row per prompt", func(t *testing.T) {
		api := withModel(t, "m.gguf", "d.st")
		api.EXPECT().CreateChoice(mock.Anything, &model.ChoiceSet{Model: "m", Prompts: []string{"a?", "b?"}, Options: []string{" yes", " no"}, BOS: true}).Return(scored, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "choice", "-m", "m.gguf", "--adapter", "d.st",
			"--prompt", "a?", "--prompt", "b?", "--option", " yes", "--option", " no", "--bos")
		require.NoError(t, err)
		assert.Equal(t, "PROMPT  CHOICE  P      OPTIONS\na?       yes    0.900  yes=0.900 no=0.100\nb?       no     0.750  yes=0.250 no=0.750\n", out)
	})

	t.Run("-o json prints the probabilities", func(t *testing.T) {
		api := withModel(t, "m.gguf", "")
		api.EXPECT().CreateChoice(mock.Anything, mock.Anything).Return(scored, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "choice", "-m", "m.gguf", "--prompt", "a?", "--option", " yes", "--option", " no", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"p": [`)
	})

	t.Run("-o id prints the chosen options", func(t *testing.T) {
		api := withModel(t, "m.gguf", "")
		api.EXPECT().CreateChoice(mock.Anything, mock.Anything).Return(scored, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "choice", "-m", "m.gguf", "--prompt", "a?", "--option", " yes", "--option", " no", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, " yes\n no\n", out)
	})

	t.Run("one option is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "choice", "-m", "m.gguf", "--prompt", "a?", "--option", "yes")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("without --prompt the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "choice", "-m", "m.gguf", "--option", "a", "--option", "b")
		assert.ErrorContains(t, err, "prompt")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "m.gguf", "")
		boom := errors.New("boom")
		api.EXPECT().CreateChoice(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "choice", "-m", "m.gguf", "--prompt", "a?", "--option", "a", "--option", "b")
		assert.ErrorIs(t, err, boom)
	})
}
