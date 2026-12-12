package memorycmd

import (
	"context"
	"io"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// result is the evaluation most cases print.
var result = model.MemoryEvaluation{Mode: "scale", Verdict: "pass", Report: "scale: pass\n"}

func TestEvaluation_String(t *testing.T) {
	t.Run("the report", func(t *testing.T) {
		e := Evaluation(result)
		assert.Equal(t, "scale: pass\n", e.String())
	})
}

func TestEvaluation_Keys(t *testing.T) {
	t.Run("the verdict", func(t *testing.T) {
		e := Evaluation(result)
		assert.Equal(t, []string{"pass"}, e.Keys())
	})
}

func TestResource(t *testing.T) {
	t.Run("evaluate", func(t *testing.T) {
		cmds := Resource(cli.New(nil, nil, nil))
		require.Len(t, cmds, 1)
		assert.Equal(t, cli.Evaluate, cmds[0].Verb)
		assert.Equal(t, "memory", cmds[0].Kind)
	})
}

func Test_evaluate(t *testing.T) {
	t.Run("a suite without a model prints the report", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().EvaluateMemory(mock.Anything, &model.MemoryEvaluation{Mode: "scale"}).Return(&result, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "memory", "scale")
		require.NoError(t, err)
		assert.Equal(t, "scale: pass\n", out)
	})
	t.Run("a suite on a model, -o id prints the verdict", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().EvaluateMemory(mock.Anything, &model.MemoryEvaluation{Mode: "recall", Model: "lm"}).Return(&model.MemoryEvaluation{Mode: "recall", Verdict: "fail"}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "memory", "recall", "--model", "lm.gguf", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "fail\n", out)
	})
	t.Run("-o json prints the evaluation", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().EvaluateMemory(mock.Anything, mock.Anything).Return(&result, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "memory", "scale", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"verdict": "pass"`)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().EvaluateMemory(mock.Anything, mock.Anything).Return(nil, model.ErrInvalid)
		_, _, err := clitest.Run(t, api, Resource, "", "evaluate", "memory", "nope")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func Test_load(t *testing.T) {
	ctx := context.Background()
	on := func(api modelrunner.API) *cli.CLI {
		c := cli.New(nil, io.Discard, io.Discard)
		c.KVOffload = "memory" // the default of the flag, which is not parsed here
		c.Open = func(context.Context, modelrunner.Options) (modelrunner.API, error) { return api, nil }
		return c
	}
	t.Run("without a path only the API", func(t *testing.T) {
		api := clitest.NewAPI(t)
		got, id, err := load(ctx, on(api), &model.Model{})
		require.NoError(t, err)
		assert.Same(t, api, got)
		assert.Empty(t, id)
	})
	t.Run("with a path the model is loaded", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		_, id, err := load(ctx, on(api), &model.Model{Path: "lm.gguf"})
		require.NoError(t, err)
		assert.Equal(t, "lm", id)
	})
}
