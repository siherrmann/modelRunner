package monitor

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

// view is the state most cases print.
var view = model.Monitor{Principal: "group:team", Report: "principal group:team  write epoch 3\n", Passed: true}

func TestMonitor_String(t *testing.T) {
	t.Run("the report", func(t *testing.T) {
		m := Monitor(view)
		assert.Equal(t, view.Report, m.String())
	})
}

func TestMonitor_Keys(t *testing.T) {
	t.Run("the principal", func(t *testing.T) {
		assert.Equal(t, []string{"group:team"}, (&Monitor{Principal: "group:team"}).Keys())
	})
}

func TestResource(t *testing.T) {
	t.Run("get, run and freeze", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "monitor", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Get, cli.Run, cli.Freeze}, verbs)
	})
}

func Test_get(t *testing.T) {
	t.Run("prints the report", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetMonitor(mock.Anything, "team").Return(&view, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "monitor", "team")
		require.NoError(t, err)
		assert.Equal(t, view.Report, out)
	})
	t.Run("-o json prints the verdict", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetMonitor(mock.Anything, "team").Return(&view, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "monitor", "team", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"passed": true`)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetMonitor(mock.Anything, "nobody").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "monitor", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_run(t *testing.T) {
	t.Run("loads the model and measures with it", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().RunMonitor(mock.Anything, "team", model.MonitorOptions{Model: "lm", Enforce: true}).Return(&view, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "run", "monitor", "team", "--model", "lm.gguf", "--enforce", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "group:team\n", out)
	})
	t.Run("without --model the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "run", "monitor", "team")
		assert.ErrorContains(t, err, "model")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().RunMonitor(mock.Anything, "team", mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "run", "monitor", "team", "-m", "lm.gguf")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_freeze(t *testing.T) {
	t.Run("a tool set needs no model", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().FreezeMonitor(mock.Anything, "team", model.FreezeOptions{Tools: true}).Return(&model.Monitor{Principal: "group:team", Report: "froze tool task set"}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "freeze", "monitor", "team", "--tools")
		require.NoError(t, err)
		assert.Equal(t, "froze tool task set\n", out)
	})
	t.Run("a cloze set loads the model for its tokenizer", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().FreezeMonitor(mock.Anything, "team", model.FreezeOptions{Cloze: true, Model: "lm"}).Return(&view, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "freeze", "monitor", "team", "--cloze", "--model", "lm.gguf")
		require.NoError(t, err)
	})
	t.Run("an overview file", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().FreezeMonitor(mock.Anything, "team", model.FreezeOptions{Overview: "q.jsonl"}).Return(&view, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "freeze", "monitor", "team", "--overview", "q.jsonl")
		require.NoError(t, err)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().FreezeMonitor(mock.Anything, "team", model.FreezeOptions{}).Return(nil, model.ErrInvalid)
		_, _, err := clitest.Run(t, api, Resource, "", "freeze", "monitor", "team")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("a model that does not load is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "freeze", "monitor", "team", "--cloze", "-m", "nope.gguf")
		assert.ErrorIs(t, err, model.ErrNotFound)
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
