package stat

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

// state is the state most cases print.
var state = model.Stat{Format: "store/2 tokenizer=t dim=8", Global: model.StoreStat{Blocks: 3, Tokens: 96, Runs: 1, DiskBytes: 4096, Epoch: 2},
	Principals: []model.PrincipalStat{{Principal: "group:team", Store: model.StoreStat{Blocks: 2, Tokens: 64}}}}

func TestStat_String(t *testing.T) {
	t.Run("the format and a row per store", func(t *testing.T) {
		s := Stat(state)
		assert.Equal(t, "format store/2 tokenizer=t dim=8\n"+
			"STORE       BLOCKS  TOKENS  RUNS  DISK BYTES  EPOCH\n"+
			"global      3       96      1     4096        2\n"+
			"group:team  2       64      0     0           0\n", s.String())
	})
	t.Run("the user's stream and the map", func(t *testing.T) {
		s := Stat{Format: "f", User: &model.StoreStat{Blocks: 4}, Map: "- t1 t2\n"}
		out := s.String()
		assert.Contains(t, out, "user    4")
		assert.Contains(t, out, "map:\n- t1 t2\n")
	})
}

func TestResource(t *testing.T) {
	t.Run("get", func(t *testing.T) {
		cmds := Resource(cli.New(nil, nil, nil))
		require.Len(t, cmds, 1)
		assert.Equal(t, cli.Get, cmds[0].Verb)
		assert.Equal(t, "stat", cmds[0].Kind)
	})
}

func Test_get(t *testing.T) {
	t.Run("the state without a user", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetStat(mock.Anything, "", model.StatOptions{}).Return(&state, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "stat", "--memory-dir", "/m")
		require.NoError(t, err)
		assert.Contains(t, out, "format store/2")
	})
	t.Run("a user's map written by a model, -o json", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().GetStat(mock.Anything, "alice", model.StatOptions{MapWords: 80, Model: "lm"}).Return(&model.Stat{Format: "f", Map: "- topic\n"}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "stat", "alice", "--map", "80", "--model", "lm.gguf", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"map": "- topic\n"`)
	})
	t.Run("-o id is refused: the state has no key", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetStat(mock.Anything, "", mock.Anything).Return(&state, nil)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "stat", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetStat(mock.Anything, "nobody", mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "stat", "nobody")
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
