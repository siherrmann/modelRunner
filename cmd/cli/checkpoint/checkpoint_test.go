package checkpoint

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

// v2 is the version most cases print.
var v2 = model.Checkpoint{ID: "v2", Principal: "group:team", Status: "promoted", Active: true, Rank: 8, Epochs: 2, Created: 1_700_000_000_000, Gate: "promote: tools better"}

func TestCheckpoint_Columns(t *testing.T) {
	t.Run("the columns of a version", func(t *testing.T) {
		assert.Equal(t, []string{"id", "principal", "status", "active", "rank", "epochs", "created", "gate"}, (&Checkpoint{}).Columns())
	})
}

func TestCheckpoint_Rows(t *testing.T) {
	t.Run("one row", func(t *testing.T) {
		c := Checkpoint(v2)
		assert.Equal(t, [][]string{{"v2", "group:team", "promoted", "true", "8", "2", "2023-11-14 22:13", "promote: tools better"}}, c.Rows())
	})
}

func TestCheckpoint_Keys(t *testing.T) {
	t.Run("the id", func(t *testing.T) {
		assert.Equal(t, []string{"v2"}, (&Checkpoint{ID: "v2"}).Keys())
	})
	t.Run("no version has none", func(t *testing.T) {
		assert.Nil(t, (&Checkpoint{}).Keys())
	})
}

func TestCheckpoints_Columns(t *testing.T) {
	t.Run("the columns of a version", func(t *testing.T) {
		assert.Equal(t, (&Checkpoint{}).Columns(), Checkpoints{}.Columns())
	})
}

func TestCheckpoints_Rows(t *testing.T) {
	t.Run("a row per version", func(t *testing.T) {
		assert.Len(t, Checkpoints{v2, {ID: "v1"}}.Rows(), 2)
	})
}

func TestCheckpoints_Keys(t *testing.T) {
	t.Run("the ids in their order", func(t *testing.T) {
		assert.Equal(t, []string{"v2", "v1"}, Checkpoints{v2, {ID: "v1"}}.Keys())
	})
}

func Test_row(t *testing.T) {
	t.Run("a cycle that kept the current version", func(t *testing.T) {
		assert.Equal(t, []string{"-", "group:team", "kept", "false", "0", "0", "-", "keep: too little data"}, row(model.Checkpoint{Principal: "group:team", Status: "kept", Gate: "keep: too little data"}))
	})
}

func TestResource(t *testing.T) {
	t.Run("create, get, list, activate and rollback", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "checkpoint", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.Get, cli.List, cli.Activate, cli.Rollback}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("loads the model and runs the cycle on it", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_COMPLETION, Path: "lm.gguf"}).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCheckpoint(mock.Anything, &model.Checkpoint{Principal: "team", Model: "lm", Tools: []string{"a.tool"}, Rank: 4}).Return(&v2, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "checkpoint", "team", "--model", "lm.gguf", "--tools", "a.tool", "--rank", "4")
		require.NoError(t, err)
		assert.Contains(t, out, "v2  group:team  promoted")
	})
	t.Run("-o json prints the version", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCheckpoint(mock.Anything, mock.Anything).Return(&model.Checkpoint{Principal: "group:team", Status: "kept"}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "checkpoint", "team", "-m", "lm.gguf", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"status": "kept"`)
	})
	t.Run("without --model the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "checkpoint", "team")
		assert.ErrorContains(t, err, "model")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "lm"}, nil)
		api.EXPECT().CreateCheckpoint(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "checkpoint", "nobody", "-m", "lm.gguf")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_get(t *testing.T) {
	t.Run("-o id prints the id", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetCheckpoint(mock.Anything, "team", "v2").Return(&v2, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "checkpoint", "v2", "--principal", "team", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "v2\n", out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetCheckpoint(mock.Anything, "team", "v9").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "checkpoint", "v9", "--principal", "team")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_list(t *testing.T) {
	t.Run("the versions as a table", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListCheckpoint(mock.Anything, model.CheckpointFilter{Principal: "team"}).Return([]model.Checkpoint{v2}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "list", "checkpoint", "--principal", "team")
		require.NoError(t, err)
		assert.Contains(t, out, "ID  PRINCIPAL   STATUS")
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ListCheckpoint(mock.Anything, mock.Anything).Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "list", "checkpoint", "--principal", "nobody")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_activate(t *testing.T) {
	t.Run("activates the version and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ActivateCheckpoint(mock.Anything, "team", "v1").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "activate", "checkpoint", "v1", "--principal", "team")
		require.NoError(t, err)
		assert.Equal(t, "activated checkpoint v1\n", out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().ActivateCheckpoint(mock.Anything, "team", "v9").Return(model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "activate", "checkpoint", "v9", "--principal", "team")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_rollback(t *testing.T) {
	t.Run("prints the version that is active again", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().RollbackCheckpoint(mock.Anything, "team").Return(&v2, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "rollback", "checkpoint", "team")
		require.NoError(t, err)
		assert.Contains(t, out, "v2  group:team")
	})
	t.Run("back on the base model -o id prints nothing", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().RollbackCheckpoint(mock.Anything, "team").Return(&model.Checkpoint{Principal: "group:team"}, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "rollback", "checkpoint", "team", "-o", "id")
		require.NoError(t, err)
		assert.Empty(t, out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().RollbackCheckpoint(mock.Anything, "team").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "rollback", "checkpoint", "team")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}
