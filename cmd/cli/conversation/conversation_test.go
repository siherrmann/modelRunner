package conversation

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/model"
)

func TestResource(t *testing.T) {
	t.Run("delete", func(t *testing.T) {
		cmds := Resource(cli.New(nil, nil, nil))
		require.Len(t, cmds, 1)
		assert.Equal(t, cli.Delete, cmds[0].Verb)
		assert.Equal(t, "conversation", cmds[0].Kind)
	})
}

func Test_del(t *testing.T) {
	t.Run("deletes the conversation and says so", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteConversation(mock.Anything, "alice").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "delete", "conversation", "alice", "--memory-dir", "/m")
		require.NoError(t, err)
		assert.Equal(t, "deleted conversation alice\n", out)
	})
	t.Run("-o json prints what was done", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteConversation(mock.Anything, "alice").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "delete", "conversation", "alice", "-o", "json")
		require.NoError(t, err)
		assert.JSONEq(t, `{"verb":"delete","kind":"conversation","key":"alice"}`, out)
	})
	t.Run("-o id prints the user", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteConversation(mock.Anything, "alice").Return(nil)
		out, _, err := clitest.Run(t, api, Resource, "", "delete", "conversation", "alice", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "alice\n", out)
	})
	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().DeleteConversation(mock.Anything, "alice").Return(model.ErrInvalid)
		_, _, err := clitest.Run(t, api, Resource, "", "delete", "conversation", "alice")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}
